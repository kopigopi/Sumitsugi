"""Static masked prediction and resumable single-device training."""
import math

import torch
from torch.nn import functional as F

from src.collator import masked_slots


def predict(model, batch, capacity):
    device = next(model.parameters()).device
    slots, labels = masked_slots(batch["labels"], capacity)
    ids, attention, slots, labels = [
        torch.as_tensor(array, device=device)
        for array in (batch["input_ids"], batch["attention_mask"], slots, labels)
    ]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "tpu"):
        hidden = model.model(input_ids=ids, attention_mask=attention)[0]
        selected = hidden.flatten(0, 1).index_select(0, slots)
    # TorchTPU 0.2 fails to lower the prediction head's BF16 LayerNorm.
    features = model.head(selected.float())
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "tpu"):
        logits = model.decoder(features)
    return logits.float(), labels


def masked_loss(model, batch, capacity):
    logits, labels = predict(model, batch, capacity)
    return F.cross_entropy(logits, labels, reduction="sum")


def make_optimizer(model, config):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"],
        betas=tuple(config["betas"]), weight_decay=config["weight_decay"], foreach=False,
    )

    def rate(step):
        warmup = config["warmup"]
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / (config["steps"] - warmup)
        return (1 + math.cos(math.pi * progress)) / 2

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, rate)


def train_step(model, optimizer, scheduler, batches, max_norm):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    # Normalize over the entire update, including microbatches with few OCR errors.
    count = sum(int((batch["labels"] != -100).sum()) for batch in batches)
    device = next(model.parameters()).device
    scale = torch.tensor(1 / count, device=device)
    total = torch.zeros((), device=device)
    for batch in batches:
        size, length = batch["labels"].shape
        loss = masked_loss(model, batch, size * math.ceil(length * .6)) * scale
        loss.backward()
        total += loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm, foreach=False)
    lr = optimizer.param_groups[0]["lr"]
    optimizer.step()
    scheduler.step()
    if device.type == "tpu":
        torch.accelerator.synchronize()
    return dict(loss=total.item(), grad_norm=norm.item(), lr=lr)


def save_checkpoint(path, step, model, optimizer, scheduler, collator, history):
    state = dict(step=step, model=model.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(), rng=collator.rng.bit_generator.state,
                 torch_rng=torch.get_rng_state(), history=history)
    temp = path.with_suffix(".tmp")
    if next(model.parameters()).device.type == "tpu":
        state["tpu_rng"] = torch.accelerator.random.get_rng_state()
    torch.save(state, temp)
    temp.replace(path)


def restore(path, model, optimizer, scheduler, collator):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    collator.rng.bit_generator.state = state["rng"]
    torch.set_rng_state(state["torch_rng"])
    if "tpu_rng" in state:
        # torch.accelerator.random in PyTorch 2.14 only exposes the getter.
        torch.tpu.default_generators[0].set_state(state["tpu_rng"])
    return state["step"], state["history"]
