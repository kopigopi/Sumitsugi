import json

import numpy as np
import pyarrow as pa
import pytest
import torch
from transformers import ModernBertConfig, ModernBertForMaskedLM

from scripts.evaluate import final
from src.collator import Collator, masked_slots
from src.metrics import Recovery
from src.pack import WEIGHTS, sample_rows
from src.training import make_optimizer, masked_loss, restore, save_checkpoint, train_step


def test_step_750_evaluation_guards(tmp_path):
    (tmp_path / "train_config.json").write_text("{}")
    records = [dict(step=i, real_ocr_aligned={"token": {"top1": i / 1000}})
               for i in range(0, 751, 250)]
    history = tmp_path / "eval_history.json"
    history.write_text(json.dumps(records))
    with pytest.raises(RuntimeError, match="3000"):
        final(tmp_path, tmp_path, "cpu")
    report = tmp_path / "step_750_eval_report.json"
    report.write_text("{}")
    with pytest.raises(RuntimeError, match=report.name):
        final(tmp_path, tmp_path, "cpu", step_750=True)
    report.unlink()
    records[-1]["real_ocr_aligned"]["token"]["top1"] = .4
    history.write_text(json.dumps(records))
    with pytest.raises(RuntimeError, match="selected model"):
        final(tmp_path, tmp_path, "cpu", step_750=True)


def tiny_model():
    return ModernBertForMaskedLM(ModernBertConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, pad_token_id=3, bos_token_id=1, eos_token_id=2,
        cls_token_id=6, sep_token_id=4, max_position_embeddings=64, local_attention=8,
        attn_implementation="sdpa",
    ))


def batch(collator):
    row = dict(input_ids=list(range(8, 40)), real_error_spans=[[2, 4]],
               confusable_token_indices=list(range(32)))
    return collator([row, row])


def test_masked_loss():
    model = tiny_model().eval()
    data = batch(Collator(max_length=40))
    labels = torch.from_numpy(data["labels"]).long()
    logits = model(torch.from_numpy(data["input_ids"]),
                   attention_mask=torch.from_numpy(data["attention_mask"])).logits
    expected = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(),
                                                 reduction="sum")
    expected.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    shapes = []
    model.head.register_forward_pre_hook(lambda _, args: shapes.append(args[0].shape))
    actual = masked_loss(model, data, 40)
    assert shapes == [(40, 16)]
    torch.testing.assert_close(actual, expected)
    actual.backward()
    for param, grad in zip(model.parameters(), grads, strict=True):
        torch.testing.assert_close(param.grad, grad, atol=1e-5, rtol=1e-4)


def test_resume(tmp_path):
    def setup():
        model = tiny_model()
        config = dict(lr=3e-5, betas=(.9, .98), weight_decay=.01, steps=10, warmup=2)
        return model, *make_optimizer(model, config), Collator(max_length=40, noise=.03)

    def update(model, optimizer, scheduler, collator):
        return train_step(model, optimizer, scheduler, [batch(collator), batch(collator)],
                          1.)

    original = setup()
    update(*original)
    path = tmp_path / "state.pt"
    save_checkpoint(path, 1, *original, [{"step": 0}])
    expected = update(*original)
    resumed = setup()
    assert restore(path, *resumed) == (1, [{"step": 0}])
    assert update(*resumed) == expected
    torch.testing.assert_close(original[0].state_dict(), resumed[0].state_dict(), rtol=0, atol=0)


def test_slot_capacity():
    labels = np.array([[-100, 9], [11, -100]])
    slots, targets = masked_slots(labels, 3)
    assert slots.tolist() == [1, 2, 0]
    assert targets.tolist() == [9, 11, -100]
    with pytest.raises(ValueError):
        masked_slots(labels, 1)


def test_weighted_sampling():
    assert WEIGHTS == {"general": .75, "domain_clean": .15, "real_ocr_aligned": .10}
    tables = {name: pa.table({"domain": [name]}) for name in WEIGHTS}
    rows = sample_rows(tables, np.random.default_rng(42), 10000)
    for name, weight in WEIGHTS.items():
        assert sum(r["domain"] == name for r in rows)/len(rows) == pytest.approx(weight, abs=.015)


def test_static_noise():
    ids = list(range(10, 110))
    row = dict(input_ids=ids, confusable_token_indices=list(range(100)),
               real_error_spans=[[4, 8]])
    batch = Collator(max_length=128, noise=1)([row], mode="ocr")
    x, y = batch["input_ids"][0], batch["labels"][0]
    assert len(x) == 128 and np.all(x[100:] == 3)
    assert np.array_equal(x == 5, y != -100)
    assert np.array_equal(y[4:8], ids[4:8])
    assert np.sum((x[:100] != ids) & (y[:100] == -100)) == 1
    assert np.all(batch["attention_mask"][0, 100:] == 0)


def test_recovery():
    metric = Recovery()
    metric.update(np.array([8, -100, 9, 10]),
                  np.array([[8, 1, 2, 3, 4], [7, 9, 1, 2, 3], [10, 1, 2, 3, 4]]),
                  [.9, .4, .7], [[0, 1], [2, 4]],
                  ["isolated:voicing", "adjacent:punct_width"])
    result = metric.report()
    assert result["token"]["top1"] == 2/3
    assert result["span"]["overall"]["top1"] == .5
    assert result["span"]["punct_width"]["top5"] == 1
    assert result["span"]["adjacent"]["top1"] == 0
    assert result["span"]["voicing"]["top1"] == 1
    assert result["separation"] == pytest.approx(.4)
    assert result["ece"] == pytest.approx(.8/3)
