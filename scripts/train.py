"""Run a ten-update smoke test, then resume the same schedule through step 3000."""
import argparse
import json
import os
import platform
import shutil
import time
from importlib.metadata import version
from pathlib import Path

import torch
from transformers import AutoTokenizer

from scripts.evaluate import dev, load_model, score, write_json
from src.collator import Collator
from src.pack import WEIGHTS, read_split, sample_rows
from src.training import make_optimizer, restore, save_checkpoint, train_step


def sync_release(output, destination, new_best):
    if not os.path.ismount("/content/drive"):
        raise RuntimeError("Colab Drive is unmounted")
    files = list((output / "best").iterdir()) if new_best else []
    files.extend(output / name for name in (
        "train_config.json", "train_metrics.jsonl", "eval_history.json", "latest/state.pt"
    ))
    for source in files:
        target = destination / source.relative_to(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(f".{target.name}.partial")
        shutil.copyfile(source, temp)
        if temp.stat().st_size != source.stat().st_size:
            raise OSError(f"Incomplete copy of {source}")
        temp.replace(target)
    os.sync()


def run(args):
    import torch_tpu

    device = torch.device("tpu")
    output = args.output
    latest = output / "latest" / "state.pt"
    latest.parent.mkdir(parents=True, exist_ok=True)
    config = dict(model=json.loads(Path("configs/model.json").read_text()),
                  commit=args.commit, seed=42, weights=WEIGHTS, noise=.03,
                  modes=dict(ocr=.5, partial=.25, wide=.25), length=args.length,
                  micro_batch=8192 // args.length, grad_accum=args.length // 128,
                  lr=3e-5, betas=[.9, .98], weight_decay=.01, max_grad_norm=1.,
                  optimizer="AdamW", schedule="cosine", warmup=150, steps=3000,
                  eval_interval=250, attention=args.attention, autocast="bf16",
                  gradient_checkpointing=True, reason=args.reason,
                  environment=dict(python=platform.python_version(), device=torch.tpu.get_device_name(),
                                   devices=torch.accelerator.device_count(),
                                   packages={p: version(p) for p in
                                             ("torch", "torch_tpu", "transformers", "pyarrow",
                                              "safetensors", "numpy")}))
    config_path = output / "train_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        for key in config.keys() - {"environment"}:
            if previous[key] != config[key]:
                raise ValueError(f"Resume configuration differs at {key}")
    write_json(config_path, config)
    torch.manual_seed(config["seed"])
    model = load_model(config, device)
    model.gradient_checkpointing_enable()
    optimizer, scheduler = make_optimizer(model, config)
    profile = json.loads((args.root / "ocr_error_profile.json").read_text())
    collator = Collator(config["seed"], profile, args.length, config["noise"])
    state = model, optimizer, scheduler, collator
    history_path = output / "eval_history.json"
    log = output / "train_metrics.jsonl"
    if latest.exists():
        start, history = restore(latest, *state)
        print("Restored", start, flush=True)
    else:
        start = 0
        history = [dict(step=0, **dev(model, args.root, profile))]
        print(history[0], flush=True)
    write_json(history_path, history)
    if log.exists():
        lines = log.read_text().splitlines(keepends=True)[:start]
        if len(lines) != start or (start and json.loads(lines[-1])["step"] != start):
            raise RuntimeError("Incomplete training log")
        log.write_text("".join(lines))
    tables = {name: read_split(args.root, name, "train") for name in WEIGHTS}
    for step in range(start + 1, (10 if args.smoke else config["steps"]) + 1):
        then = time.monotonic()
        batches = [collator(sample_rows(tables, collator.rng, config["micro_batch"]))
                   for _ in range(config["grad_accum"])]
        result = train_step(model, optimizer, scheduler, batches, config["max_grad_norm"])
        seconds = time.monotonic() - then
        tokens = sum(int(b["attention_mask"].sum()) for b in batches)
        record = dict(step=step, seconds=seconds, tokens_per_second=tokens / seconds, **result)
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        with log.open("a") as stream:
            print(line, file=stream)
        if step % config["eval_interval"] == 0:
            current = dict(step=step, **dev(model, args.root, profile))
            print(current, flush=True)
            new_best = not history[1:] or score(current) > max(map(score, history[1:]))
            if new_best:
                best = output / "best"
                model.save_pretrained(best)
                source = config["model"]
                AutoTokenizer.from_pretrained(
                    source["id"], revision=source["revision"]
                ).save_pretrained(best)
            history.append(current)
            write_json(history_path, history)
            save_checkpoint(latest, step, *state, history)
            if args.drive:
                sync_release(output, args.drive, new_best)
                print("Drive synced", step, flush=True)
        elif step == 10:
            save_checkpoint(latest, step, *state, history)
            if restore(latest, *state) != (step, history):
                raise RuntimeError("Checkpoint round trip failed")
            print("Restored smoke checkpoint", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--length", type=int, choices=[1024, 2048], default=2048)
    parser.add_argument("--attention", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument("--reason", default="")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--drive", type=Path, help="Release directory on mounted Colab Drive")
    run(parser.parse_args())
