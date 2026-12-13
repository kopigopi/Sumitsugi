"""Compare the selected checkpoint and base model on the OCR test split."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForMaskedLM

from src.collator import Collator
from src.metrics import Recovery
from src.pack import read_split
from src.training import predict


def load_model(config, device, best=None):
    source = config["model"]
    kwargs = {} if best else {"revision": source["revision"]}
    return AutoModelForMaskedLM.from_pretrained(
        best or source["id"], attn_implementation=config["attention"], **kwargs
    ).to(device)


@torch.no_grad()
def evaluate(model, rows, profile, real):
    model.eval()
    collator = Collator(seed=42, profile=profile, max_length=2048)
    metric = Recovery()
    loss = 0.
    batches = [collator([row], mode="real" if real else "ocr") for row in rows]
    capacity = max(np.count_nonzero(b["labels"] != -100) for b in batches)
    for row, batch in zip(rows, batches, strict=True):
        labels = batch["labels"][0]
        count = np.count_nonzero(labels != -100)
        if not count:
            continue
        logits, targets = predict(model, batch, capacity)
        nll = F.cross_entropy(logits, targets, reduction="sum")
        probs, ids = logits.softmax(-1).topk(5)
        ids, probs = ids.cpu().numpy(), probs.cpu().numpy()
        loss += nll.item()
        metric.update(labels, ids[:count], probs[:count, 0],
                      row["real_error_spans"] if real else [],
                      row["error_types"] if real else [])
    report = metric.report()
    result = dict(pages=len(rows), loss=loss / len(metric.hits))
    if real:
        return result | report
    return result | report["token"]


def dev(model, root, profile):
    return {domain: evaluate(model, read_split(root, domain, "dev").to_pylist(),
                             profile, domain == "real_ocr_aligned")
            for domain in ("real_ocr_aligned", "domain_clean")}


def score(record):
    return record["real_ocr_aligned"]["token"]["top1"]


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def final(root, output, device, *, step_750=False):
    config = json.loads((output / "train_config.json").read_text())
    history = json.loads((output / "eval_history.json").read_text())
    end = 750 if step_750 else 3000
    report = output / ("step_750_eval_report.json" if step_750 else "final_eval_report.json")
    if report.exists() or [r["step"] for r in history] != list(range(0, end + 1, 250)):
        raise RuntimeError(f"Evaluation requires history through step {end} and no prior {report.name}")
    best = max(history[1:], key=score)
    if step_750 and best["step"] != 750:
        raise RuntimeError(f"The selected model is from step {best['step']}, expected step 750")
    profile = json.loads((root / "ocr_error_profile.json").read_text())
    model = load_model(config, device, output / "best")
    selected = dict(step=best["step"], **dev(model, root, profile))
    if score(selected) != score(best):
        raise RuntimeError(f"Reloaded OCR top-1 accuracy is {score(selected)}, expected {score(best)}")
    rows = read_split(root, "real_ocr_aligned", "test").to_pylist()
    selected["test"] = evaluate(model, rows, profile, True)
    del model
    baseline = dict(history[0], test=evaluate(load_model(config, device), rows, profile, True))
    write_json(report, dict(best=selected, baseline=baseline, config=config,
                            dev_top1_gain=score(selected) - score(baseline)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step-750", action="store_true",
                        help="Evaluate a run paused at step 750 with that checkpoint selected")
    args = parser.parse_args()
    import torch_tpu

    final(args.root, args.output, torch.device("tpu"), step_750=args.step_750)
