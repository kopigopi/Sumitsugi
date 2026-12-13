# Training and evaluation

[Overview](../README.md) · [Data preparation](data.md) · [Run configuration](../results/train-config.json)

## From pages to masks

1. Fetch the [pinned sources](../configs/sources.json) and verify PDF hashes. Split by book before building text windows. The two National Diet Library sources share book identifiers.
2. Normalize text to NFC, filter low-quality text and remove duplicate documents. Preserve character width, punctuation and line breaks. [Generate OCR drafts](data.md#run-ocr) with MinerU. The OCR engine and service version can affect alignments and scores.
3. Align each OCR draft with its reference by character. Discard pairs if the length difference exceeds 15% of the reference length or the edit distance exceeds 25%. Map each run of consecutive substitutions to a half-open token interval.
4. Build windows of up to 2,048 tokens with a 256-token overlap. The [packer](../scripts/pack.py) stores reference and OCR draft token IDs, substitution spans and error categories. The sampler draws windows using the [domain weights](../results/train-config.json).

## Train on TPU

The training run used a single TPU v5e with native TorchTPU 0.2.0, Python 3.13, PyTorch 2.14.1, Transformers 5.24.1 and PyArrow 26.0.1.

Run ten updates to test checkpoint saving and loading. The second command resumes from `latest/state.pt` and continues the same schedule. Use a trusted run directory.

```bash
pack=dist/dllm_finetune_pack
run=dist/run
revision=$(git rev-parse HEAD)
python -m scripts.train "$pack" "$run" --commit "$revision" --smoke
python -m scripts.train "$pack" "$run" --commit "$revision"
```

The full command targets 3,000 updates. Every 250 updates, the trainer evaluates the model and saves `latest/state.pt`. It updates `best/` whenever top-1 token accuracy improves on the OCR development set.

## Evaluate the selected checkpoint

Use the training pack and the run directory containing `train_config.json`, `eval_history.json` and `best/`.

```bash
python -m scripts.evaluate "$pack" "$run"
```

The evaluator checks the development history and reproduces the selected checkpoint’s top-1 score. It then compares the checkpoint with the base model on the OCR test split. Each command requires a complete history through the indicated update and writes its report once.

| Command option | Last update | Selection | Report |
|:---|---:|:---|:---|
| Default | 3,000 | Highest development top-1 accuracy | `final_eval_report.json` |
| `--step-750` | 750 | Update 750 must have been selected | `step_750_eval_report.json` |

## Inspect development results

Print top-1 and top-5 token accuracy at each recorded update from the repository root.

```python
import json
from pathlib import Path

for item in json.loads(Path("results/dev-750.json").read_text()):
    token = item["real_ocr_aligned"]["token"]
    print(item["step"], f'{token["top1"]:.2%}', f'{token["top5"]:.2%}')
```
