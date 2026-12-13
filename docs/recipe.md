# Training and evaluation

[Overview](../README.md) · [Data preparation in Chinese](data.zh-CN.md) · [Run configuration](../results/train-config.json)

## From pages to masks

1. Fetch the [pinned sources](../configs/sources.json) and verify PDF hashes. Split by book before building text windows. The two National Diet Library sources share book identifiers.
2. Normalize to NFC, filter low-quality text and deduplicate documents. Preserve width, punctuation and line breaks. The [preparation commands](data.zh-CN.md) require separate access to the MinerU OCR service. Only submit material you have permission to process.
3. Align the OCR draft to its reference with character edit operations. Discard pairs whose lengths differ by more than 15% of the reference or whose edit distance exceeds 25%. Group adjacent substitutions and map each run to a half-open token interval. Insertions and deletions do not become targets.
4. Build windows of up to 2,048 tokens with 256-token overlap. The [packer](../scripts/pack.py) stores the reference IDs, OCR draft IDs, substitution spans and error categories. Training draws examples by domain rather than by corpus size.

The training corpus and OCR service outputs are not bundled. Regenerating drafts with another engine or service revision can change the alignments and scores. The original run configuration records the training revision for provenance. Use your own checkout revision for a new run.

## Train on TPU

The reference environment used Python 3.13, PyTorch 2.14.1, TorchTPU 0.2.0, Transformers 5.24.1 and PyArrow 26.0.1 on one v5e. Use an environment with native TorchTPU. The CPU test requirements are separate.

After preparing the pack, start with ten updates. The second command resumes the same schedule from the trusted state in the output directory.

```bash
pack=dist/dllm_finetune_pack
run=dist/run
revision=$(git rev-parse HEAD)
python -m scripts.train "$pack" "$run" --commit "$revision" --smoke
python -m scripts.train "$pack" "$run" --commit "$revision"
```

The full command targets 3,000 updates. It evaluates every 250 updates, saves training state to `latest/state.pt`, and replaces `best/` when OCR development token top-1 improves. The published model contains inference weights only. Its input and decoder matrices are distinct. Verify weight sharing on your training backend before comparing runs.

## Evaluate a completed run

```bash
python -m scripts.evaluate "$pack" "$run"
```

The evaluator checks the full development history, reloads the selected model and reproduces the development score before comparing it with the base model on the test split. It writes `final_eval_report.json`. For a separately planned evaluation of a run paused at exactly step 750 with that step selected, add `--step-750`. This writes `step_750_eval_report.json` separately. Neither command accepts a standalone Hub download in place of the training run directory. Keep test results out of model selection.

## Inspect the published numbers

[Development measurements](../results/dev-750.json) include steps 0, 250, 500 and 750. To check the token recovery curve without accessing the corpus, run the following from the repository root.

```python
import json
from pathlib import Path

for item in json.loads(Path("results/dev-750.json").read_text()):
    token = item["real_ocr_aligned"]["token"]
    print(item["step"], f'{token["top1"]:.2%}', f'{token["top5"]:.2%}')
```
