![Sumitsugi • 墨継ぎ • Japanese document recovery](docs/assets/cover.png)

<p align="center">
  <a href="https://github.com/kopigopi/Sumitsugi"><img alt="GitHub · Sumitsugi" height="26" src="https://img.shields.io/badge/GitHub-Sumitsugi-5368d9?logo=github&amp;logoColor=white&amp;labelColor=41444b"></a>
  <a href="https://huggingface.co/kopigopi/Sumitsugi-394M"><img alt="Hugging Face · Sumitsugi-394M" height="26" src="https://img.shields.io/badge/Hugging%20Face-Sumitsugi--394M-ffcc45?logo=huggingface&amp;labelColor=41444b"></a>
  <br>
  <a href="https://huggingface.co/kopigopi/Sumitsugi-394M/blob/main/model.safetensors"><img alt="Safetensors · FP32" height="24" src="https://img.shields.io/badge/Safetensors-FP32-167f76?logo=pytorch&amp;logoColor=ff7959&amp;labelColor=41444b"></a>
  <a href="https://github.com/kopigopi/Sumitsugi/blob/main/LICENSE"><img alt="License · Apache 2.0" height="24" src="https://img.shields.io/badge/License-Apache%202.0-dadfe7?logo=apache&amp;logoColor=white&amp;labelColor=41444b"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/kopigopi/Sumitsugi-394M/tree/main"><strong>⇩ Model Download</strong></a> &nbsp;|&nbsp;
  <a href="https://github.com/kopigopi/Sumitsugi/blob/main/docs/recipe.md"><strong>☰ Training Guide</strong></a> &nbsp;|&nbsp;
  <a href="https://github.com/kopigopi/Sumitsugi/blob/main/results/dev-750.json"><strong>↗ Dev Results</strong></a>
  <br>
  <a href="https://github.com/kopigopi/Sumitsugi/blob/main/docs/ja.md">日本語</a> &nbsp;·&nbsp;
  <a href="https://github.com/kopigopi/Sumitsugi/blob/main/docs/zh-CN.md">简体中文</a>
</p>

# Sumitsugi · 墨継ぎ

**Sumitsugi ranks corrections for Japanese OCR text.** Replace an uncertain token with `<mask>`. The model uses the surrounding text to predict which token belongs there.

> 雨が降っているので、**▢** をさして歩いた。<br>
> **傘**　87.03%　　 **かさ**　3.61%　　 **カサ**　3.54%

All three candidates read *kasa* and mean “umbrella” here. Compare them with the scan to identify the original spelling, or combine their probabilities with the OCR engine’s visual scores.

On 84 OCR development pages with known substitution locations, Sumitsugi recovered **62.15%** of masked tokens on its first choice, up from 36.91% for [ModernBERT-Ja](https://huggingface.co/sbintuitions/modernbert-ja-310m). Its top five predictions included the original token **81.25%** of the time.

## Try one gap

Each `<mask>` represents **one token**, which can span several characters. Run this example on CPU with PyTorch and Transformers.

```bash
python -m pip install torch "transformers==5.27.1"
```

```python
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

repo = "kopigopi/Sumitsugi-394M"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForMaskedLM.from_pretrained(repo).eval()

text = "雨が降っているので、<mask>をさして歩いた。"
batch = tokenizer(text, add_special_tokens=False, return_tensors="pt")
positions = batch.input_ids == tokenizer.mask_token_id
with torch.inference_mode():
    logits = model(**batch).logits[positions]
    scores = logits[0].softmax(-1)

for token_id in scores.topk(3).indices.tolist():
    print(tokenizer.decode([token_id]), f"{scores[token_id]:.2%}")
```

For multiple masks, the model scores all positions in one pass. Each row of `logits` corresponds to one mask in reading order. The example prints the top three candidates for the first mask.

## OCR development results

We aligned OCR drafts with reference pages and masked the tokens affected by substitutions. The reference supplied the surrounding text and the number of tokens to predict. We scored each model in one pass and selected the checkpoint with the highest top-1 token accuracy.

| OCR development set | Count | Base | Sumitsugi | Change¹ |
|:---|---:|---:|---:|---:|
| Token · top 1 | 3,083 | 36.91% | **62.15%** | +25.24 |
| Token · top 5 | 3,083 | 54.01% | **81.25%** | +27.25 |
| Span · exact match | 1,410 | 41.28% | **60.21%** | +18.94 |
| Isolated substitution | 1,179 | 46.14% | 62.51% | +16.37 |
| Adjacent substitutions | 231 | 16.45% | **48.48%** | +32.03 |
| Punctuation or character width | 370 | 48.11% | 74.05% | +25.95 |
| Kana voicing | 65 | 69.23% | 64.62% | −4.62 |

¹ Percentage points, calculated before rounding. The last two categories can overlap the isolated and adjacent groups.

A span counts as correct when the first prediction matches every token in it. Of the 1,410 spans, 230 contain a single newline. The largest gain came on adjacent substitutions, where Sumitsugi recovered **112 of 231** spans in full, up from 38 for the base model.

## Training recipe

| Component | Sumitsugi-394M |
|:---|:---|
| Backbone | ModernBERT, 25 layers, 12 heads, hidden size 768 |
| Vocabulary | 102,400 entries, unchanged upstream tokenizer |
| Data mixture | 75% general Japanese, 15% clean document text, 10% aligned OCR |
| Masking | 50% OCR-style, 25% partially revealed, 25% broad random masks |
| Objective | Cross-entropy on masked positions only |
| Batch | 4 sequences × 16 accumulation steps, padded to 2,048 tokens |
| Optimizer | AdamW, peak learning rate 3e-5, 150 warmup steps, cosine decay |
| Hardware | One TPU v5e, BF16 autocast and FP32 prediction-head normalization |

The [source manifest](https://github.com/kopigopi/Sumitsugi/blob/main/configs/sources.json) lists Japanese Wikipedia, KAKEN, Aozora Bunko and National Diet Library materials. The [PDF inventory](https://github.com/kopigopi/Sumitsugi/blob/main/configs/pdf.json) lists Bank of Japan research papers.

Sumitsugi has **393,948,160 parameters**. Setting `tie_word_embeddings=false` preserves the separate input embedding and decoder matrices when loading the FP32 weights.

<details>
<summary>Checkpoint, calibration and clean document results</summary>

The published checkpoint comes from update 750 of a 3,000-step learning rate schedule.

| Measurement | Base | Sumitsugi |
|:---|---:|---:|
| OCR masked cross-entropy | 3.959 | 1.660 |
| Expected calibration error, 10 bins | 13.89% | 5.01% |
| Mean confidence when correct | 81.38% | 84.66% |
| Mean confidence when wrong | 32.92% | 38.43% |
| Clean documents, top 1 | 63.98% | 66.94% |

The clean document evaluation used 224 pages with synthetic OCR-style masks and seed 42. For automatic correction, set the probability threshold using labeled examples from your scans.

[Training configuration](https://github.com/kopigopi/Sumitsugi/blob/main/results/train-config.json) · [All development measurements](https://github.com/kopigopi/Sumitsugi/blob/main/results/dev-750.json) · [Base revision](https://huggingface.co/sbintuitions/modernbert-ja-310m/tree/77675fc96a7e445e982e2ba90246b816efc74ec6)

</details>

## Work with the code

| Start here | Implementation |
|:---|:---|
| Align substitutions, then map characters to token spans | [Alignment](src/align.py) · [Windows](src/window.py) |
| Sample masks and train on the selected hidden states | [Collator](src/collator.py) · [Training](src/training.py) |
| Inspect selection and scoring | [Evaluation](scripts/evaluate.py) · [Metrics](src/metrics.py) |
| Prepare a new corpus and run the scripts | [Data preparation](docs/data.md) · [Training and evaluation](docs/recipe.md) |

To run the CPU tests on Linux, use Python 3.13 with `curl` and `rclone` on PATH. The tokenizer setup downloads public files. The transfer test uses local directories.

```bash
git clone https://github.com/kopigopi/Sumitsugi.git
cd Sumitsugi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m scripts.setup_model
python -m pytest -q
```

## Attribution

Sumitsugi builds on [SB Intuitions’ Japanese ModernBERT](https://huggingface.co/sbintuitions/modernbert-ja-310m) and the [ModernBERT architecture](https://arxiv.org/abs/2412.13663). When citing the results, please name Sumitsugi-394M and the masked recovery protocol.

[Apache 2.0](LICENSE) applies to this project’s contributions. The upstream model and tokenizer retain their [MIT notice](LICENSE.upstream). Source datasets have their own terms.
