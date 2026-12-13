![Sumitsugi • 墨継ぎ • Japanese document recovery](docs/assets/cover.png)

<p align="center">
  <a href="https://github.com/kopigopi/Sumitsugi"><img alt="GitHub · Sumitsugi" height="26" src="https://img.shields.io/badge/GitHub-Sumitsugi-5368d9?logo=github&amp;logoColor=white&amp;labelColor=41444b"></a>
  <a href="https://huggingface.co/kopigopi/Sumitsugi-394M"><img alt="Hugging Face · Sumitsugi-394M" height="26" src="https://img.shields.io/badge/Hugging%20Face-Sumitsugi--394M-ffcc45?logo=huggingface&amp;labelColor=41444b"></a>
  <br>
  <a href="https://huggingface.co/kopigopi/Sumitsugi-394M/blob/main/model.safetensors"><img alt="Safetensors · FP32" height="24" src="https://img.shields.io/badge/Safetensors-FP32-167f76?logo=pytorch&amp;logoColor=ff7959&amp;labelColor=41444b"></a>
  <a href="https://github.com/kopigopi/Sumitsugi/blob/main/LICENSE"><img alt="License · Apache 2.0" height="24" src="https://img.shields.io/badge/License-Apache%202.0-dadfe7?logo=apache&amp;logoColor=white&amp;labelColor=41444b"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/kopigopi/Sumitsugi-394M/tree/main"><strong>📥 Model Download</strong></a> &nbsp;|&nbsp;
  <a href="https://github.com/kopigopi/Sumitsugi/blob/main/docs/recipe.md"><strong>📖 Training Guide</strong></a> &nbsp;|&nbsp;
  <a href="https://github.com/kopigopi/Sumitsugi/blob/main/results/dev-750.json"><strong>📊 Dev Results</strong></a>
  <br>
  <a href="https://github.com/kopigopi/Sumitsugi/blob/main/docs/ja.md">日本語</a> &nbsp;·&nbsp;
  <a href="https://github.com/kopigopi/Sumitsugi/blob/main/docs/zh-CN.md">简体中文</a>
</p>

# Sumitsugi · 墨継ぎ

**Sumitsugi ranks possible readings for damaged Japanese text.** Mark a doubtful token with `<mask>` and the model reads both sides of the gap. A proofreader can compare the alternatives with the scan, or an OCR system can combine them with visual scores.

> 雨が降っているので、**▢** をさして歩いた。<br>
> **傘**　87.03%　　 **かさ**　3.61%　　 **カサ**　3.54%

Here the first three candidates all read *kasa*. Context points to an umbrella, but only the page can tell us which spelling the author used.

Built on [ModernBERT-Ja](https://huggingface.co/sbintuitions/modernbert-ja-310m), Sumitsugi puts the original token in its **top five 81.25%** of the time on 84 development pages with known OCR substitution locations. Its first choice recovers **62.15%** of masked tokens, up from 36.91% for the base model.

## Try one gap

Install PyTorch and Transformers in a Python environment. The example runs on CPU with standard Transformers classes and no remote code.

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

One mask stands for **one tokenizer token**, which can span several characters. The snippet prints the first gap. For several masks, each row of `logits` corresponds to one gap in reading order. A single forward pass scores them in parallel.

## Japanese OCR recovery

| OCR development set | Count | Base | Sumitsugi | Change¹ |
|:---|---:|---:|---:|---:|
| Token · top 1 | 3,083 | 36.91% | **62.15%** | +25.24 |
| Token · top 5 | 3,083 | 54.01% | **81.25%** | +27.25 |
| Full span · exact | 1,410 | 41.28% | **60.21%** | +18.94 |
| Isolated substitution | 1,179 | 46.14% | 62.51% | +16.37 |
| Adjacent substitutions | 231 | 16.45% | **48.48%** | +32.03 |
| Punctuation or character width | 370 | 48.11% | 74.05% | +25.95 |
| Kana voicing | 65 | 69.23% | 64.62% | −4.62 |

¹ Percentage points, calculated before rounding. The last two categories can overlap the isolated and adjacent groups.

**How to read the numbers.** We align OCR drafts to reference pages and mask the reference tokens covered by substitution runs. The surrounding text and the number of missing tokens come from the reference. A span counts only when every covered token is correct. Top 5 measures per-token coverage. The model makes one pass.

The biggest gain came on adjacent substitutions. Sumitsugi recovered **112 of 231** spans in full, compared with 38 for the base model.

<details>
<summary>Evaluation scope and error breakdown</summary>

We selected the model by development token accuracy. These figures measure masked recovery only. Held-out performance, end-to-end character error rate and the effects of upstream error detection remain unmeasured. Insertions and deletions are excluded. Of 1,410 reference spans, 230 consist of a single newline. The kana voicing group contains 65 examples, with 45 correct for the base model and 42 for Sumitsugi.

</details>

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

The learning rate follows a 3,000-step schedule. The published weights come from update 750. General text includes Japanese Wikipedia, KAKEN and Aozora Bunko. Document sources include National Diet Library material and Bank of Japan research papers. The [source manifest](https://github.com/kopigopi/Sumitsugi/blob/main/configs/sources.json) and [PDF inventory](https://github.com/kopigopi/Sumitsugi/blob/main/configs/pdf.json) identify the inputs. Original documents, OCR drafts and training shards are excluded.

### Why 394M?

The upstream name refers to the base model. The saved checkpoint contains **distinct** input embeddings and decoder weights. The release sets `tie_word_embeddings=false` to preserve both matrices when loading. The resulting model has **393,948,160 parameters**. The original FP32 Safetensors file is unchanged.

<details>
<summary>Additional development measurements and provenance</summary>

| Measurement | Base | Sumitsugi |
|:---|---:|---:|
| OCR masked cross-entropy | 3.959 | 1.660 |
| Expected calibration error, 10 bins | 13.89% | 5.01% |
| Mean confidence when correct | 81.38% | 84.66% |
| Mean confidence when wrong | 32.92% | 38.43% |
| Clean documents, top 1 | 63.98% | 66.94% |

The auxiliary split uses 224 clean pages with synthetic OCR-style masks and seed 42. Scores are model probabilities. Validate any automatic replacement threshold on your own scans.

[Training configuration](https://github.com/kopigopi/Sumitsugi/blob/main/results/train-config.json) · [All development measurements](https://github.com/kopigopi/Sumitsugi/blob/main/results/dev-750.json) · [Base revision](https://huggingface.co/sbintuitions/modernbert-ja-310m/tree/77675fc96a7e445e982e2ba90246b816efc74ec6)

</details>

## Work with the code

| Start here | Implementation |
|:---|:---|
| Align substitutions, then map characters to token spans | [Alignment](src/align.py) · [Windows](src/window.py) |
| Sample masks and train on the selected hidden states | [Collator](src/collator.py) · [Training](src/training.py) |
| Inspect selection and scoring | [Evaluation](scripts/evaluate.py) · [Metrics](src/metrics.py) |
| Prepare a new corpus and run the scripts | [Recipe](docs/recipe.md) · [数据准备](docs/data.zh-CN.md) |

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
