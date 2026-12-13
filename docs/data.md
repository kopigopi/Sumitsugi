# Prepare Japanese OCR training data

[Overview](../README.md) · [Training and evaluation](recipe.md)

Run the commands from the repository root with Python 3.13 and `curl`. The transfer test and private backups also require `rclone`. Keep credentials, source documents and model weights out of version control.

## Prepare the corpus and page batches

To include textbooks, create `data_raw/textbook.jsonl` before the first split. Each line describes one page with a `book_id`, a unique `doc_id`, the page `text` and a local image path in `image`. If `configs/book_splits.json` exists, the split script checks that the assignments match the file.

```bash
mkdir -p data_raw data_work dist
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m scripts.setup_model
python -m scripts.sample
python -m scripts.fetch_pdf
python -m scripts.split
python -m scripts.domain pdf
python -m scripts.domain ndl
for source in wiki llm_jp aozora; do python -m scripts.clean "$source"; done
python -m scripts.clean
python -m scripts.mineru prepare
python -m scripts.pack
python -m scripts.verify_pack
python -m pytest -q
```

The scripts store source files in `data_raw` and intermediate data and OCR job states in `data_work`. They sample shards in a fixed order and set the proportions of Wikipedia, research and literary text by token count before adding window overlap. The `llm_jp` source uses Podtech’s KAKEN subset.

Deduplication runs on whole documents or pages. SHA-256 identifies exact duplicates. MinHash over character 5-grams and locality-sensitive hashing retrieve candidate pairs, which count as duplicates at a Jaccard similarity of 0.8 or higher. This search can miss passages shared by otherwise distinct documents.

The PDF downloader uses the `BOJ_PDFs` inventory from `TheFinAI/jp-ocr-source-pdfs` and checks Bank of Japan originals against Git LFS pointers. Both National Diet Library (NDL) collections share book identifiers. NDL has already merged character variants in the second collection’s XML. The parser preserves the annotations and flags characters in the right column of `housetsulist_NDL.tsv`.

## Run OCR

Install the MinerU CLI and sign in. The `run` command sends pages to MinerU. Submit documents you have permission to upload.

```bash
source .venv/bin/activate
mineru-open-api auth
mineru-open-api auth --verify
python -m scripts.mineru run --batch 1
```

`auth --verify` checks the token format. Batch numbers start at 1. Compare the first batch of OCR drafts with the page order in the `ids` array in `data_work/mineru/batches.json`. Page indices (`page_idx`) start at 0. Once the order matches, process the remaining batches, align the drafts and rebuild the pack.

```bash
python -m scripts.mineru run
python -m scripts.align
python -m scripts.pack
python -m scripts.verify_pack
```

## Recover an interrupted batch

The script records each batch in SQLite before submission. Keep the database so the script can identify existing jobs.

- For `auth_rejected`, `rate_rejected` or `upload_not_started`, resolve the authentication, rate limit or connection issue and rerun the batch.
- If the submission status is unknown, the script stops. Check the job in MinerU. For an accepted job, retrieve the result using its task ID and the batch hash from `batches.json`.

```bash
mineru-open-api status TASK_ID --wait -o data_work/mineru/BATCH_HASH/
```

Extract the `content_list` JSON containing `page_idx` into the batch directory. Run `python -m scripts.mineru run` again to import the result.

## Verify and back up the pack

Before alignment, `checks.span_roundtrip` in `dist/qa_report.json` reads `pending MinerU`. After alignment and repacking, check that `passed` is `6`. For a private backup, configure `rclone` and set the destination in `scripts/upload.py`.

## Read training windows

Windows in `dist/dllm_finetune_pack` use zero-based indices and omit BOS and EOS tokens. Parse `ocr_error_profile.json` as `profile`, then pass a list of Parquet rows to `src.collator.Collator(seed=42, profile=profile)`. It returns `input_ids`, `labels` and `attention_mask` as NumPy `int32` arrays.
