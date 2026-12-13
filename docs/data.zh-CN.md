# Sumitsugi · 日语 OCR 训练数据准备

从仓库根目录运行。使用 Python 3.13、curl 和 rclone。OCR 阶段需要安装并登录 MinerU CLI，会向外部服务发送页面。仅处理有权上传的文档。不要将凭据、原文或模型权重提交到代码仓库。

## 离线推理前的数据准备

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

原始语料保存在 data_raw，逐行中间结果和推理状态位于 data_work。通用语料按固定分片顺序采样，llm-jp 使用 Podtech 的 KAKEN 子集。维基、科研和文学占比按窗口重叠前的 token 数控制。SHA-256 和字符 5-gram MinHash 以整篇或单页为单位，候选用 Jaccard ≥ 0.8 复核。LSH 是概率检索，不能保证发现所有局部复用。

现代 PDF 使用 TheFinAI/jp-ocr-source-pdfs 的 BOJ_PDFs 清单，按 Git LFS 指针校验日本银行原件。NDL 两部分共享馆藏号。part2 的 XML 已经包摂，TSV 右列用于标记可能受影响的字符，保留标注原文。可选教材在首次切分前提供 data_raw/textbook.jsonl，每行包含 book_id、唯一 doc_id、text 和本地页图路径 image。冻结后的切分表只校验，不自动替换。

## 认证后推理、验收与发布

```bash
source .venv/bin/activate
mineru-open-api auth
mineru-open-api auth --verify
python -m scripts.mineru run --batch 1
```

`auth --verify` 仅检查 Token 格式。`--batch` 从 1 开始计数。核对真实返回的页序、草稿与对齐结果后再执行全量流程。初始请求明确被拒绝时，SQLite 记录 `auth_rejected` 或 `rate_rejected`，解决认证或限流后可重跑同一批。

```bash
python -m scripts.mineru run
python -m scripts.align
python -m scripts.pack
python -m scripts.verify_pack
```

如需私有备份，先在本地配置 rclone，并检查 `scripts/upload.py` 中的目标目录。训练数据不属于公开发布物。

data_work/mineru/batches.json 中的 ids 按 PDF 页序排列，page_idx 从 0 起算。SQLite 在提交前登记批次，遇到提交结果未知的中断会停止。核对 MinerU 任务记录后，可用 `mineru-open-api status TASK_ID --wait -o data_work/mineru/BATCH_HASH/` 取回结果，将含 page_idx 的 content_list JSON 解压至对应目录，再运行推理命令。不要删除状态库或重新提交已受理的批次。

dist/dllm_finetune_pack 中的窗口不加 BOS/EOS，索引从 0 起算。训练端用 `src.collator.Collator(seed=42, profile=profile)` 处理 Parquet 行列表，profile 传入解析后的 ocr_error_profile.json。返回 NumPy int32 的 input_ids、labels 和 attention_mask。Phase A 的 QA 跳过真实错误往返检查，发布要求六项通过。
