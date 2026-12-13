import json
import resource
import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from scripts.clean import records, work
from src.window import chunks, pattern

pack = Path("dist/dllm_finetune_pack")
ints = pa.list_(pa.int32())
schema = pa.schema([("doc_id", pa.string()), ("book_id", pa.string()), ("source", pa.string()),
                    ("input_ids", ints), ("confusable_token_indices", ints),
                    ("real_error_spans", pa.list_(ints)), ("error_types", pa.list_(pa.string())),
                    ("ocr_draft_ids", ints)])


class Writer:
    def __init__(self, folder, split):
        self.folder, self.split = folder, split
        self.rows = []
        self.writer = None
        self.paths = []
        self.stats = Counter()

    def append(self, row):
        self.rows.append(row)
        self.stats["windows"] += 1
        self.stats["tokens"] += len(row["input_ids"])
        if len(self.rows) == 512:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        if not self.writer:
            path = self.folder / f"{self.split}-{len(self.paths):04d}.parquet"
            self.paths.append(path)
            self.writer = pq.ParquetWriter(path, schema, compression="zstd",
                                           use_dictionary=["source", "book_id", "doc_id"])
        self.writer.write_table(pa.Table.from_pylist(self.rows, schema=schema))
        self.rows.clear()
        if self.paths[-1].stat().st_size >= 63_000_000:
            self.writer.close()
            self.writer = None

    def finish(self):
        self.flush()
        if self.writer:
            self.writer.close()
        return dict(self.stats, shards={p.name: p.stat().st_size for p in self.paths})


def main():
    tok = AutoTokenizer.from_pretrained("data_raw/tok")
    pack.mkdir(parents=True, exist_ok=True)
    shutil.copy("configs/book_splits.json", pack)
    profile = pack/"ocr_error_profile.json"
    frequent = json.loads(profile.read_text())["frequent"] if profile.exists() else []
    confusable = pattern(frequent)
    manifest = dict(version=1, seed=42, schema=str(schema), span="[start_tok,end_tok)",
                    window=2048, overlap=256, add_special_tokens=False,
                    tokenizer=json.loads(Path("configs/model.json").read_text()),
                    sources=json.loads(Path("configs/sources.json").read_text()),
                    pdf=json.loads(Path("configs/pdf.json").read_text()),
                    ndl="国立国会図書館 PDM OCR データセット part1/2 加工済み・二次利用可",
                    splits={})
    datasets = {"general": "general", "domain_clean": "domain_clean"}
    if profile.exists():
        datasets["real_ocr_aligned"] = "aligned"
    for name, source in datasets.items():
        folder = pack/name
        folder.mkdir(exist_ok=True)
        for path in folder.glob("*.parquet"):
            path.unlink()
        writers = {}
        with ExitStack() as stack:
            for row in records(source):
                split = row["split"]
                if name == "domain_clean" and split == "test":
                    continue
                if split not in writers:
                    audit = None
                    if source == "aligned":
                        audit = stack.enter_context((work/f"{split}.audit").open("w"))
                    writers[split] = Writer(folder, split), audit
                writer, audit = writers[split]
                writer.stats["documents"] += 1
                for chunk in chunks(row, tok, confusable, audit):
                    if source == "aligned":
                        writer.stats["error_spans"] += len(chunk["real_error_spans"])
                    writer.append(chunk)
        manifest["splits"][name] = {k: w.finish() for k, (w, _) in writers.items()}
        print(name, manifest["splits"][name], flush=True)
    (pack/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("peak KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    main()
