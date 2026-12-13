import json
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
import re
import resource
import string

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from scripts.clean import records
from scripts.pack import pack, schema, work
from src.align import profile as error_profile
from src.collator import Collator

full = re.compile("[、。「」『』【】！？！，．：；（）]")
half = re.compile("[" + re.escape(string.punctuation) + "｡､｢｣･]")


def smoke(rows, tokenizer, profile):
    collate = Collator(profile=profile)
    samples = []
    for i in range(100):
        batch = [rows[(i*8+j) % len(rows)] for j in range(8)]
        result = collate(batch)
        ids, labels = result["input_ids"], result["labels"]
        mask = ids == 5
        assert np.all(mask.any(axis=1)) and np.all(labels[~mask] == -100)
        assert not mask[result["attention_mask"] == 0].any()
        for j, row in enumerate(batch):
            restored = np.where(mask[j], labels[j], ids[j])
            assert np.array_equal(restored[:len(row["input_ids"])], row["input_ids"])
        if i < 20:
            start = max(0, np.flatnonzero(mask[0])[0]-35)
            samples.append(f"{i+1} {batch[0]['doc_id']}\n" +
                           tokenizer.decode(batch[0]["input_ids"][start:start+96]) + "\n" +
                           tokenizer.decode(ids[0, start:start+96].tolist(), skip_special_tokens=False))
    Path("dist/mask_samples.txt").write_text("\n\n".join(samples)+"\n")


def verify():
    tok = Tokenizer.from_file("data_raw/tok/tokenizer.json")
    splits = json.loads((pack/"book_splits.json").read_text())
    assert splits == json.loads(Path("configs/book_splits.json").read_text())
    manifest = json.loads((pack/"manifest.json").read_text())
    assert manifest["tokenizer"] == json.loads(Path("configs/model.json").read_text())
    stats, books = defaultdict(Counter), defaultdict(set)
    rows, lengths = [], []
    checked = 0
    for name, partitions in manifest["splits"].items():
        for split, info in partitions.items():
            files = sorted((pack/name).glob(split+"-*.parquet"))
            assert {p.name: p.stat().st_size for p in files} == info["shards"]
            aligned = name == "real_ocr_aligned"
            span_count = 0
            count = 0
            docs = set()
            with ((work/f"{split}.audit").open() if aligned else nullcontext()) as audit:
                for path in files:
                    parquet = pq.ParquetFile(path)
                    assert parquet.schema_arrow == schema
                    for batch in parquet.iter_batches(batch_size=256):
                        for row in batch.to_pylist():
                            doc, book = row["doc_id"], row["book_id"]
                            docs.add(doc)
                            books[split].add(book)
                            assert splits.get(book, "train" if name == "general" else None) == split
                            ids, draft = row["input_ids"], row["ocr_draft_ids"]
                            assert 0 < len(ids) <= 2048 and 5 not in ids
                            assert min(ids+draft) >= 0 and max(ids+draft) < 102400
                            assert all(0 <= k < len(ids) for k in row["confusable_token_indices"])
                            spans = row["real_error_spans"]
                            assert len(spans) == len(row["error_types"])
                            if aligned:
                                span_count += len(spans)
                                assert draft or split == "train"
                                key, originals = json.loads(next(audit))
                                assert key == doc and len(originals) == len(spans)
                                for (a, b), original in zip(spans, originals):
                                    assert 0 <= a < b <= len(ids)
                                    if checked < 200:
                                        assert original in tok.decode(ids[a:b])
                                if spans and checked < 200:
                                    checked += 1
                            else:
                                assert not spans and not draft
                            text = tok.decode(ids)
                            count += len(ids)
                            lengths.append(len(ids))
                            stats[split].update(tokens=len(ids), unk=ids.count(0),
                                                full=len(full.findall(text)), half=len(half.findall(text)))
                            if len(rows) < 800:
                                rows.append(row)
                assert count == info["tokens"] and len(docs) == info["documents"]
                if aligned:
                    assert span_count == info["error_spans"]
    for key in books:
        assert all(not books[key] & books[other] for other in books if other != key)
        s = stats[key]
        assert s["unk"] < .001*s["tokens"] and s["half"] and .001 < s["full"]/s["half"] < 1000
    total = sum(lengths)
    assert 50_000_000 <= total <= 200_000_000
    profile = {}
    if "real_ocr_aligned" in manifest["splits"]:
        assert checked == 200 and set(manifest["splits"]["real_ocr_aligned"]) == {"train", "dev", "test"}
        profile = json.loads((pack/"ocr_error_profile.json").read_text())
        training = (row for row in records("aligned") if row["split"] == "train")
        assert profile == json.loads(json.dumps(error_profile(training)))
    smoke(rows, tok, profile)
    report = dict(passed=5+int(checked == 200), split_stats=stats, total_tokens=total,
                  checks=dict(book_leakage="pass", vocabulary="pass", punctuation="pass",
                              span_roundtrip="pass" if checked == 200 else "pending MinerU",
                              lengths="pass", collator="pass"),
                  length_percentiles_0_25_50_75_100=np.percentile(lengths, [0,25,50,75,100]).tolist(),
                  span_rows=checked, batches=100, samples=20,
                  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path("dist/qa_report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    verify()
