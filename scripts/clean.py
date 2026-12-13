import json
import resource
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from src.clean import Index, normalize, quality, signature

work = Path("data_work")
targets = {"wiki": 18_000_000, "llm_jp": 46_800_000, "aozora": 7_200_000}


def records(name):
    with (work / (name + ".jsonl")).open() as f:
        for line in f:
            yield json.loads(line)


def prepare(source):
    tok = Tokenizer.from_file("data_raw/tok/tokenizer.json")
    total = 0
    with (work/(source+".sig.jsonl")).open("w") as out:
        for row in records(source):
            text = normalize(row["text"])
            if not quality(text):
                continue
            row.update(text=text, split="train", sig=signature(text).tobytes().hex(),
                       tokens=len(tok.encode(text, add_special_tokens=False)))
            print(json.dumps(row, ensure_ascii=False), file=out)
            total += row["tokens"]
            if total > targets[source]*1.1:
                break
    print(source, total, flush=True)


def clean():
    index = Index()
    with (work/"domain_clean.jsonl").open("w") as out:
        for split in ("dev", "test", "train"):
            for source in ("pdf", "ndl"):
                for row in records(source):
                    if row["split"] != split:
                        continue
                    text = normalize(row["text"])
                    if len(text) < 5 or index.duplicate(text, signature(text)):
                        continue
                    if quality(text):
                        row["text"] = text
                        print(json.dumps(row, ensure_ascii=False), file=out)
    with (work/"general.jsonl").open("w") as out:
        for source, target in targets.items():
            total = 0
            for row in records(source+".sig"):
                sig = np.frombuffer(bytes.fromhex(row.pop("sig")), np.uint64).reshape(16, 5)
                if index.duplicate(row["text"], sig):
                    continue
                total += row.pop("tokens")
                print(json.dumps(row, ensure_ascii=False), file=out)
                if total >= target:
                    break
            print(source, total)
    index.file.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        prepare(sys.argv[1])
    else:
        clean()
    print("peak KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
