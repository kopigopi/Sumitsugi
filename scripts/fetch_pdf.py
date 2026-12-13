"""Match publisher originals to the pinned TheFinAI Git LFS pointers."""
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf

REV = "41435899bda8e47db4a9a61ea9f40feb1c10aed7"
API = f"https://huggingface.co/api/datasets/TheFinAI/jp-ocr-source-pdfs/tree/{REV}/BOJ_PDFs"
BASE = "https://www.imes.boj.or.jp/research/papers/japanese/"
root = Path("data_raw/boj")


def fetch(item):
    name = Path(item["path"]).name
    path = root / name
    if not path.exists():
        result = subprocess.run(["curl", "-4fsSL", "--max-time", "90", "--retry", "2",
                                 BASE + name, "-o", path])
        if result.returncode:
            return
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    pointer = (f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\n"
               f"size {path.stat().st_size}\n").encode()
    if hashlib.sha1(b"blob %d\0" % len(pointer) + pointer).hexdigest() != item["oid"]:
        path.unlink()
        return
    with pymupdf.open(path) as pdf:
        return dict(file=name, sha256=digest, pages=len(pdf))


if __name__ == "__main__":
    root.mkdir(parents=True, exist_ok=True)
    items = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "4", API]))
    items = [i for i in reversed(items) if re.fullmatch(r"BOJ_PDFs/kk\d+-\d+-\d+\.pdf", i["path"])]
    docs = []
    with ThreadPoolExecutor(5) as pool:
        for doc in pool.map(fetch, items[:72]):
            if doc and sum(d["pages"] for d in docs) + doc["pages"] <= 1980:
                docs.append(doc)
                print(doc["file"], sum(d["pages"] for d in docs), flush=True)
    Path("configs/pdf.json").write_text(json.dumps(dict(revision=REV, base=BASE, docs=docs), indent=2))
