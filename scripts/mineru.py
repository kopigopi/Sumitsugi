"""Prepare immutable page batches and submit them once with the authenticated CLI."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import random
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
from urllib.request import urlopen
import zipfile

import pymupdf
from PIL import Image

from scripts.clean import records, work
from scripts.split import P1, P2

root = work/"mineru"


def select(rows, limit=5000):
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"], row["source"]].append(row)
    rng = random.Random(42)
    for group in groups.values():
        rng.shuffle(group)
    chosen = []
    while groups and len(chosen) < limit:
        for key in list(groups):
            chosen.append(groups[key].pop())
            if not groups[key]:
                del groups[key]
            if len(chosen) == limit:
                break
    if not 3000 <= len(chosen) <= 6000:
        raise ValueError(len(chosen))
    return sorted(chosen, key=lambda r: (r["book_id"], r["doc_id"]))


def prepare():
    root.mkdir(exist_ok=True)
    rows = select(records("domain_clean"))
    batches = []
    with zipfile.ZipFile(P1) as first, zipfile.ZipFile(P2) as second:
        archives = {"ndl_p1": first, "ndl_p2": second}
        for i in range(0, len(rows), 24):
            pages = rows[i:i+24]
            ids = [r["doc_id"] for r in pages]
            with pymupdf.open() as pdf:
                for row in pages:
                    archive = archives.get(row["source"])
                    image = row["image"]
                    data = archive.read(image) if archive else Path(image).read_bytes()
                    with Image.open(io.BytesIO(data)) as im:
                        page = pdf.new_page(width=im.width*.48, height=im.height*.48)
                    page.insert_image(page.rect, stream=data)
                content = pdf.tobytes(no_new_id=True)
            if len(content) >= 200_000_000:
                raise ValueError(ids)
            key = hashlib.sha256(content).hexdigest()
            (root/(key+".pdf")).write_bytes(content)
            batches.append(dict(key=key, ids=ids))
    path = root/"batches.json"
    if path.exists() and json.loads(path.read_text()) != batches:
        raise ValueError("Batch mapping changed")
    path.write_text(json.dumps(batches, indent=2))
    print(len(rows), len(batches))


def extract_pages(items, count):
    pages = [[] for _ in range(count)]
    for item in items:
        idx = item["page_idx"]
        if not 0 <= idx < count:
            raise ValueError(idx)
        if item.get("text"):
            pages[idx].append(item["text"])
    if not any(pages):
        raise ValueError("No page-indexed text")
    return ["\n".join(lines) for lines in pages]


def restore_archive(folder, archive):
    with zipfile.ZipFile(archive) as result:
        content, = [name for name in result.namelist() if name.endswith("_content_list.json")]
        (folder/"full.md").write_bytes(result.read("full.md"))
        (folder/"content_list.json").write_bytes(result.read(content))


def retry_download(folder, log):
    match = re.search(r'^Error: download zip: Get "(https://cdn-mineru\.openxlab\.org\.cn/pdf/[^"]+\.zip)"', log, re.M)
    if not match:
        return False
    for attempt in range(5):
        try:
            with tempfile.TemporaryFile() as archive:
                with urlopen(match[1], timeout=120) as response:
                    shutil.copyfileobj(response, archive)
                restore_archive(folder, archive)
            return True
        except (OSError, zipfile.BadZipFile):
            if attempt == 4:
                raise
            time.sleep(2**(attempt+1))


def recover(folder, ids):
    for path in folder.rglob("*.json"):
        data = json.loads(path.read_text())
        if isinstance(data, list) and data and all(isinstance(i, dict) and "page_idx" in i for i in data):
            pages = extract_pages(data, len(ids))
            for doc, text in zip(ids, pages):
                (work/"drafts"/(doc+".txt")).write_text(text)
            return True
    return False


def reserve(db, key):
    with db:
        return db.execute("""
            INSERT INTO jobs VALUES (?, 'pending')
            ON CONFLICT(id) DO UPDATE SET state='pending'
            WHERE jobs.state IN ('auth_rejected', 'rate_rejected', 'upload_not_started')
        """, (key,)).rowcount == 1


def rejection(log, filename):
    # A polling error can follow a successful submission. Retry initial rejections only.
    lines = log.strip().splitlines()
    if len(lines) != 2 or lines[0] != f"Thinking... {filename}":
        return
    if lines[1].startswith("Error: HTTP 401: ") and '"msgCode":"A0202"' in lines[1]:
        return "auth_rejected"
    if lines[1].startswith("Error: HTTP 429: "):
        return "rate_rejected"
    # The TLS handshake failed before the PDF could be sent to object storage.
    if lines[1] == 'Error: Post "https://mineru.net/api/v4/file-urls/batch": net/http: TLS handshake timeout':
        return "upload_not_started"
    if (lines[1].startswith("Error: upload ") and f'{filename}: Put "https://' in lines[1]
            and lines[1].endswith('": net/http: TLS handshake timeout')):
        return "upload_not_started"


def set_state(db, key, state):
    with db:
        db.execute("UPDATE jobs SET state=? WHERE id=? AND state='pending'", (state, key))


def run(batch_number=None):
    subprocess.run(["mineru-open-api", "auth", "--verify"], check=True)
    (work/"drafts").mkdir(exist_ok=True)
    db = sqlite3.connect(root/"state.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, state TEXT)")
    batches = json.loads((root/"batches.json").read_text())
    if batch_number is not None:
        if not 1 <= batch_number <= len(batches):
            raise ValueError(batch_number)
        batches = [batches[batch_number-1]]
    for batch in batches:
        key, ids = batch["key"], batch["ids"]
        pdf = root/(key+".pdf")
        folder = root/key
        folder.mkdir(exist_ok=True)
        if hashlib.sha256(pdf.read_bytes()).hexdigest() != key:
            raise ValueError(key)
        if not reserve(db, key):
            log_path = folder/"cli.log"
            if recover(folder, ids) or (log_path.exists() and retry_download(folder, log_path.read_text())
                                       and recover(folder, ids)):
                set_state(db, key, "done")
                continue
            raise RuntimeError(f"Check existing task for {key} and restore content_list JSON in {folder}")
        for attempt in range(5):
            time.sleep(2**(attempt+1))
            proc = subprocess.run(["mineru-open-api", "extract", str(pdf), "--ocr", "-l", "japan",
                                   "-f", "md,json", "-o", str(folder)+"/", "--timeout", "1800"],
                                  capture_output=True, text=True)
            log = proc.stdout + proc.stderr
            (folder/"cli.log").write_text(log)
            if proc.returncode == 0 or retry_download(folder, log):
                break
            state = rejection(log, pdf.name)
            if state in ("rate_rejected", "upload_not_started") and attempt < 4:
                continue
            if state:
                set_state(db, key, state)
            raise RuntimeError(f"{state or 'Unknown submission state'}: {folder}/cli.log")
        if not recover(folder, ids):
            raise RuntimeError(f"Inspect CLI output in {folder}")
        set_state(db, key, "done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--batch", type=int, help="Run only this 1-based batch number")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        run(args.batch)
