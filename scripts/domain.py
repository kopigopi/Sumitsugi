import hashlib
import json
import random
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pymupdf
from PIL import Image, ImageFilter
from scripts.split import RAW, P1, P2, PDF, TEXTBOOK

WORK = Path("data_work")
splits = json.loads(Path("configs/book_splits.json").read_text())


def page(book, key, source, text, image):
    return dict(book_id=book, doc_id=source + "-" + key, source=source,
                split=splits[book], text=text, image=image)


def scans():
    with zipfile.ZipFile(P1) as z:
        for name in z.namelist():
            if not name.endswith(".json"):
                continue
            key = Path(name).stem
            image = name.replace("/json/", "/img/")[:-5] + ".jpg"
            z.getinfo(image)
            boxes = json.loads(z.read(name))["boxes"]
            text = "\n".join(b["text"] or "" for b in boxes)
            yield page("ndl-" + key.split("_")[0], key, "ndl_p1", text, image)
    # NDL supplies already collapsed references. Preserve them and tag affected positions.
    pairs = [line.split("\t") for line in (RAW/"housetsulist_NDL.tsv").read_text().splitlines()]
    collapsed = {b for a, b in pairs if a != b}
    with zipfile.ZipFile(P2) as z:
        for name in z.namelist():
            if not name.endswith(".xml"):
                continue
            book = Path(name).stem
            for node in ET.fromstring(z.read(name)).iterfind(".//{*}PAGE"):
                img = node.attrib["IMAGENAME"]
                image = str(Path(name).parents[1] / "img" / img)
                z.getinfo(image)
                text = "\n".join(x.get("STRING", "") for x in node.iterfind(".//{*}LINE"))
                row = page("ndl-" + book, book + "-" + Path(img).stem, "ndl_p2", text, image)
                row["collapsed_chars"] = "".join(sorted(set(text) & collapsed))
                yield row
    if TEXTBOOK.exists():
        with TEXTBOOK.open() as f:
            for line in f:
                d = json.loads(line)
                yield page("textbook-" + d["book_id"], d["doc_id"], "textbook", d["text"], d["image"])


def render(doc):
    path = RAW/"boj"/doc["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == doc["sha256"]
    book = "boj-" + path.stem
    assert book in splits
    with pymupdf.open(path) as pdf:
        for p in pdf:
            blocks = p.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]
            lines = [line for b in blocks for line in b["lines"]]
            if not lines or sum(line["dir"][0] > .95 for line in lines) < .9 * len(lines):
                continue
            text = "\n\n".join("\n".join("".join(s["text"] for s in line["spans"])
                                        for line in b["lines"]) for b in blocks)
            if len(text.strip()) < 50:
                continue
            key = f"{book}-{p.number:04d}"
            rng = random.Random(key)
            medium = p.number % 2
            pix = p.get_pixmap(dpi=150, colorspace=pymupdf.csGRAY)
            im = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            im = im.rotate(rng.uniform(-1, 1) * (.25 + .45 * medium),
                           resample=Image.Resampling.BILINEAR, fillcolor=255, expand=True)
            dest = WORK/"render"/(key + ".jpg")
            im.filter(ImageFilter.GaussianBlur(.45 + medium * .45)).save(dest, quality=88-20*medium)
            yield page(book, key, "fin_pdf", text, str(dest))


if __name__ == "__main__":
    (WORK/"render").mkdir(exist_ok=True)
    kind = sys.argv[1]
    rows = scans() if kind == "ndl" else (r for doc in PDF for r in render(doc))
    with (WORK/(kind + ".jsonl")).open("w") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
