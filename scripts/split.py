import json
import random
import zipfile
from collections import Counter
from pathlib import Path

RAW = Path("data_raw")
P1 = RAW / "tosho_all_linejson.zip"
P2 = RAW / "ndlocr_xml.zip"
PDF = json.loads(Path("configs/pdf.json").read_text())["docs"]
TEXTBOOK = RAW / "textbook.jsonl"


def inventory(first=P1, second=P2):
    groups = [Counter(), Counter(), Counter()]
    with zipfile.ZipFile(first) as z:
        for name in z.namelist():
            if name.endswith(".json"):
                groups[0]["ndl-" + Path(name).stem.split("_")[0]] += 1
    with zipfile.ZipFile(second) as z:
        for name in z.namelist():
            if name.endswith(".jpg"):
                groups[1]["ndl-" + name.split("/")[1]] += 1
    for doc in PDF:
        groups[2]["boj-" + Path(doc["file"]).stem] = doc["pages"]
    return groups


def freeze(groups):
    counts = sum(groups, Counter())
    if TEXTBOOK.exists():
        with TEXTBOOK.open() as f:
            counts.update("textbook-" + json.loads(line)["book_id"] for line in f)
    rng = random.Random(42)
    splits = dict.fromkeys(sorted(counts), "train")
    for split, target in [("dev", 115), ("test", 65)]:
        for group in groups:
            keys = sorted(group)
            rng.shuffle(keys)
            pages = 0
            for key in keys:
                if pages >= target:
                    break
                if splits[key] == "train" and counts[key] <= target:
                    splits[key] = split
                    pages += counts[key]
    stats = Counter()
    for book, num in counts.items():
        stats[splits[book]] += num
    print(stats)
    assert 200 <= stats["dev"] <= 500 and 100 <= stats["test"] <= 300
    path = Path("configs/book_splits.json")
    if path.exists():
        assert json.loads(path.read_text()) == splits
    else:
        path.write_text(json.dumps(splits, indent=2) + "\n")


if __name__ == "__main__":
    freeze(inventory())
