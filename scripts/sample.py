import json
import resource
import subprocess
from pathlib import Path

from datasets import load_dataset

sources = json.loads(Path("configs/sources.json").read_text())
names = {"wiki": "wiki.parquet", "llm_jp": "llm.jsonl.gz", "aozora": "aozora.jsonl.gz"}
for key, url in sources.items():
    dest = Path("data_raw") / names.get(key, url.split("/")[-1])
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        subprocess.run(["curl", "-4fsSL", "--retry", "5", "-C", "-", url, "-o", tmp], check=True)
        tmp.rename(dest)

for key, limit in zip(names, [50_000_000, 125_000_000, 20_000_000]):
    kind = "parquet" if key == "wiki" else "json"
    ds = load_dataset(kind, data_files="data_raw/" + names[key], split="train", streaming=True)
    total = 0
    with open(f"data_work/{key}.jsonl", "w") as out:
        for index, row in enumerate(ds):
            text = row["text"]
            if not 800 <= len(text) <= 100000:
                continue
            doc = key + "-" + str(row.get("id", index))
            if key == "wiki":
                text = row["title"] + "\n\n" + text
            print(json.dumps(dict(source=key, book_id=doc, doc_id=doc, text=text),
                             ensure_ascii=False), file=out)
            total += len(text)
            if total >= limit:
                break
    print(key, total, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)
