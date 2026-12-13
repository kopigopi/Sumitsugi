import json
from pathlib import Path

from scripts.clean import records, work
from src.align import align, profile
from src.clean import normalize

pack = Path("dist/dllm_finetune_pack")


def main():
    with (work/"aligned.jsonl").open("w") as out:
        for row in records("domain_clean"):
            path = work/"drafts"/(row["doc_id"] + ".txt")
            if path.exists():
                result = align(row["text"], normalize(path.read_text()))
                if result:
                    print(json.dumps(dict(row, **result), ensure_ascii=False), file=out)
    stats = profile(records("aligned"))
    (pack/"ocr_error_profile.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
