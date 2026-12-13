"""Read only the requested split, keeping the training corpus in Arrow."""
import pyarrow.parquet as pq

WEIGHTS = {"general": .75, "domain_clean": .15, "real_ocr_aligned": .10}


def read_split(root, domain, split):
    paths = sorted((root/domain).glob(f"{split}-*.parquet"))
    if not paths:
        raise FileNotFoundError((domain, split))
    return pq.read_table(paths)


def sample_rows(tables, rng, size):
    rows = []
    for domain in rng.choice(list(WEIGHTS), size, p=list(WEIGHTS.values())):
        table = tables[domain]
        rows.append(table.slice(int(rng.integers(len(table))), 1).to_pylist()[0])
    return rows
