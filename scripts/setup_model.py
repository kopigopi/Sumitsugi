import json
import subprocess
from pathlib import Path

from transformers import AutoTokenizer

model = json.loads(Path("configs/model.json").read_text())
root = Path("data_raw/tok")
root.mkdir(parents=True, exist_ok=True)
for file in ("config.json", "special_tokens_map.json", "tokenizer_config.json", "tokenizer.json"):
    url = f"https://huggingface.co/{model['id']}/resolve/{model['revision']}/{file}"
    subprocess.run(["curl", "-4fsSL", "--retry", "4", url, "-o", root/file], check=True)
tok = AutoTokenizer.from_pretrained(root)
assert tok.vocab_size == model["vocab_size"]
for key, value in model["special_ids"].items():
    assert getattr(tok, key + "_token_id") == value
assert tok.backend_tokenizer.normalizer is None
assert tok("ＡA", return_offsets_mapping=True)["offset_mapping"][1:3] == [(0, 1), (1, 2)]
