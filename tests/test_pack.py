import io
import json
import subprocess

import numpy as np
import pytest
from transformers import AutoTokenizer

from src.collator import Collator
from src.window import chunks, pattern, project
from scripts.upload import transfer


def test_byte_and_span():
    tok = AutoTokenizer.from_pretrained("data_raw/tok")
    text = "𠮷がＡ！" + "これは長い本文です。\n"*1400
    row = dict(doc_id="a", book_id="a", source="wiki", text=text, draft=text,
               mapping=list(range(len(text)+1)), errors=[[0, 1, "isolated:other", "吉"]])
    audit = io.StringIO()
    parts = list(chunks(row, tok, pattern("𠮷"), audit))
    assert len(parts) > 1
    assert all(0 < len(p["input_ids"]) <= 2048 and p["input_ids"] == p["ocr_draft_ids"] for p in parts)
    assert parts[0]["real_error_spans"] == [[0, 4]]
    assert set(range(5)) <= set(parts[0]["confusable_token_indices"])
    assert json.loads(audit.getvalue().splitlines()[0]) == ["a", ["𠮷"]]
    assert project([(0, 3), (3, 4)], 2, 3) == (0, 1)


def test_absorbing():
    c = Collator()
    row = dict(input_ids=[90000]*100, real_error_spans=[[4, 10]], confusable_token_indices=[])
    assert list(c.sample(row, "ocr")) == list(range(4, 10))
    assert 0 < len(c.sample(row, "partial")) < 6
    assert 5 <= len(c.sample(row, "wide")) <= 60
    out = c([row, dict(row, input_ids=[99], real_error_spans=[])])
    assert out["labels"][1, 0] == 99 and np.all(out["labels"][1, 1:] == -100)
    assert out["input_ids"].dtype == np.int32


def test_rclone_local(tmp_path):
    root = tmp_path/"dist"
    pack = root/"dllm_finetune_pack"
    pack.mkdir(parents=True)
    for path in [root/"qa_report.json", root/"mask_samples.txt", pack/"manifest.json"]:
        path.write_text("data")
    dest = tmp_path/"copy"
    transfer(root, str(dest))
    assert (dest/"manifest.json").read_text() == "data"
    (dest/"extra").touch()
    with pytest.raises(subprocess.CalledProcessError):
        transfer(root, str(dest))
