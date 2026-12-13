import sqlite3
import zipfile
import pytest

from src.align import align, profile, category
from scripts.mineru import extract_pages, rejection, reserve, restore_archive, select, set_state


def test_restore_content_list(tmp_path):
    archive = tmp_path/"result.zip"
    with zipfile.ZipFile(archive, "w") as result:
        result.writestr("id_content_list_v2.json", "[[]]")
        result.writestr("id_content_list.json", '[{"page_idx":0}]')
        result.writestr("full.md", "本文")
    restore_archive(tmp_path, archive)
    assert (tmp_path/"content_list.json").read_text() == '[{"page_idx":0}]'
    assert (tmp_path/"full.md").read_text() == "本文"


def test_rejected_submission_can_resume_once():
    auth = 'Error: HTTP 401: {"msgCode":"A0202","msg":"user authenticate failed"}'
    start = "Thinking... batch.pdf\n"
    assert rejection(start + auth, "batch.pdf") == "auth_rejected"
    assert rejection(start + "Error: HTTP 429: busy", "batch.pdf") == "rate_rejected"
    assert rejection(start + "task_id=429\n" + auth, "batch.pdf") is None
    assert rejection(start + "Error: timeout 429", "batch.pdf") is None
    upload = 'Error: upload data_work/mineru/batch.pdf: Put "https://example.org/file": '
    timeout = "net/http: TLS handshake timeout"
    request = 'Error: Post "https://mineru.net/api/v4/file-urls/batch": '
    assert rejection(start + request + timeout, "batch.pdf") == "upload_not_started"
    assert rejection(start + upload + timeout, "batch.pdf") == "upload_not_started"
    assert rejection(start + upload + "EOF", "batch.pdf") is None
    assert rejection(start + "Parsing 1/2 pages\n" + upload + timeout, "batch.pdf") is None
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE jobs(id TEXT PRIMARY KEY, state TEXT)")
    for state in ("auth_rejected", "rate_rejected", "upload_not_started"):
        assert reserve(db, "one")
        set_state(db, "one", state)
    assert reserve(db, "one")
    assert not reserve(db, "one")
    set_state(db, "one", "done")
    assert not reserve(db, "one")


def test_retry_and_page_map():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE jobs(id TEXT PRIMARY KEY, state TEXT)")
    assert reserve(db, "one")
    assert not reserve(db, "one")
    assert extract_pages([dict(page_idx=1, text="あ")], 2) == ["", "あ"]
    with pytest.raises(ValueError):
        extract_pages([dict(page_idx=2, text="あ")], 2)


def test_selection():
    rows = [dict(book_id=str(i), doc_id=str(i), source="ndl_p1",
                 split=["dev", "test", "train"][i%3]) for i in range(5010)]
    selected = select(rows)
    assert len(selected) == 5000
    assert len({r["split"] for r in selected}) == 3


def test_alignment():
    assert align("あ"*100, "あ"*84) is None
    assert align("あ"*100, "い"*26+"あ"*74) is None
    result = align("が口日本語の文章です", "かロ日本語の文章です")
    assert result["errors"] == [[0, 2, "adjacent:voicing", "かロ"]]
    assert align("0123456789", "012X3456789")["mapping"][4] == 5
    assert category("口", "ロ") == "similar_glyph"
    assert category("！", "!") == "punct_width"


def test_profile_train_only():
    text = "が口日本語の文章です"
    rows = [dict(text=text, split=split, **align(text, draft)) for split, draft in
            [("train", "か口日本語の文章です"), ("test", "がロ日本語の文章です"),
             ("dev", "が口曰本語の文章です")]]
    assert profile(rows)["confusions"] == {"が→か": 1}
