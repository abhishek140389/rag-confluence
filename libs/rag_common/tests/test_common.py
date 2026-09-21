import json
import os

import pytest
from jsonschema import Draft202012Validator, ValidationError

from rag_common import check, contracts_dir, load_jsonl, prune, write_atomic

RAW = {"schema_version": 1, "id": "1", "title": "T", "space_id": "9", "version": 1,
       "url": "u", "body_storage": "<p>x</p>"}
PARSED = {"schema_version": 1, "id": "1", "title": "T", "space_id": "9", "version": 1, "url": "u",
          "sections": [{"heading_path": ["T"], "markdown": "x"}]}
CHUNK = {"schema_version": 1, "chunk_id": "1:0:0", "page_id": "1", "title": "T", "space_id": "9",
         "version": 1, "url": "u", "heading_path": ["T"], "section_idx": 0, "chunk_idx": 0, "text": "x"}


def test_every_contract_is_a_valid_json_schema():
    files = sorted(contracts_dir().glob("*.schema.json"))
    assert len(files) >= 3
    for f in files:
        Draft202012Validator.check_schema(json.loads(f.read_text()))


def test_check_accepts_good_and_rejects_bad_record():
    check(RAW, "raw_page.v1")
    with pytest.raises(ValidationError):
        check({**RAW, "version": 0}, "raw_page.v1")


@pytest.mark.parametrize("bad_id", ["../evil", "a/b", "1.5", "", "abc"])
def test_page_ids_must_be_numeric_so_they_are_safe_filenames(bad_id):
    with pytest.raises(ValidationError):
        check({**RAW, "id": bad_id}, "raw_page.v1")
    with pytest.raises(ValidationError):
        check({**PARSED, "id": bad_id}, "parsed_page.v1")
    with pytest.raises(ValidationError):
        check({**CHUNK, "page_id": bad_id}, "chunk.v1")


def test_parsed_and_chunk_contracts_agree_on_empty_heading_path():
    bad_section = {"heading_path": [], "markdown": "x"}
    with pytest.raises(ValidationError):
        check({**PARSED, "sections": [bad_section]}, "parsed_page.v1")
    with pytest.raises(ValidationError):
        check({**CHUNK, "heading_path": []}, "chunk.v1")
    check(PARSED, "parsed_page.v1")
    check(CHUNK, "chunk.v1")


def test_contracts_dir_env_override(tmp_path, monkeypatch):
    (tmp_path / "raw_page.v1.schema.json").write_text('{"type": "object", "required": ["only"]}')
    monkeypatch.setenv("RAG_CONTRACTS_DIR", str(tmp_path))
    assert contracts_dir() == tmp_path
    with pytest.raises(ValidationError):
        check(RAW, "raw_page.v1")  # override schema wins over the repo one
    monkeypatch.delenv("RAG_CONTRACTS_DIR")
    check(RAW, "raw_page.v1")  # cache is keyed by directory, so the repo schema is back


def test_prune_removes_only_stale_files_matching_pattern(tmp_path):
    for n in ("1.jsonl", "2.jsonl", "keep.txt"):
        (tmp_path / n).write_text("x")
    assert prune(tmp_path, {"1.jsonl"}, "*.jsonl") == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["1.jsonl", "keep.txt"]


def test_write_atomic_replaces_content_and_leaves_no_temp_file(tmp_path):
    f = tmp_path / "1.json"
    write_atomic(f, "old")
    write_atomic(f, "new")
    assert f.read_text() == "new"
    assert [p.name for p in tmp_path.iterdir()] == ["1.json"]


def test_write_atomic_keeps_old_file_if_the_swap_fails(tmp_path, monkeypatch):
    f = tmp_path / "1.json"
    f.write_text("old")
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError):
        write_atomic(f, "new")
    assert f.read_text() == "old"


def test_write_atomic_creates_missing_folders(tmp_path):
    f = tmp_path / "a" / "b" / "1.json"
    write_atomic(f, "x")
    assert f.read_text() == "x"


GOLDEN = {"id": "q1", "question": "what is the thing here", "expected_page_ids": ["1"]}


def test_load_jsonl_skips_blank_lines_and_names_file_and_line_on_errors(tmp_path):
    f = tmp_path / "golden.jsonl"
    f.write_text("\n" + json.dumps(GOLDEN) + "\n\n{broken\n")
    with pytest.raises(ValueError, match=r"golden\.jsonl line 4"):
        load_jsonl(f, "golden.v1")
    f.write_text(json.dumps({**GOLDEN, "expected_page_ids": ["not-a-number"]}) + "\n")
    with pytest.raises(ValueError, match=r"golden\.jsonl line 1"):
        load_jsonl(f, "golden.v1")
    f.write_text("\n" + json.dumps(GOLDEN) + "\n\n")
    assert len(load_jsonl(f, "golden.v1")) == 1
