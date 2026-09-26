import json
import os
import subprocess
import sys
import threading

import pytest
from jsonschema import Draft202012Validator, ValidationError

from rag_common import check, contracts_dir, load_jsonl, prune, sweep_tmp, write_atomic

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


def test_write_atomic_writes_bytes_exactly_and_leaves_no_temp_file(tmp_path):
    f = tmp_path / "1.bin"
    payload = bytes(range(256)) * 4  # includes NUL and every byte value, not decodable as utf-8
    write_atomic(f, payload)
    assert f.read_bytes() == payload
    assert [p.name for p in tmp_path.iterdir()] == ["1.bin"]


def test_write_atomic_bytes_round_trip_is_not_corrupted_by_any_encoding_step(tmp_path):
    f = tmp_path / "1.bin"
    payload = b"\xff\xfe\x00\x01binary\x80\x81data"
    write_atomic(f, payload)
    assert f.read_bytes() == payload


RAW_ATTACHMENT = {"schema_version": 1, "id": "att1", "page_id": "1", "title": "notes.pdf",
                   "media_type": "application/pdf", "version": 1, "size": 100,
                   "sha256": "a" * 64}
EXTRACTED_ATTACHMENT = {"schema_version": 1, "id": "att1", "page_id": "1", "title": "notes.pdf",
                         "media_type": "application/pdf", "version": 1, "source_sha256": "a" * 64,
                         "fingerprint": "b" * 64,
                         "sections": [{"heading_path": ["notes.pdf", "Page 1"], "markdown": "x"}]}


def test_raw_attachment_contract_accepts_a_valid_record():
    check(RAW_ATTACHMENT, "raw_attachment.v1")


@pytest.mark.parametrize("bad_id", ["1000002", "att../x", "att"])
def test_raw_attachment_rejects_a_bad_id(bad_id):
    with pytest.raises(ValidationError):
        check({**RAW_ATTACHMENT, "id": bad_id}, "raw_attachment.v1")


def test_raw_attachment_rejects_a_bad_page_id():
    with pytest.raises(ValidationError):
        check({**RAW_ATTACHMENT, "page_id": "abc"}, "raw_attachment.v1")


@pytest.mark.parametrize("bad_media_type", ["image/svg+xml", "application/msword"])
def test_raw_attachment_rejects_unsupported_media_types(bad_media_type):
    with pytest.raises(ValidationError):
        check({**RAW_ATTACHMENT, "media_type": bad_media_type}, "raw_attachment.v1")


def test_raw_attachment_rejects_a_short_sha256():
    with pytest.raises(ValidationError):
        check({**RAW_ATTACHMENT, "sha256": "a" * 63}, "raw_attachment.v1")


def test_raw_attachment_rejects_negative_size():
    with pytest.raises(ValidationError):
        check({**RAW_ATTACHMENT, "size": -1}, "raw_attachment.v1")


def test_raw_attachment_rejects_an_extra_property():
    with pytest.raises(ValidationError):
        check({**RAW_ATTACHMENT, "extra": "nope"}, "raw_attachment.v1")


def test_extracted_attachment_accepts_a_valid_record_and_empty_sections():
    check(EXTRACTED_ATTACHMENT, "extracted_attachment.v1")
    check({**EXTRACTED_ATTACHMENT, "sections": []}, "extracted_attachment.v1")


def test_extracted_attachment_rejects_a_section_with_empty_heading_path():
    bad = {**EXTRACTED_ATTACHMENT, "sections": [{"heading_path": [], "markdown": "x"}]}
    with pytest.raises(ValidationError):
        check(bad, "extracted_attachment.v1")


def test_extracted_attachment_rejects_a_section_with_empty_markdown():
    bad = {**EXTRACTED_ATTACHMENT, "sections": [{"heading_path": ["x"], "markdown": ""}]}
    with pytest.raises(ValidationError):
        check(bad, "extracted_attachment.v1")


def test_extracted_attachment_rejects_an_extra_key_inside_a_section():
    bad = {**EXTRACTED_ATTACHMENT, "sections": [{"heading_path": ["x"], "markdown": "x", "extra": 1}]}
    with pytest.raises(ValidationError):
        check(bad, "extracted_attachment.v1")


def test_extracted_attachment_rejects_a_bad_fingerprint():
    with pytest.raises(ValidationError):
        check({**EXTRACTED_ATTACHMENT, "fingerprint": "not-hex"}, "extracted_attachment.v1")


def test_chunk_contract_accepts_an_attachment_shaped_chunk_id():
    check({**CHUNK, "chunk_id": "1000001:att1000002:0:0"}, "chunk.v1")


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


def test_write_atomic_concurrent_writers_never_tear_or_lose_the_temp_file(tmp_path):
    f = tmp_path / "1.json"
    a, b = "A" * 20000, "B" * 20000
    write_atomic(f, a)
    errors, stop = [], threading.Event()

    def writer(val):
        try:
            for _ in range(200):
                write_atomic(f, val)
        except BaseException as e:  # noqa: BLE001 - the test reports any failure, FileNotFoundError included
            errors.append(e)

    def reader():
        while not stop.is_set():
            got = f.read_text()
            if got not in (a, b):
                errors.append(AssertionError("torn read"))
                return

    threads = [threading.Thread(target=writer, args=(v,)) for v in (a, b)]
    r = threading.Thread(target=reader)
    r.start()
    [t.start() for t in threads]
    [t.join() for t in threads]
    stop.set()
    r.join()
    assert not errors
    assert f.read_text() in (a, b)
    assert [p.name for p in tmp_path.iterdir()] == ["1.json"]


def test_write_atomic_temp_name_is_unique_hidden_and_ends_in_tmp(tmp_path, monkeypatch):
    seen = []
    real = os.replace
    monkeypatch.setattr(os, "replace", lambda src, dst: (seen.append(os.path.basename(src)), real(src, dst))[1])
    write_atomic(tmp_path / "1.json", "x")
    write_atomic(tmp_path / "1.json", "y")
    assert len(set(seen)) == 2
    assert all(n.startswith(".1.json.") and n.endswith(".tmp") for n in seen)


def _mode_under_umask(tmp_path, umask):
    """_UMASK is read at import, so a fresh interpreter started under `umask` is the honest test."""
    code = ("import sys; from pathlib import Path; from rag_common import write_atomic; "
            "p = Path(sys.argv[1]) / '1.json'; write_atomic(p, 'x'); print(oct(p.stat().st_mode & 0o777))")
    out = subprocess.run(["sh", "-c", f'umask {umask}; exec "$0" -c "$1" "$2"', sys.executable, code, str(tmp_path)],
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def test_write_atomic_mode_follows_umask_077(tmp_path):
    assert _mode_under_umask(tmp_path, "077") == "0o600"


def test_write_atomic_mode_follows_umask_022(tmp_path):
    assert _mode_under_umask(tmp_path, "022") == "0o644"


def test_sweep_tmp_removes_stray_temp_files_only(tmp_path):
    for n in (".1.json.ab12cd.tmp", "2.json.tmp", "1.json", "keep.txt"):
        (tmp_path / n).write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / ".3.json.zz.tmp").write_text("x")
    assert sweep_tmp(tmp_path) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["1.json", "keep.txt", "sub"]
    assert (tmp_path / "sub" / ".3.json.zz.tmp").exists()  # not recursive: each stage sweeps its own folders
    assert sweep_tmp(tmp_path / "missing") == 0


def test_prune_never_matches_temp_names(tmp_path):
    temps = [".1.json.ab12cd.tmp", ".att1.json.ab12cd.tmp", ".1.jsonl.ab12cd.tmp"]
    for n in temps:
        (tmp_path / n).write_text("x")
    for pattern in ("*.json", "att*.json", "*.jsonl"):
        assert prune(tmp_path, set(), pattern) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(temps)
