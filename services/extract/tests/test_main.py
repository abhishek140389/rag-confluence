import hashlib
import json
from pathlib import Path

import pytest
from extract.__main__ import extract_one, run, strip_control_chars, truncate_sections
from rag_common.redact import patterns_fingerprint


def _raw_attachment(id_="att1", media_type="text/plain", title="notes.txt", size=5) -> dict:
    return {
        "schema_version": 1,
        "id": id_,
        "page_id": "123",
        "title": title,
        "media_type": media_type,
        "version": 1,
        "size": size,
        "sha256": hashlib.sha256(id_.encode()).hexdigest(),
    }


def _write_raw(data_dir: Path, raw: dict, data: bytes) -> None:
    d = data_dir / "raw" / "attachments"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{raw['id']}.json").write_text(json.dumps(raw))
    (d / f"{raw['id']}.bin").write_bytes(data)


# --- control-character stripping ------------------------------------------

def test_strip_control_chars_removes_nul_and_others():
    dirty = "hello\x00world\x01\x1f\x7f end\ttab\nline"
    clean = strip_control_chars(dirty)
    assert "\x00" not in clean
    assert "\x01" not in clean
    assert "\x1f" not in clean
    assert "\x7f" not in clean
    assert "\t" in clean and "\n" in clean  # legitimate whitespace kept
    assert clean == "helloworld end\ttab\nline"


# --- truncation cap ----------------------------------------------------------

def test_truncate_sections_under_cap_untouched():
    sections = [{"heading_path": ["f"], "markdown": "short"}]
    out, truncated = truncate_sections(sections, max_chars=1000)
    assert out == sections
    assert truncated is False


def test_truncate_sections_over_cap_truncates_and_flags():
    long_text = "x" * 100
    sections = [{"heading_path": ["f"], "markdown": long_text}, {"heading_path": ["f", "p2"], "markdown": "more text"}]
    out, truncated = truncate_sections(sections, max_chars=60)
    assert truncated is True
    total = sum(len(s["markdown"]) for s in out)
    assert total == 60
    assert out[0]["markdown"] == "x" * 60


# --- media-type routing ---------------------------------------------------

def test_routing_allowlisted_type_dispatches_correctly():
    raw = _raw_attachment(media_type="text/plain")
    record, truncated = extract_one(raw, b"hello world")
    assert record["sections"][0]["markdown"] == "hello world"
    assert truncated is False
    assert record["schema_version"] == 2
    assert record["truncated"] is False


def test_extract_one_over_cap_sets_truncated_field():
    from extract.__main__ import MAX_CHARS

    raw = _raw_attachment(media_type="text/plain")
    record, truncated = extract_one(raw, ("x" * (MAX_CHARS + 1)).encode())
    assert truncated is True
    assert record["truncated"] is True
    assert record["schema_version"] == 2


def test_routing_rejects_disallowed_media_type_defensively():
    raw = _raw_attachment(media_type="application/zip")  # not in the allow-list
    with pytest.raises(ValueError, match="unsupported media_type"):
        extract_one(raw, b"whatever")


# --- redaction integration (full write path, not just redact() itself) ----

def test_extract_one_redacts_secret_in_written_output():
    secret_text = "aws key AKIAABCDEFGHIJKLMNOP end"
    raw = _raw_attachment(media_type="text/plain")
    record, _ = extract_one(raw, secret_text.encode())
    assert "AKIAABCDEFGHIJKLMNOP" not in record["sections"][0]["markdown"]
    assert "[REDACTED:aws-access-key]" in record["sections"][0]["markdown"]


# --- run(): incremental skip-cache, failures, prune, summary ---------------

def test_run_extracts_and_writes_contract_conformant_output(tmp_path):
    raw = _raw_attachment()
    _write_raw(tmp_path, raw, b"hello world")
    r = run(tmp_path)
    assert r.extracted == 1
    out = json.loads((tmp_path / "extracted" / "att1.json").read_text())
    assert out["sections"][0]["markdown"] == "hello world"
    assert out["fingerprint"] == patterns_fingerprint()


def test_run_skips_unchanged_attachment_on_second_run(tmp_path, monkeypatch):
    raw = _raw_attachment()
    _write_raw(tmp_path, raw, b"hello world")

    calls = []
    import extract.__main__ as main_mod
    real_extract_one = main_mod.extract_one

    def counting_extract_one(raw, data):
        calls.append(1)
        return real_extract_one(raw, data)

    monkeypatch.setattr(main_mod, "extract_one", counting_extract_one)

    r1 = run(tmp_path)
    assert r1.extracted == 1
    assert len(calls) == 1

    r2 = run(tmp_path)
    assert r2.cached == 1
    assert r2.extracted == 0
    assert len(calls) == 1  # extract_one was not called again


def test_run_cache_hit_rewrites_page_id_without_reextracting(tmp_path, monkeypatch):
    raw = _raw_attachment()
    _write_raw(tmp_path, raw, b"hello world")

    calls = []
    import extract.__main__ as main_mod
    real_extract_one = main_mod.extract_one

    def counting_extract_one(raw, data):
        calls.append(1)
        return real_extract_one(raw, data)

    monkeypatch.setattr(main_mod, "extract_one", counting_extract_one)
    run(tmp_path)
    assert len(calls) == 1

    moved_raw = _raw_attachment(id_="att1")  # same id -> same output path, same sha256
    moved_raw["page_id"] = "999"  # moved to a different (possibly restricted) page
    _write_raw(tmp_path, moved_raw, b"hello world")

    r2 = run(tmp_path)
    assert r2.cached == 1
    assert len(calls) == 1  # extract_one was not called again

    out = json.loads((tmp_path / "extracted" / "att1.json").read_text())
    assert out["page_id"] == "999"


def test_run_cache_hit_rewrites_title_redacted_without_reextracting(tmp_path, monkeypatch):
    raw = _raw_attachment(title="old-name.txt")
    _write_raw(tmp_path, raw, b"hello world")

    calls = []
    import extract.__main__ as main_mod
    real_extract_one = main_mod.extract_one

    def counting_extract_one(raw, data):
        calls.append(1)
        return real_extract_one(raw, data)

    monkeypatch.setattr(main_mod, "extract_one", counting_extract_one)
    run(tmp_path)
    assert len(calls) == 1

    secret_title = "aws key AKIAABCDEFGHIJKLMNOP.txt"
    renamed_raw = _raw_attachment(id_="att1", title=secret_title)
    _write_raw(tmp_path, renamed_raw, b"hello world")

    r2 = run(tmp_path)
    assert r2.cached == 1
    assert len(calls) == 1  # extract_one was not called again

    out = json.loads((tmp_path / "extracted" / "att1.json").read_text())
    assert "AKIAABCDEFGHIJKLMNOP" not in out["title"]
    assert "[REDACTED:aws-access-key]" in out["title"]


def test_run_reextracts_when_patterns_fingerprint_changes(tmp_path, monkeypatch):
    raw = _raw_attachment()
    _write_raw(tmp_path, raw, b"hello world")

    calls = []
    import extract.__main__ as main_mod
    real_extract_one = main_mod.extract_one

    def counting_extract_one(raw, data):
        calls.append(1)
        return real_extract_one(raw, data)

    monkeypatch.setattr(main_mod, "extract_one", counting_extract_one)
    run(tmp_path)
    assert len(calls) == 1

    monkeypatch.setattr(main_mod, "patterns_fingerprint", lambda: "deadbeef" * 8)
    r2 = run(tmp_path)
    assert r2.extracted == 1
    assert r2.cached == 0
    assert len(calls) == 2  # fingerprint change forced a re-extract


def test_run_failure_is_not_cached_and_retried(tmp_path, monkeypatch):
    raw = _raw_attachment(media_type="text/plain")
    _write_raw(tmp_path, raw, b"data")

    import extract.__main__ as main_mod
    calls = {"n": 0}

    def flaky_extract_one(raw, data):
        calls["n"] += 1
        raise RuntimeError("boom")

    monkeypatch.setattr(main_mod, "extract_one", flaky_extract_one)
    r1 = run(tmp_path)
    assert r1.failed == 1
    failed = (tmp_path / "extracted" / "_failed.jsonl").read_text().strip().splitlines()
    assert len(failed) == 1
    assert json.loads(failed[0])["id"] == "att1"

    r2 = run(tmp_path)
    assert r2.failed == 1
    assert calls["n"] == 2  # retried, not permanently skipped


def test_run_sweeps_stray_tmp_files_at_start(tmp_path):
    raw = _raw_attachment()
    _write_raw(tmp_path, raw, b"hello world")
    out_dir = tmp_path / "extracted"
    out_dir.mkdir(parents=True, exist_ok=True)
    stray = out_dir / "leftover.tmp"
    stray.write_text("crash-leftover")

    run(tmp_path)

    assert not stray.exists()


def test_run_prunes_output_when_raw_removed(tmp_path):
    raw = _raw_attachment()
    _write_raw(tmp_path, raw, b"hello world")
    run(tmp_path)
    assert (tmp_path / "extracted" / "att1.json").exists()

    for f in (tmp_path / "raw" / "attachments").glob("att1.*"):
        f.unlink()
    run(tmp_path)
    assert not (tmp_path / "extracted" / "att1.json").exists()


def test_run_failed_reextraction_does_not_leave_stale_output_on_disk(tmp_path, monkeypatch):
    """Reproduces the reviewer's finding: a fingerprint-driven re-extraction that then fails must
    not leave the OLD output on disk, since prune() treats anything still in `live` as current. If
    live.add() ran but was never discarded on failure, this stale marker text would survive."""
    raw = _raw_attachment()
    _write_raw(tmp_path, raw, b"hello world")
    run(tmp_path)
    out_path = tmp_path / "extracted" / "att1.json"
    marker = "STALE-V1-MARKER-fakefake"
    stale = json.loads(out_path.read_text())
    stale["sections"][0]["markdown"] = marker
    out_path.write_text(json.dumps(stale))

    import extract.__main__ as main_mod

    def always_fail(raw, data):
        raise RuntimeError("simulated re-extraction failure")

    # Force a cache miss (as a pattern change would) and force the retry to fail.
    monkeypatch.setattr(main_mod, "patterns_fingerprint", lambda: "deadbeef" * 8)
    monkeypatch.setattr(main_mod, "extract_one", always_fail)
    r = run(tmp_path)

    assert r.failed == 1
    assert not out_path.exists()  # pruned, not left with the stale marker
    failed = json.loads((tmp_path / "extracted" / "_failed.jsonl").read_text().strip())
    assert failed["reason"] == "RuntimeError"  # exception type only, never str(e)


def test_extract_one_strips_control_chars_before_redaction_so_split_secret_is_caught():
    """Reproduces the reviewer's finding: a secret split by an embedded NUL byte (a known
    PDF-extraction artifact) must not survive as two separately-unredacted fragments that get
    rejoined by control-char stripping AFTER redaction ran."""
    raw = _raw_attachment(media_type="text/plain")
    split_secret = ("ghp_" + "A" * 15 + "\x00" + "B" * 20).encode()
    record, _ = extract_one(raw, split_secret)
    markdown = record["sections"][0]["markdown"]
    assert "A" * 15 + "B" * 20 not in markdown  # reassembled secret never appears unredacted
    assert "[REDACTED:github-token]" in markdown


def test_extract_one_redacts_title_field():
    """decision 20: the filename must be redacted into `title`, matching heading_path[0]."""
    secret_filename = "https://u:ab12cd34ef56gh78ij90@h.com.txt"
    raw = _raw_attachment(media_type="text/plain", title=secret_filename)
    record, _ = extract_one(raw, b"hello world")
    assert "ab12cd34ef56gh78ij90" not in record["title"]
    assert record["title"] == record["sections"][0]["heading_path"][0]


def test_run_failure_record_has_no_raw_exception_message_or_raw_title(tmp_path, monkeypatch):
    """decision 14: failure records store only the exception type name, never str(e) (which can
    embed document text), and the redacted title, not the raw filename."""
    secret_filename = "https://u:ab12cd34ef56gh78ij90@h.com.txt"
    raw = _raw_attachment(media_type="text/plain", title=secret_filename)
    _write_raw(tmp_path, raw, b"data")

    import extract.__main__ as main_mod

    def flaky(raw, data):
        raise RuntimeError(f"boom while processing {secret_filename}")

    monkeypatch.setattr(main_mod, "extract_one", flaky)
    run(tmp_path)
    failed = json.loads((tmp_path / "extracted" / "_failed.jsonl").read_text().strip())
    assert failed["reason"] == "RuntimeError"
    assert "ab12cd34ef56gh78ij90" not in failed["title"]
    assert "ab12cd34ef56gh78ij90" not in failed["reason"]


def test_run_corrupt_cache_file_is_reextracted_not_uncaught(tmp_path):
    """LOW finding: a corrupt cache file (invalid JSON) must fall through to re-extraction, not
    raise json.JSONDecodeError uncaught."""
    raw = _raw_attachment()
    _write_raw(tmp_path, raw, b"hello world")
    out_dir = tmp_path / "extracted"
    out_dir.mkdir(parents=True)
    (out_dir / "att1.json").write_text("{not valid json")
    r = run(tmp_path)
    assert r.extracted == 1
    assert json.loads((out_dir / "att1.json").read_text())["sections"][0]["markdown"] == "hello world"


def test_extract_one_title_strips_control_chars_before_redaction_so_split_secret_is_caught():
    """Second review LOW A: `title` must go through strip-then-redact like heading_path[0], not
    redact-then-implicit-strip. A NUL-split AWS key in the raw title must not survive rejoined."""
    raw_title = "AKIA\x00ABCDEFGHIJKLMNOP.txt"
    raw = _raw_attachment(media_type="text/plain", title=raw_title)
    record, _ = extract_one(raw, b"hello world")
    assert "AKIAABCDEFGHIJKLMNOP" not in record["title"]
    assert "[REDACTED:aws-access-key]" in record["title"]


def test_run_failure_record_title_strips_control_chars_before_redaction(tmp_path, monkeypatch):
    """Second review LOW A, failure-record path: same NUL-split secret in a raw title that fails
    extraction must still be redacted in _failed.jsonl's title field."""
    raw_title = "AKIA\x00ABCDEFGHIJKLMNOP.txt"
    raw = _raw_attachment(media_type="text/plain", title=raw_title)
    _write_raw(tmp_path, raw, b"data")

    import extract.__main__ as main_mod

    def flaky(raw, data):
        raise RuntimeError("boom")

    monkeypatch.setattr(main_mod, "extract_one", flaky)
    run(tmp_path)
    failed = json.loads((tmp_path / "extracted" / "_failed.jsonl").read_text().strip())
    assert "AKIAABCDEFGHIJKLMNOP" not in failed["title"]
    assert "[REDACTED:aws-access-key]" in failed["title"]


def test_run_cache_file_with_invalid_utf8_is_reextracted_not_uncaught(tmp_path):
    """Second review LOW B: an existing output file with invalid UTF-8 bytes raises
    UnicodeDecodeError from read_text(), not json.JSONDecodeError; must be treated as a cache miss."""
    raw = _raw_attachment()
    _write_raw(tmp_path, raw, b"hello world")
    out_dir = tmp_path / "extracted"
    out_dir.mkdir(parents=True)
    (out_dir / "att1.json").write_bytes(b"\xff\xfe not valid utf-8")
    r = run(tmp_path)
    assert r.extracted == 1
    assert json.loads((out_dir / "att1.json").read_text())["sections"][0]["markdown"] == "hello world"


def test_run_cache_file_with_non_dict_json_is_reextracted_not_uncaught(tmp_path):
    """Second review LOW B: valid JSON that is not an object (e.g. a bare list) makes
    existing["schema_version"] raise TypeError, not JSONDecodeError; must be treated as a cache
    miss rather than crashing the run."""
    raw = _raw_attachment()
    _write_raw(tmp_path, raw, b"hello world")
    out_dir = tmp_path / "extracted"
    out_dir.mkdir(parents=True)
    (out_dir / "att1.json").write_text("[]")
    r = run(tmp_path)
    assert r.extracted == 1
    assert json.loads((out_dir / "att1.json").read_text())["sections"][0]["markdown"] == "hello world"


def test_load_manifest_non_dict_json_returns_empty_dict(tmp_path):
    """Second review LOW B: a corrupt (non-dict) manifest file must not raise AttributeError when
    later accessed with .get(...); _load_manifest should return {} instead."""
    from extract.__main__ import _load_manifest

    manifest_path = tmp_path / "_manifest.json"
    manifest_path.write_text('"just a string"')
    result = _load_manifest(manifest_path)
    assert result == {}
    result.get("att1")  # must not raise


def test_run_cache_hit_unchanged_page_id_and_title_does_not_rewrite_file(tmp_path):
    """LOW finding: a cache hit where neither page_id nor title changed must skip the rewrite
    entirely, not touch the file on disk."""
    raw = _raw_attachment()
    _write_raw(tmp_path, raw, b"hello world")
    run(tmp_path)
    out_path = tmp_path / "extracted" / "att1.json"
    mtime_before = out_path.stat().st_mtime_ns

    _write_raw(tmp_path, raw, b"hello world")  # identical raw record, still a cache hit
    r2 = run(tmp_path)

    assert r2.cached == 1
    assert out_path.stat().st_mtime_ns == mtime_before


def test_run_cache_hit_rewrite_to_invalid_title_falls_through_to_reextraction(tmp_path):
    """Reproduces the reviewer's finding: a cache-hit rewrite whose new title strips to empty
    (e.g. control-characters-only) must never be written as-is, since extracted_attachment.v2
    requires a non-empty title. The rewrite must be validated before write_atomic, and on failure
    fall through to a full extract_one re-extraction, which fails the same way and is handled by
    the existing per-file failure path (not a crash, not an invalid record left on disk)."""
    raw = _raw_attachment(title="notes.txt")
    _write_raw(tmp_path, raw, b"hello world")
    run(tmp_path)

    renamed_raw = _raw_attachment(id_="att1", title="\x01")  # strips to "" via strip_control_chars
    _write_raw(tmp_path, renamed_raw, b"hello world")

    r2 = run(tmp_path)

    out_path = tmp_path / "extracted" / "att1.json"
    assert r2.cached == 0
    assert r2.failed == 1
    assert not out_path.exists()  # invalid record never left as the final on-disk state
    failed = json.loads((tmp_path / "extracted" / "_failed.jsonl").read_text().strip())
    assert failed["id"] == "att1"


def test_run_missing_bin_is_skipped_not_fatal(tmp_path):
    raw = _raw_attachment()
    d = tmp_path / "raw" / "attachments"
    d.mkdir(parents=True)
    (d / "att1.json").write_text(json.dumps(raw))  # no att1.bin
    r = run(tmp_path)
    assert r.skipped == 1
    assert r.extracted == 0
