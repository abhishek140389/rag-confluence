import json

import pytest
from jsonschema import ValidationError

from rag_chunk.__main__ import run

LONG = " ".join(f"word{i}" for i in range(200))  # ~1.3k chars, splits at size 300


def write_page(data_dir, pid="1", sections=None, version=1):
    parsed = data_dir / "parsed"
    parsed.mkdir(exist_ok=True)
    page = {
        "schema_version": 1, "id": pid, "title": "T", "space_id": "9", "version": version, "url": f"http://x/{pid}",
        "sections": sections if sections is not None else [
            {"heading_path": ["T", "Short"], "markdown": "tiny section"},
            {"heading_path": ["T", "Long"], "markdown": LONG},
        ],
    }
    (parsed / f"{pid}.json").write_text(json.dumps(page))


def read_chunks(data_dir, pid="1"):
    return [json.loads(line) for line in (data_dir / "chunks" / f"{pid}.jsonl").read_text().splitlines()]


def write_attachment(data_dir, att_id="att2", page_id="1", sections=None, source_sha256=None, truncated=False):
    ext = data_dir / "extracted"
    ext.mkdir(exist_ok=True)
    att = {
        "schema_version": 2, "id": att_id, "page_id": page_id, "title": "notes.pdf",
        "media_type": "application/pdf", "version": 1,
        "source_sha256": source_sha256 or "a" * 64, "fingerprint": "b" * 64, "truncated": truncated,
        "sections": sections if sections is not None else [{"heading_path": ["notes.pdf"], "markdown": "attachment text"}],
    }
    (ext / f"{att_id}.json").write_text(json.dumps(att))
    return att


def test_short_section_is_one_chunk_and_long_section_splits(tmp_path):
    write_page(tmp_path)
    run(tmp_path, chunk_size=300, chunk_overlap=50)
    by_sec = {}
    for c in read_chunks(tmp_path):
        by_sec.setdefault(c["section_idx"], []).append(c)
    assert [c["text"] for c in by_sec[0]] == ["tiny section"]
    assert len(by_sec[1]) > 1
    assert [c["chunk_idx"] for c in by_sec[1]] == list(range(len(by_sec[1])))


def test_no_chunk_exceeds_size(tmp_path):
    write_page(tmp_path)
    run(tmp_path, chunk_size=300, chunk_overlap=50)
    assert max(len(c["text"]) for c in read_chunks(tmp_path)) <= 300


def test_neighbouring_chunks_overlap(tmp_path):
    write_page(tmp_path, sections=[{"heading_path": ["T"], "markdown": LONG}])
    run(tmp_path, chunk_size=300, chunk_overlap=100)
    a, b = read_chunks(tmp_path)[:2]
    tail_words = a["text"].split()[-3:]
    assert all(w in b["text"] for w in tail_words)


def test_chunks_keep_page_metadata_and_heading_path(tmp_path):
    write_page(tmp_path)
    run(tmp_path, chunk_size=300, chunk_overlap=50)
    first = read_chunks(tmp_path)[0]
    assert first["page_id"] == "1" and first["url"] == "http://x/1" and first["version"] == 1
    assert first["heading_path"] == ["T", "Short"]
    assert first["chunk_id"] == "1:0:0"


def test_chunk_ids_identical_across_runs_and_unique(tmp_path):
    write_page(tmp_path)
    run(tmp_path, chunk_size=300, chunk_overlap=50)
    first = [c["chunk_id"] for c in read_chunks(tmp_path)]
    run(tmp_path, chunk_size=300, chunk_overlap=50)
    assert [c["chunk_id"] for c in read_chunks(tmp_path)] == first
    assert len(set(first)) == len(first)


def test_deleted_page_chunks_are_removed(tmp_path):
    write_page(tmp_path, "1")
    write_page(tmp_path, "2")
    assert run(tmp_path)[1] == 0
    (tmp_path / "parsed" / "2.json").unlink()
    assert run(tmp_path)[1] == 1
    assert not (tmp_path / "chunks" / "2.jsonl").exists()
    assert (tmp_path / "chunks" / "1.jsonl").exists()


def test_page_with_no_sections_writes_empty_file_without_crashing(tmp_path):
    write_page(tmp_path, sections=[])
    assert run(tmp_path) == (0, 0)
    assert (tmp_path / "chunks" / "1.jsonl").read_text() == ""


def test_marked_chunk_is_dropped_but_its_clean_sibling_from_the_same_page_is_kept(tmp_path):
    write_page(tmp_path, sections=[
        {"heading_path": ["T", "Safe"], "markdown": "safe sibling content"},
        {"heading_path": ["T", "Credentials"],
         "markdown": "Username\n[REDACTED:credential-username]\nPassword [REDACTED:labelled-secret]"},
    ])
    run(tmp_path)
    chunks = read_chunks(tmp_path)
    assert len(chunks) == 1
    assert chunks[0]["text"] == "safe sibling content"
    assert "credential-username" not in json.dumps(chunks)


def test_chunk_ids_are_not_renumbered_after_a_marked_chunk_is_dropped(tmp_path):
    write_page(tmp_path, sections=[
        {"heading_path": ["T", "Safe1"], "markdown": "safe section one"},
        {"heading_path": ["T", "Credentials"],
         "markdown": "Username\n[REDACTED:credential-username]\nPassword [REDACTED:labelled-secret]"},
        {"heading_path": ["T", "Safe2"], "markdown": "safe section two"},
    ])
    run(tmp_path)
    ids = [c["chunk_id"] for c in read_chunks(tmp_path)]
    assert ids == ["1:0:0", "1:2:0"]  # section_idx 1 (the dropped one) leaves a gap


def test_title_level_marker_only_drops_the_chunks_carrying_it_not_the_whole_file(tmp_path):
    write_page(tmp_path, sections=[{"heading_path": ["T"], "markdown": "safe content"}])
    page_file = tmp_path / "parsed" / "1.json"
    page = json.loads(page_file.read_text())
    page_file.write_text(json.dumps({**page, "title": "[REDACTED:title]"}))
    run(tmp_path)
    chunks = read_chunks(tmp_path)
    assert len(chunks) == 0  # every chunk inherits the page title, so every chunk carries the marker
    assert (tmp_path / "chunks" / "1.jsonl").read_text() == ""


def test_marked_attachment_chunk_is_dropped_but_the_pages_own_chunks_and_other_attachments_survive(tmp_path):
    write_page(tmp_path, sections=[{"heading_path": ["T"], "markdown": "safe page text"}])
    write_attachment(tmp_path, "att2", sections=[{"heading_path": ["notes.pdf"], "markdown": "safe attachment"}])
    write_attachment(tmp_path, "att3", sections=[{"heading_path": ["secrets.pdf"],
                                                  "markdown": "[REDACTED:labelled-secret]"}])
    run(tmp_path)
    chunks = read_chunks(tmp_path)
    ids = [c["chunk_id"] for c in chunks]
    assert "1:0:0" in ids and any(i.startswith("1:att2:") for i in ids)
    assert not any(i.startswith("1:att3:") for i in ids)
    assert "safe page text" in json.dumps(chunks) and "safe attachment" in json.dumps(chunks)
    assert "labelled-secret" not in json.dumps(chunks)


def test_edited_page_replaces_old_chunks(tmp_path):
    write_page(tmp_path, sections=[{"heading_path": ["T"], "markdown": LONG}], version=1)
    run(tmp_path, chunk_size=300, chunk_overlap=50)
    write_page(tmp_path, sections=[{"heading_path": ["T"], "markdown": "now short"}], version=2)
    run(tmp_path, chunk_size=300, chunk_overlap=50)
    got = read_chunks(tmp_path)
    assert [(c["text"], c["version"]) for c in got] == [("now short", 2)]


def test_path_traversal_id_is_rejected_and_nothing_is_written_outside_chunks(tmp_path):
    write_page(tmp_path, "1")
    page = json.loads((tmp_path / "parsed" / "1.json").read_text())
    (tmp_path / "parsed" / "1.json").write_text(json.dumps({**page, "id": "../evil"}))
    with pytest.raises(ValidationError):
        run(tmp_path)
    assert not (tmp_path / "evil.jsonl").exists()
    assert list((tmp_path / "chunks").iterdir()) == []


def test_id_that_disagrees_with_filename_raises_instead_of_leaving_stale_chunks(tmp_path):
    write_page(tmp_path, "5")
    page = json.loads((tmp_path / "parsed" / "5.json").read_text())
    (tmp_path / "parsed" / "5.json").write_text(json.dumps({**page, "id": "7"}))
    with pytest.raises(ValueError, match="5.json"):
        run(tmp_path)


def test_empty_heading_path_fails_at_the_input_contract_before_any_chunking(tmp_path):
    write_page(tmp_path, sections=[{"heading_path": [], "markdown": "x"}])
    with pytest.raises(ValidationError):
        run(tmp_path)


def test_run_leaves_only_final_files(tmp_path):
    write_page(tmp_path)
    run(tmp_path)
    assert [p.name for p in (tmp_path / "chunks").iterdir()] == ["1.jsonl"]


def test_no_extracted_folder_is_identical_to_no_attachments(tmp_path):
    write_page(tmp_path)
    run(tmp_path, chunk_size=300, chunk_overlap=50)
    before = (tmp_path / "chunks" / "1.jsonl").read_text()
    (tmp_path / "extracted").mkdir()  # empty folder, no attachment files: also identical
    run(tmp_path, chunk_size=300, chunk_overlap=50)
    assert (tmp_path / "chunks" / "1.jsonl").read_text() == before


def test_page_with_attachments_gets_page_chunks_then_attachment_chunks(tmp_path):
    write_page(tmp_path, sections=[{"heading_path": ["T", "Short"], "markdown": "tiny section"}])
    write_attachment(tmp_path, "att2", "1")
    write_attachment(tmp_path, "att10", "1", sections=[{"heading_path": ["notes2.pdf"], "markdown": "more text"}])
    run(tmp_path, chunk_size=300, chunk_overlap=50)
    chunks = read_chunks(tmp_path)
    ids = [c["chunk_id"] for c in chunks]
    assert ids == ["1:0:0", "1:att2:0:0", "1:att10:0:0"]  # page first, then numeric attachment order
    att2 = chunks[1]
    assert att2["heading_path"] == ["T", "notes.pdf"]
    assert att2["page_id"] == "1" and att2["title"] == "T" and att2["url"] == "http://x/1"


def test_attachment_chunk_uses_parent_title_and_url_not_its_own_filename(tmp_path):
    write_page(tmp_path)
    write_attachment(tmp_path, "att2", "1")
    run(tmp_path)
    att_chunk = [c for c in read_chunks(tmp_path) if c["chunk_id"].startswith("1:att2:")][0]
    assert att_chunk["title"] == "T"  # parent page title, not "notes.pdf"
    assert att_chunk["url"] == "http://x/1"


def test_orphan_attachment_is_skipped_and_counted(tmp_path, caplog):
    write_page(tmp_path, "1")
    write_attachment(tmp_path, "att5", "999")  # no parsed page 999
    with caplog.at_level("INFO"):
        run(tmp_path)
    assert not (tmp_path / "chunks" / "999.jsonl").exists()
    assert all("att5" not in c["chunk_id"] for c in read_chunks(tmp_path, "1"))
    assert "orphan_attachments=1" in caplog.text


def test_multiple_attachments_merge_into_one_output_file(tmp_path):
    write_page(tmp_path)
    write_attachment(tmp_path, "att2", "1")
    write_attachment(tmp_path, "att3", "1")
    run(tmp_path)
    ids = [c["chunk_id"] for c in read_chunks(tmp_path)]
    assert any(i.startswith("1:att2:") for i in ids)
    assert any(i.startswith("1:att3:") for i in ids)


def test_deleting_page_removes_its_attachment_chunks_too(tmp_path):
    write_page(tmp_path, "1")
    write_page(tmp_path, "2")
    write_attachment(tmp_path, "att2", "1")
    run(tmp_path)
    assert (tmp_path / "chunks" / "1.jsonl").exists()
    (tmp_path / "parsed" / "1.json").unlink()
    run(tmp_path)
    assert not (tmp_path / "chunks" / "1.jsonl").exists()


def test_attachment_with_empty_sections_produces_no_chunks(tmp_path):
    write_page(tmp_path)
    write_attachment(tmp_path, "att2", "1", sections=[])
    run(tmp_path)
    ids = [c["chunk_id"] for c in read_chunks(tmp_path)]
    assert all(":att2:" not in i for i in ids)


def test_invalid_extracted_attachment_raises(tmp_path):
    write_page(tmp_path)
    ext = tmp_path / "extracted"
    ext.mkdir()
    (ext / "att2.json").write_text(json.dumps({"schema_version": 1, "id": "att2"}))  # missing required fields
    with pytest.raises(ValidationError):
        run(tmp_path)


def test_v1_shaped_attachment_missing_truncated_is_rejected(tmp_path):
    """Proves the v1->v2 bump is enforced, not cosmetic: a record with every v1 field but no
    `truncated` (i.e. still literally v1-shaped) fails validation against extracted_attachment.v2."""
    write_page(tmp_path)
    ext = tmp_path / "extracted"
    ext.mkdir()
    v1_shaped = {
        "schema_version": 1, "id": "att2", "page_id": "1", "title": "notes.pdf",
        "media_type": "application/pdf", "version": 1,
        "source_sha256": "a" * 64, "fingerprint": "b" * 64,
        "sections": [{"heading_path": ["notes.pdf"], "markdown": "attachment text"}],
    }
    (ext / "att2.json").write_text(json.dumps(v1_shaped))
    with pytest.raises(ValidationError):
        run(tmp_path)


def test_url_credentials_only_section_is_kept_with_its_marker_but_a_labelled_secret_section_is_dropped(tmp_path, caplog):
    write_page(tmp_path, sections=[
        {"heading_path": ["T", "Clone"], "markdown": "git clone https://[REDACTED:url-credentials]@git.example.invalid/repo"},
        {"heading_path": ["T", "Creds"], "markdown": "Password [REDACTED:labelled-secret]"},
        {"heading_path": ["T", "Mixed"],
         "markdown": "https://[REDACTED:url-credentials]@h.example.invalid and Password [REDACTED:labelled-secret]"},
    ])
    with caplog.at_level("INFO"):
        run(tmp_path)
    chunks = read_chunks(tmp_path)
    assert [c["chunk_id"] for c in chunks] == ["1:0:0"]
    assert "[REDACTED:url-credentials]" in chunks[0]["text"]
    assert "redacted_chunks_dropped=2" in caplog.text
