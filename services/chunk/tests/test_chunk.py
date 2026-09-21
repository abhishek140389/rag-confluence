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
