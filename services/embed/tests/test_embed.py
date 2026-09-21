import json

import pytest
from jsonschema import ValidationError
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from embed.__main__ import embed_text, run


class Counting(Embeddings):
    """Deterministic fake vectors, and remembers every text it was asked to embed."""

    def __init__(self):
        self.inner = DeterministicFakeEmbedding(size=8)
        self.embedded: list[str] = []

    def embed_documents(self, texts):
        self.embedded += texts
        return self.inner.embed_documents(texts)

    def embed_query(self, text):
        return self.inner.embed_query(text)


def chunk(pid, sec, idx, text, version=1, heading=("T", "A")):
    return {"schema_version": 1, "chunk_id": f"{pid}:{sec}:{idx}", "page_id": pid, "title": "T",
            "space_id": "9", "version": version, "url": f"http://x/{pid}", "heading_path": list(heading),
            "section_idx": sec, "chunk_idx": idx, "text": text}


def write_chunks(data_dir, pid, chunks):
    d = data_dir / "chunks"
    d.mkdir(exist_ok=True)
    (d / f"{pid}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in chunks))


class PgLikeStore(InMemoryVectorStore):
    """pgvector's upsert only rewrites text and vector for an existing id and keeps the old metadata.
    The plain in-memory store replaces everything, which would hide bugs, so mimic pgvector."""

    def add_documents(self, documents, ids=None, **kw):
        old = {i: self.store[i]["metadata"] for i in (ids or []) if i in self.store}
        out = super().add_documents(documents, ids=ids, **kw)
        for i, meta in old.items():
            self.store[i]["metadata"] = meta
        return out


def make_store():
    emb = Counting()
    return emb, PgLikeStore(emb)


def go(data_dir, store, **kw):
    return run(data_dir, store, count_tokens=lambda t: len(t.split()), model_name=kw.pop("model_name", "m1"), **kw)


def stored_ids(store):
    return sorted(store.store)


def test_embeds_every_chunk_by_chunk_id_with_breadcrumb_text_and_metadata(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "hello"), chunk("1", 1, 0, "world", heading=("T", "B"))])
    r = go(tmp_path, store)
    assert stored_ids(store) == ["1:0:0", "1:1:0"]
    assert r.pages_embedded == 1 and r.chunks == 2
    doc = store.get_by_ids(["1:1:0"])[0]
    assert doc.page_content == "T > B\n\nworld" == embed_text(chunk("1", 1, 0, "world", heading=("T", "B")))
    assert doc.metadata["url"] == "http://x/1" and doc.metadata["page_id"] == "1"
    assert doc.metadata["heading_path"] == ["T", "B"] and doc.metadata["version"] == 1


def test_unchanged_pages_are_not_embedded_again(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "hello")])
    go(tmp_path, store)
    before = len(emb.embedded)
    r = go(tmp_path, store)
    assert len(emb.embedded) == before
    assert (r.pages_embedded, r.pages_skipped) == (0, 1)


def test_edited_page_replaces_old_chunks_and_refreshes_metadata(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "old text"), chunk("1", 0, 1, "second")])
    go(tmp_path, store)
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "new text", version=2)])
    go(tmp_path, store)
    assert stored_ids(store) == ["1:0:0"]  # the extra old chunk is gone
    doc = store.get_by_ids(["1:0:0"])[0]
    assert doc.page_content.endswith("new text") and doc.metadata["version"] == 2


def test_metadata_only_change_is_picked_up(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "same text", version=1)])
    go(tmp_path, store)
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "same text", version=2)])
    r = go(tmp_path, store)
    assert r.pages_embedded == 1
    assert store.get_by_ids(["1:0:0"])[0].metadata["version"] == 2


def test_removed_chunk_file_removes_its_vectors_and_keeps_others(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    write_chunks(tmp_path, "2", [chunk("2", 0, 0, "b")])
    go(tmp_path, store)
    (tmp_path / "chunks" / "2.jsonl").unlink()
    r = go(tmp_path, store)
    assert stored_ids(store) == ["1:0:0"] and r.pages_deleted == 1


def test_changing_the_model_reembeds_everything(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "hello")])
    go(tmp_path, store, model_name="m1")
    before = len(emb.embedded)
    r = go(tmp_path, store, model_name="m2")
    assert len(emb.embedded) == before + 1 and r.pages_embedded == 1
    assert stored_ids(store) == ["1:0:0"]


def test_page_with_no_chunks_clears_old_vectors(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    go(tmp_path, store)
    write_chunks(tmp_path, "1", [])
    go(tmp_path, store)
    assert stored_ids(store) == []


def test_chunks_over_the_token_limit_are_counted_and_still_embedded(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "w " * 20), chunk("1", 0, 1, "short")])
    r = go(tmp_path, store, max_tokens=10)
    assert r.over_limit == 1 and r.max_tokens > 10
    assert stored_ids(store) == ["1:0:0", "1:0:1"]


def crashing(store, when):
    """Make the first add_documents raise. when="before" leaves nothing added, "after" adds then raises."""
    real_add, calls = store.add_documents, {"n": 0}

    def add(docs, ids=None, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            if when == "after":
                real_add(docs, ids=ids, **kw)
            raise RuntimeError("db down")
        return real_add(docs, ids=ids, **kw)

    store.add_documents = add


def test_page_reverted_to_its_old_content_after_a_crash_is_still_restored(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "original")])
    go(tmp_path, store)
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "edited", version=2)])
    crashing(store, "before")
    with pytest.raises(RuntimeError):
        go(tmp_path, store)
    assert stored_ids(store) == []  # old vectors deleted, new never added
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "original")])  # back to what the manifest last saw
    go(tmp_path, store)
    assert stored_ids(store) == ["1:0:0"]  # without the dirty marker this page would be skipped


def test_chunks_added_by_a_crashed_run_do_not_become_orphans(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "one")])
    go(tmp_path, store)
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "one", version=2), chunk("1", 0, 1, "two", version=2),
                                 chunk("1", 0, 2, "three", version=2)])
    crashing(store, "after")  # all three inserted, then the run dies before recording them
    with pytest.raises(RuntimeError):
        go(tmp_path, store)
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "one", version=3)])  # page shrinks again
    go(tmp_path, store)
    assert stored_ids(store) == ["1:0:0"]


def test_invalid_chunk_fails_before_touching_the_store(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [{**chunk("1", 0, 0, "x"), "text": ""}])
    with pytest.raises(ValidationError):
        go(tmp_path, store)
    assert stored_ids(store) == []


def test_chunk_page_id_must_match_filename(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("2", 0, 0, "x")])
    with pytest.raises(ValueError, match="1.jsonl"):
        go(tmp_path, store)
    assert stored_ids(store) == []


def test_leaves_only_final_manifest_file(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "x")])
    go(tmp_path, store)
    assert [p.name for p in (tmp_path / "embed").iterdir()] == ["manifest.json"]


def test_lost_manifest_still_refreshes_metadata_of_vectors_already_in_the_store(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "same text", version=1)])
    go(tmp_path, store)
    (tmp_path / "embed" / "manifest.json").unlink()  # state lost, vectors still in the database
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "same text", version=2)])
    go(tmp_path, store)
    assert store.get_by_ids(["1:0:0"])[0].metadata["version"] == 2
