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


def make_store():
    emb = Counting()
    return emb, InMemoryVectorStore(emb)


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


def test_crash_before_the_add_leaves_the_old_vectors_in_place(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "original")])
    go(tmp_path, store)
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "edited", version=2)])
    crashing(store, "before")
    with pytest.raises(RuntimeError):
        go(tmp_path, store)
    assert store.get_by_ids(["1:0:0"])[0].page_content.endswith("original")  # no window with zero vectors


def test_page_reverted_after_a_crash_that_already_added_new_vectors_is_restored(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "original")])
    go(tmp_path, store)
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "edited", version=2)])
    crashing(store, "after")  # new vectors are in the store, the manifest was not updated
    with pytest.raises(RuntimeError):
        go(tmp_path, store)
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "original")])  # back to what the manifest last saw
    go(tmp_path, store)
    doc = store.get_by_ids(["1:0:0"])[0]  # without the dirty marker the hash matches and the page is skipped
    assert doc.page_content.endswith("original") and doc.metadata["version"] == 1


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


def test_invalid_chunk_is_isolated_not_raised(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [{**chunk("1", 0, 0, "x"), "text": ""}])
    r = go(tmp_path, store)  # does not raise: the bad page is isolated, not fatal to the run
    assert r.pages_failed == 1 and r.pages_embedded == 0
    assert stored_ids(store) == []


def test_chunk_page_id_must_match_filename(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("2", 0, 0, "x")])
    r = go(tmp_path, store)
    assert r.pages_failed == 1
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


def test_missing_chunks_folder_raises_instead_of_emptying_the_store(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    go(tmp_path, store)
    (tmp_path / "chunks" / "1.jsonl").unlink()
    (tmp_path / "chunks").rmdir()
    with pytest.raises(FileNotFoundError):
        go(tmp_path, store)
    assert stored_ids(store) == ["1:0:0"]


def test_refuses_to_delete_every_page_unless_told_to(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    go(tmp_path, store)
    (tmp_path / "chunks" / "1.jsonl").unlink()
    with pytest.raises(RuntimeError, match="allow_empty"):
        go(tmp_path, store)
    assert stored_ids(store) == ["1:0:0"]
    assert go(tmp_path, store, allow_empty=True).pages_deleted == 1
    assert stored_ids(store) == []


@pytest.mark.parametrize("manifest_text", ['{"model": "m1", "pages": {"1": {"hash": "x", "ids":', "[]", '{"model": "m1", "pages": {"1": {"hash": "x"}}}'])
def test_unreadable_or_old_shape_manifest_falls_back_to_a_full_reembed(tmp_path, manifest_text):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    go(tmp_path, store)
    (tmp_path / "embed" / "manifest.json").write_text(manifest_text)
    r = go(tmp_path, store)
    assert (r.pages_embedded, r.pages_skipped) == (1, 0)
    assert stored_ids(store) == ["1:0:0"]
    assert go(tmp_path, store).pages_skipped == 1  # and the rewritten manifest is healthy


def test_blank_lines_in_a_chunk_file_are_skipped(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    f = tmp_path / "chunks" / "1.jsonl"
    f.write_text("\n" + f.read_text() + "\n\n")
    assert go(tmp_path, store).chunks == 1


def test_malformed_chunk_file_is_isolated_and_logs_the_file_and_line(tmp_path, caplog):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    go(tmp_path, store)  # page "1" embedded once, so it has old rows in the store
    f = tmp_path / "chunks" / "1.jsonl"
    f.write_text(f.read_text() + "{not json}\n")
    with caplog.at_level("ERROR"):
        r = go(tmp_path, store)
    assert r.pages_failed == 1
    assert stored_ids(store) == []  # the page's old rows are removed, not left half-updated
    assert "page_id=1" in caplog.text


def test_a_chunk_still_containing_a_secret_is_isolated_before_touching_the_store(tmp_path):
    emb, store = make_store()
    bad = chunk("1", 0, 0, "run: git clone https://user:oxfgu4ask7ahyzlbxfaketoken@git.example.com/r")
    write_chunks(tmp_path, "1", [bad])
    r = go(tmp_path, store)
    assert r.pages_failed == 1
    assert stored_ids(store) == []


def test_a_secret_in_the_heading_path_is_also_refused_not_just_in_the_text(tmp_path):
    emb, store = make_store()
    bad = chunk("1", 0, 0, "ordinary text", heading=("T", "password=realsecret123"))
    write_chunks(tmp_path, "1", [bad])
    r = go(tmp_path, store)
    assert r.pages_failed == 1
    assert stored_ids(store) == []


def test_a_secret_in_the_title_field_is_also_refused_not_just_in_the_text(tmp_path):
    emb, store = make_store()
    bad = {**chunk("1", 0, 0, "ordinary text"), "title": "password=realsecret123"}
    write_chunks(tmp_path, "1", [bad])
    r = go(tmp_path, store)
    assert r.pages_failed == 1
    assert stored_ids(store) == []


# --- U6: poison isolation, --verify reconcile, lazy load -------------------------------------------


def test_a_poison_page_mid_run_still_embeds_other_pages_and_still_runs_deletes(tmp_path):
    """The brief's canonical scenario: page 1 is fine, page 2 already has old rows and is now
    poisoned, page 3 vanished (its file was removed). One run must: embed page 1, remove page 2's
    old rows and mark it failed, still delete page 3's vanished rows, and exit-worthy failure
    (pages_failed > 0) without ever touching page 1 or page 3's outcome."""
    emb, store = make_store()
    write_chunks(tmp_path, "2", [chunk("2", 0, 0, "will be poisoned")])
    write_chunks(tmp_path, "3", [chunk("3", 0, 0, "will vanish")])
    go(tmp_path, store)
    assert stored_ids(store) == ["2:0:0", "3:0:0"]

    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "brand new, healthy")])
    write_chunks(tmp_path, "2", [{**chunk("2", 0, 0, "poisoned"), "text": ""}])  # now fails validation
    (tmp_path / "chunks" / "3.jsonl").unlink()  # page 3 is gone

    r = go(tmp_path, store)

    assert r.pages_failed == 1 and r.pages_embedded == 1 and r.pages_deleted == 1
    assert stored_ids(store) == ["1:0:0"]  # page 1 embedded, page 2's old rows gone, page 3 deleted
    assert json.loads((tmp_path / "embed" / "_failed.jsonl").read_text()) == {"page_id": "2"}


def test_failed_jsonl_is_cleared_once_the_poisoned_page_is_fixed(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [{**chunk("1", 0, 0, "x"), "text": ""}])
    go(tmp_path, store)
    assert (tmp_path / "embed" / "_failed.jsonl").exists()

    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "now valid")])
    r = go(tmp_path, store)

    assert r.pages_failed == 0
    assert not (tmp_path / "embed" / "_failed.jsonl").exists()  # stale entries from the earlier run must not linger


def test_id_listing_that_raises_deletes_nothing(tmp_path):
    """The check itself must run and fail BEFORE anything else, not just "happen to pass" because
    nothing in this run would have deleted anything anyway: page 2 vanishes (would trigger the
    gone-page delete pass) and page 3 changes (would trigger add+stale-delete) in the same run, and
    both must come out untouched."""
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    write_chunks(tmp_path, "2", [chunk("2", 0, 0, "will vanish")])
    write_chunks(tmp_path, "3", [chunk("3", 0, 0, "old", version=1)])
    go(tmp_path, store)
    assert stored_ids(store) == ["1:0:0", "2:0:0", "3:0:0"]

    (tmp_path / "chunks" / "2.jsonl").unlink()
    write_chunks(tmp_path, "3", [chunk("3", 0, 0, "new", version=2)])

    def boom():
        raise RuntimeError("connection refused")

    with pytest.raises(RuntimeError, match="connection refused"):
        go(tmp_path, store, verify=True, list_store_ids=boom)
    # untouched: the check itself failed before the loop (or any delete pass) ever ran
    assert stored_ids(store) == ["1:0:0", "2:0:0", "3:0:0"]
    assert store.get_by_ids(["3:0:0"])[0].page_content.endswith("old")


def test_poison_isolation_clears_the_manifest_entry_even_when_the_file_itself_is_unchanged(tmp_path, monkeypatch):
    """Every other poison test uses a file that is new or just-edited, so its hash always differs
    from the manifest and it would be reprocessed either way, even if `pages.pop(pid, None)` were
    replaced with a no-op. This pins the pop itself: an UNCHANGED file (identical hash) that starts
    failing validation must have its manifest entry removed, not left marked fresh, so a later run
    (once the cause is fixed) re-embeds it instead of skipping it."""
    import embed.__main__ as mod

    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "safe text")])
    go(tmp_path, store)
    assert stored_ids(store) == ["1:0:0"]

    real_redact = mod.redact
    monkeypatch.setattr(mod, "redact", lambda text: (text, ["fake-secret"]))  # now poisoned, file untouched
    r = go(tmp_path, store)
    monkeypatch.setattr(mod, "redact", real_redact)

    assert r.pages_failed == 1
    assert stored_ids(store) == []
    manifest = json.loads((tmp_path / "embed" / "manifest.json").read_text())
    assert "1" not in manifest["pages"]  # not left marked fresh

    r2 = go(tmp_path, store)  # identical file, redact back to normal: must be re-embedded, not skipped
    assert (r2.pages_embedded, r2.pages_skipped) == (1, 0)
    assert stored_ids(store) == ["1:0:0"]


def test_verify_logs_orphans_deleted_including_zero(tmp_path, caplog):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    go(tmp_path, store)
    with caplog.at_level("INFO"):
        go(tmp_path, store, verify=True, list_store_ids=lambda: set(stored_ids(store)))
    assert "embed.verify orphans_deleted=0" in caplog.text


def test_verify_reembeds_a_page_the_manifest_thinks_is_fresh_but_whose_rows_are_missing(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    go(tmp_path, store)
    store.delete(ids=["1:0:0"])  # rows vanish from the store behind the manifest's back
    before = len(emb.embedded)

    r = go(tmp_path, store, verify=True, list_store_ids=lambda: set(stored_ids(store)))

    assert r.pages_embedded == 1 and r.pages_skipped == 0  # not skipped despite the matching hash
    assert len(emb.embedded) > before
    assert stored_ids(store) == ["1:0:0"]


def test_verify_deletes_orphans_left_by_a_lost_manifest_and_a_shrunk_page(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "one"), chunk("1", 0, 1, "two")])
    go(tmp_path, store)
    (tmp_path / "embed" / "manifest.json").unlink()  # manifest lost, vectors still in the store
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "one", version=2)])  # page shrinks to one chunk

    r = go(tmp_path, store, verify=True, list_store_ids=lambda: set(stored_ids(store)))

    assert stored_ids(store) == ["1:0:0"]  # "1:0:1" is an orphan with no live manifest entry
    assert r.orphans_removed == 1


def test_no_change_skips_the_run_before_the_model_would_be_needed(tmp_path):
    """run() itself always has a store; the "never load the model" guarantee lives in main()'s
    has_changes() pre-check, tested directly here: an unchanged corpus reports no work."""
    from embed.__main__ import has_changes

    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    pages = {"1": {"hash": _digest_of(tmp_path / "chunks" / "1.jsonl"), "ids": ["1:0:0"]}}
    assert has_changes(tmp_path / "chunks", pages, verify=False, list_store_ids=None) is False


def test_has_changes_true_when_a_page_is_new_gone_or_verify_disagrees(tmp_path):
    from embed.__main__ import has_changes

    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    assert has_changes(tmp_path / "chunks", {}, verify=False, list_store_ids=None) is True  # new page

    pages = {"1": {"hash": _digest_of(tmp_path / "chunks" / "1.jsonl"), "ids": ["1:0:0"]}, "2": {"hash": "x", "ids": []}}
    assert has_changes(tmp_path / "chunks", pages, verify=False, list_store_ids=None) is True  # page 2 gone

    fresh = {"1": {"hash": _digest_of(tmp_path / "chunks" / "1.jsonl"), "ids": ["1:0:0"]}}
    assert has_changes(tmp_path / "chunks", fresh, verify=True, list_store_ids=lambda: set()) is True  # missing row
    assert has_changes(tmp_path / "chunks", fresh, verify=True, list_store_ids=lambda: {"1:0:0"}) is False
    assert has_changes(tmp_path / "chunks", fresh, verify=True, list_store_ids=lambda: {"1:0:0", "orphan"}) is True


def test_has_changes_true_when_the_table_is_missing_even_with_a_fresh_manifest(tmp_path):
    """The regression this guards against: the database was reset (or the table dropped by hand)
    while manifest.json was left alone. Without this check, an otherwise-fresh manifest makes
    has_changes() return False forever, and the whole pipeline silently no-ops."""
    from embed.__main__ import has_changes

    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    fresh = {"1": {"hash": _digest_of(tmp_path / "chunks" / "1.jsonl"), "ids": ["1:0:0"]}}

    assert has_changes(tmp_path / "chunks", fresh, verify=False, list_store_ids=None,
                        table_exists=lambda: False) is True
    assert has_changes(tmp_path / "chunks", fresh, verify=False, list_store_ids=None,
                        table_exists=lambda: True) is False


def test_has_changes_does_not_bother_checking_table_exists_when_already_changed(tmp_path):
    """table_exists is the last, cheapest-to-skip check: if a page already changed on disk, real
    work is happening regardless, so the extra query is skipped."""
    from embed.__main__ import has_changes

    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])  # new page: already "changed" from the disk scan alone

    def boom():
        raise AssertionError("table_exists must not be called when a page already changed")

    assert has_changes(tmp_path / "chunks", {}, verify=False, list_store_ids=None, table_exists=boom) is True


def test_has_changes_true_when_an_unchanged_file_now_fails_validation(tmp_path, monkeypatch):
    """The other regression: a page that was fine and is poisoned later (a redact pattern
    tightened, a contract change), with an identical file (unchanged hash), must still be reported
    as changed, so main() does not skip it forever via has_changes()."""
    import embed.__main__ as mod

    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    fresh = {"1": {"hash": _digest_of(tmp_path / "chunks" / "1.jsonl"), "ids": ["1:0:0"]}}
    assert mod.has_changes(tmp_path / "chunks", fresh, verify=False, list_store_ids=None) is False

    monkeypatch.setattr(mod, "redact", lambda text: (text, ["fake-secret"]))
    assert mod.has_changes(tmp_path / "chunks", fresh, verify=False, list_store_ids=None) is True


def _digest_of(path):
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- U7: run() writes through `writer` (AtomicWriter-shaped) instead of store.add_documents/delete
# --- when one is given; None (every test above) keeps the old two-call behaviour, unchanged. -----


class RecordingWriter:
    """Stands in for embed.__main__.AtomicWriter: records calls instead of touching a real store,
    so these tests never need a real Postgres connection."""

    def __init__(self):
        self.replace_calls: list[tuple] = []
        self.delete_calls: list[list[str]] = []

    def replace_page(self, docs, new_ids, stale_ids):
        self.replace_calls.append((list(docs), list(new_ids), list(stale_ids)))

    def delete(self, ids):
        self.delete_calls.append(list(ids))


def test_writer_given_a_new_page_calls_replace_page_once_not_store_add_documents(tmp_path):
    emb, store = make_store()
    store.add_documents = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not be called"))
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "hello")])
    w = RecordingWriter()

    r = go(tmp_path, store, writer=w)

    assert r.pages_embedded == 1
    assert len(w.replace_calls) == 1
    docs, new_ids, stale_ids = w.replace_calls[0]
    assert new_ids == ["1:0:0"] and stale_ids == [] and docs[0].page_content.endswith("hello")


def test_writer_given_an_edited_page_passes_new_docs_and_stale_ids_in_one_call(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "old"), chunk("1", 0, 1, "second")])
    go(tmp_path, store)  # first run: no writer, seeds the store the ordinary way
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "new", version=2)])
    store.add_documents = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not be called"))
    store.delete = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not be called"))
    w = RecordingWriter()

    go(tmp_path, store, writer=w)

    assert len(w.replace_calls) == 1  # add and stale-delete arrive together, not as two writer calls
    docs, new_ids, stale_ids = w.replace_calls[0]
    assert new_ids == ["1:0:0"] and stale_ids == ["1:0:1"]
    assert w.delete_calls == []


def test_writer_given_gone_pages_call_delete_not_store_delete(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    write_chunks(tmp_path, "2", [chunk("2", 0, 0, "b")])
    go(tmp_path, store)
    (tmp_path / "chunks" / "2.jsonl").unlink()
    store.delete = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not be called"))
    w = RecordingWriter()

    r = go(tmp_path, store, writer=w)

    assert r.pages_deleted == 1
    assert w.delete_calls == [["2:0:0"]]


def test_writer_given_orphans_call_delete_not_store_delete(tmp_path):
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "one"), chunk("1", 0, 1, "two")])
    go(tmp_path, store)
    (tmp_path / "embed" / "manifest.json").unlink()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "one", version=2)])  # page shrinks to one chunk
    store.delete = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not be called"))
    w = RecordingWriter()

    r = go(tmp_path, store, verify=True, writer=w, list_store_ids=lambda: set(stored_ids(store)))

    assert r.orphans_removed == 1
    assert w.delete_calls == [["1:0:1"]]


def test_writer_is_not_called_when_a_page_has_nothing_new_or_stale_to_write(tmp_path):
    """Only pages that actually changed reach the writer at all (has_changes()/the skip check are
    unaffected by this unit): an unchanged page must not produce an empty replace_page() call."""
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    go(tmp_path, store)
    w = RecordingWriter()

    r = go(tmp_path, store, writer=w)

    assert r.pages_skipped == 1
    assert w.replace_calls == [] and w.delete_calls == []


def test_atomic_writer_builds_its_engine_once_and_reuses_it_across_calls(monkeypatch):
    """Review fix: AtomicWriter must not open (and dispose) a fresh engine/connection on every
    single replace_page()/delete() call -- it must build ONE engine on construction and reuse it
    for every call during its lifetime, closing it only once via close()."""
    import rag_store
    from embed.__main__ import AtomicWriter

    engine_calls = []

    class FakeEngine:
        def __init__(self):
            self.disposed = False

        def dispose(self):
            self.disposed = True

    def fake_engine(dsn):
        e = FakeEngine()
        engine_calls.append(e)
        return e

    replace_calls, delete_calls = [], []
    monkeypatch.setattr(rag_store, "_engine", fake_engine)
    monkeypatch.setattr(rag_store, "replace_page", lambda engine, *a, **k: replace_calls.append(engine))
    monkeypatch.setattr(rag_store, "delete_pages", lambda engine, *a, **k: delete_calls.append(engine))

    w = AtomicWriter("postgresql://ignored", object())
    assert len(engine_calls) == 1  # built once, on construction

    w.replace_page([], [], [])
    w.replace_page([], [], [])
    w.delete(["x"])

    assert len(engine_calls) == 1  # still just the one: no new engine per call
    assert replace_calls == [engine_calls[0], engine_calls[0]]  # same engine object, every call
    assert delete_calls == [engine_calls[0]]
    assert engine_calls[0].disposed is False  # not yet closed: the caller (a run) still owns it

    w.close()
    assert engine_calls[0].disposed is True


def test_writer_given_a_poison_pages_cleanup_delete_goes_through_it_too(tmp_path):
    """Review fix: the poison-page cleanup delete (dirty_ids, in the exception handler) is a 4th
    write site that must also honour `writer` when one is given -- run()'s own docstring claims
    every write goes through it, and before this fix this one site still called store.delete()
    directly even with a writer present."""
    emb, store = make_store()
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "will be poisoned")])
    go(tmp_path, store)  # page 1 has old rows in the store now
    write_chunks(tmp_path, "1", [{**chunk("1", 0, 0, "poisoned"), "text": ""}])  # now fails validation
    store.delete = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not be called"))
    w = RecordingWriter()

    r = go(tmp_path, store, writer=w)

    assert r.pages_failed == 1
    assert w.delete_calls == [["1:0:0"]]
