"""main() orchestration: argparse, the exit-code table, the report, lazy model load, the advisory
lock, and --rebuild's refusal. build/list_ids/lock/drop/exists are always injected fakes here:
main() must never touch a real Postgres or load the real embedding model in this file."""
import hashlib
import json

import pytest
from jsonschema import Draft202012Validator
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from embed.__main__ import MODEL, main
from rag_store import DbUnavailable


class Counting(Embeddings):
    def __init__(self):
        self.inner = DeterministicFakeEmbedding(size=8)
        self.embedded: list[str] = []

    def embed_documents(self, texts):
        self.embedded += texts
        return self.inner.embed_documents(texts)

    def embed_query(self, text):
        return self.inner.embed_query(text)


def chunk(pid, sec, idx, text, version=1):
    return {"schema_version": 1, "chunk_id": f"{pid}:{sec}:{idx}", "page_id": pid, "title": "T",
            "space_id": "9", "version": version, "url": f"http://x/{pid}", "heading_path": ["T"],
            "section_idx": sec, "chunk_idx": idx, "text": text}


def write_chunks(data_dir, pid, chunks):
    d = data_dir / "chunks"
    d.mkdir(exist_ok=True)
    (d / f"{pid}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in chunks))


class FakeLock:
    def release(self) -> None:
        pass


def fake_lock(dsn):
    return FakeLock()


def fake_exists(dsn):
    """The store table is there: most tests are not about the missing-table self-heal, so this is
    the default injected everywhere has_changes() would otherwise reach the real, network-touching
    rag_store.table_exists."""
    return True


def fake_build_factory(store=None, created=False):
    """A build() double that records whether it was ever called (the model-load check) and hands
    back an in-memory store, never a real Postgres connection. Pass a previous factory's `.store`
    to simulate a second main() call reusing the same (persistent, in production) table. `created`
    simulates rag_store.open_store actually having to (re)create the table (the real behavior when
    it was missing), which is also what makes main() unlink a stale manifest before run()."""
    calls = {"n": 0}
    store = store or InMemoryVectorStore(Counting())

    def build(dsn, model_name):
        calls["n"] += 1
        return store, (lambda t: len(t.split())), created

    build.calls = calls
    build.store = store
    return build


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DATABASE_URL", "postgresql://unused/in-these-tests")
    return tmp_path


def contract_dir():
    from rag_common import contracts_dir

    return contracts_dir()


def load_report(path):
    return json.loads(path.read_text())


def validate(report):
    schema = json.loads((contract_dir() / "stage_report.v1.schema.json").read_text())
    Draft202012Validator(schema).validate(report)


def test_rebuild_without_yes_drop_table_refuses_and_drops_nothing(tmp_path):
    drop_calls = []
    code = main(["--rebuild"], drop=lambda dsn: drop_calls.append(dsn))
    assert code == 2 and drop_calls == []


def test_yes_drop_table_alone_is_a_config_error(tmp_path):
    drop_calls = []
    code = main(["--yes-drop-table"], drop=lambda dsn: drop_calls.append(dsn))
    assert code == 2 and drop_calls == []


def test_rebuild_with_confirmation_drops_and_reembeds_everything(tmp_path):
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    build = fake_build_factory()
    drop_calls = []
    report = tmp_path / "report.json"
    code = main(["--rebuild", "--yes-drop-table", "--report", str(report)],
                build=build, drop=lambda dsn: drop_calls.append(dsn), lock=fake_lock, exists=fake_exists)
    assert code == 0 and drop_calls == ["postgresql://unused/in-these-tests"]
    assert build.calls["n"] == 1
    r = load_report(report)
    assert r["mode"] == "rebuild" and r["result"] == "ok" and r["counts"]["pages_embedded"] == 1


def test_rebuild_with_a_busy_lock_drops_nothing_and_leaves_the_manifest_alone(tmp_path):
    """A lock-busy rebuild must be as inert as a lock-busy normal run: no DROP TABLE, no manifest
    unlink, no model load."""
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    manifest_path = tmp_path / "embed" / "manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps({"model": "m", "pages": {"1": {"hash": "keep-me", "ids": ["1:0:0"]}}}))
    build = fake_build_factory()
    drop_calls = []
    report = tmp_path / "report.json"

    code = main(["--rebuild", "--yes-drop-table", "--report", str(report)],
                build=build, drop=lambda dsn: drop_calls.append(dsn), lock=lambda dsn: None)

    assert code == 1 and drop_calls == [] and build.calls["n"] == 0
    assert json.loads(manifest_path.read_text())["pages"]["1"]["hash"] == "keep-me"
    assert load_report(report)["result"] == "failed"


def test_a_lock_release_failure_still_writes_the_report(tmp_path):
    class BreaksOnRelease:
        def release(self):
            raise RuntimeError("connection already closed")

    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    build = fake_build_factory()
    report = tmp_path / "report.json"

    code = main(["--report", str(report)], build=build, lock=lambda dsn: BreaksOnRelease(), exists=fake_exists)

    assert code == 0  # the run itself still succeeded; only releasing the lock afterwards failed
    r = load_report(report)  # must exist and validate: a lock-release failure must not skip it
    assert r["result"] == "ok" and r["counts"]["pages_embedded"] == 1


def test_no_change_never_calls_build_the_model_factory(tmp_path):
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    build = fake_build_factory()
    report = tmp_path / "r1.json"
    assert main(["--report", str(report)], build=build, lock=fake_lock, exists=fake_exists) == 0
    assert build.calls["n"] == 1  # first run: page 1 is new

    build2 = fake_build_factory()
    report2 = tmp_path / "r2.json"
    assert main(["--report", str(report2)], build=build2, lock=fake_lock, exists=fake_exists) == 0
    assert build2.calls["n"] == 0  # nothing changed: the model is never loaded
    r = load_report(report2)
    assert r["result"] == "ok" and r["counts"]["pages_embedded"] == 0


def test_lock_busy_fails_cleanly_and_never_calls_build(tmp_path):
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    build = fake_build_factory()
    report = tmp_path / "report.json"
    code = main(["--report", str(report)], build=build, lock=lambda dsn: None, exists=fake_exists)
    assert code == 1 and build.calls["n"] == 0
    assert load_report(report)["result"] == "failed"


def test_verify_db_unavailable_at_the_plan_stage_exits_1_with_no_deletes_and_no_model_load(tmp_path):
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    build = fake_build_factory()

    def boom(dsn):
        raise DbUnavailable("connection refused")

    report = tmp_path / "report.json"
    code = main(["--verify", "--report", str(report)], build=build, list_ids=boom, lock=fake_lock)
    assert code == 1 and build.calls["n"] == 0
    r = load_report(report)
    assert r["result"] == "db_unavailable" and r["counts"]["pages_deleted"] == 0


def test_report_validates_against_stage_report_v1_and_has_no_titles_emails_or_text(tmp_path):
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "some page text nobody should see in the report")])
    build = fake_build_factory()
    report = tmp_path / "report.json"
    assert main(["--report", str(report)], build=build, lock=fake_lock, exists=fake_exists) == 0
    r = load_report(report)
    validate(r)  # raises if it breaks the contract
    blob = json.dumps(r)
    assert "some page text" not in blob and "title" not in r["counts"] and "@" not in blob


def test_bad_flag_combination_is_a_usage_error_before_any_report(tmp_path):
    assert main(["--yes-drop-table"]) == 2
    assert not (tmp_path / "report.json").exists()


def test_report_changed_is_true_when_only_a_poison_page_was_removed(tmp_path):
    """A run that embeds nothing new but does remove a poisoned page's old rows changed the store,
    even though pages_embedded and pages_deleted are both 0."""
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    build = fake_build_factory()
    report1 = tmp_path / "r1.json"
    assert main(["--report", str(report1)], build=build, lock=fake_lock, exists=fake_exists) == 0

    write_chunks(tmp_path, "1", [{**chunk("1", 0, 0, "a"), "text": ""}])  # now poisoned
    build2 = fake_build_factory(store=build.store)
    report2 = tmp_path / "r2.json"
    code = main(["--report", str(report2)], build=build2, lock=fake_lock, exists=fake_exists)

    assert code == 1
    r = load_report(report2)
    assert r["counts"]["pages_embedded"] == 0 and r["counts"]["pages_deleted"] == 0
    assert r["counts"]["pages_failed"] == 1
    assert r["changed"] is True


# --- regressions found in review: the table is gone but the manifest is not, and an unchanged file
# --- that starts failing validation must still be looked at again -------------------------------


def _fresh_manifest(tmp_path, pid, ids):
    """A manifest that already thinks `pid` is fully embedded and unchanged (hash matches the file
    on disk right now)."""
    manifest_path = tmp_path / "embed" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256((tmp_path / "chunks" / f"{pid}.jsonl").read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps({"model": MODEL, "pages": {pid: {"hash": digest, "ids": ids}}}))
    return manifest_path


def test_verify_reembeds_everything_when_list_chunk_ids_reports_no_ids(tmp_path):
    """This exercises the list_ids-returns-empty path only (what rag_store.list_chunk_ids itself
    does for a missing table, tested separately in rag_store's own suite): with a "fresh" manifest,
    an empty listing on its own must force a full re-embed rather than reporting `failed`. Note
    `exists=fake_exists` (True) here: this test does NOT exercise has_changes()'s independent
    table_exists() check; see the next test for that specifically."""
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    _fresh_manifest(tmp_path, "1", ["1:0:0"])
    build = fake_build_factory(created=True)  # the table did not exist: open_store recreates it empty
    report = tmp_path / "report.json"

    code = main(["--verify", "--report", str(report)], build=build, list_ids=lambda dsn: set(),
                lock=fake_lock, exists=fake_exists)

    assert code == 0  # not "failed": the manifest was just stale next to a fresh table
    assert build.calls["n"] == 1  # verify must actually run the re-embed, not skip
    r = load_report(report)
    assert r["result"] == "ok" and r["counts"]["pages_embedded"] == 1


def test_verify_reembeds_everything_when_the_table_itself_is_reported_missing(tmp_path):
    """Mirrors test_normal_run_reembeds_when_the_manifest_is_fresh_but_the_table_is_gone, but for
    --verify: list_ids reports ids that look perfectly consistent with the manifest (so the
    verify-specific "expected minus store_ids" check alone would not catch anything), yet an
    independent exists()=False must still force the re-embed. Without this, a --verify run could
    rely solely on list_chunk_ids' own missing-table tolerance and never actually exercise
    has_changes()'s table_exists() check on the --verify path."""
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    _fresh_manifest(tmp_path, "1", ["1:0:0"])
    build = fake_build_factory(created=True)  # the table did not exist: open_store recreates it empty
    report = tmp_path / "report.json"

    code = main(["--verify", "--report", str(report)], build=build, list_ids=lambda dsn: {"1:0:0"},
                lock=fake_lock, exists=lambda dsn: False)

    assert code == 0
    assert build.calls["n"] == 1  # must not silently skip: exists()=False forces it even though
                                   # list_ids on its own looked consistent with the manifest
    r = load_report(report)
    assert r["result"] == "ok" and r["counts"]["pages_embedded"] == 1


def test_normal_run_reembeds_when_the_manifest_is_fresh_but_the_table_is_gone(tmp_path):
    """No --verify at all: a plain `embed` run must also self-heal when the table itself is
    missing, not require a human to delete the manifest or pass --rebuild."""
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    _fresh_manifest(tmp_path, "1", ["1:0:0"])
    build = fake_build_factory(created=True)  # the table did not exist: open_store recreates it empty
    report = tmp_path / "report.json"

    code = main(["--report", str(report)], build=build, lock=fake_lock, exists=lambda dsn: False)

    assert code == 0
    assert build.calls["n"] == 1  # must not silently skip as "no_change"
    r = load_report(report)
    assert r["result"] == "ok" and r["counts"]["pages_embedded"] == 1


def test_normal_run_with_the_table_present_and_nothing_changed_still_skips(tmp_path):
    """Companion to the previous test: confirms the fix did not just make every run "changed"."""
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    _fresh_manifest(tmp_path, "1", ["1:0:0"])
    build = fake_build_factory()
    report = tmp_path / "report.json"

    code = main(["--report", str(report)], build=build, lock=fake_lock, exists=fake_exists)

    assert code == 0
    assert build.calls["n"] == 0
    assert load_report(report)["counts"]["pages_embedded"] == 0


def test_a_crash_inside_build_after_the_table_is_recreated_still_leaves_the_manifest_gone(tmp_path):
    """The table was missing (exists()=False), so build() is about to (re)create it, but build()
    itself raises partway through (e.g. a real open_store's apply_vector_index failing right after
    CREATE TABLE succeeds: the table exists again, empty, but build() never returns `created=True`
    to trigger the ordinary post-return manifest delete). The manifest must already be gone BEFORE
    build() is even called, so this crash still leaves it gone; otherwise the next tick would see
    table_exists()=True next to an intact "fresh" manifest and silently no-op forever."""
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    manifest_path = _fresh_manifest(tmp_path, "1", ["1:0:0"])
    report = tmp_path / "report.json"

    def crashing_build(dsn, model_name):
        raise RuntimeError("apply_vector_index failed after CREATE TABLE succeeded")

    code = main(["--report", str(report)], build=crashing_build, lock=fake_lock, exists=lambda dsn: False)

    assert code == 1
    assert not manifest_path.exists()  # gone despite build() never returning

    # Second tick: build() works now (as it would once the underlying problem clears). The
    # manifest being gone must make the page actually get embedded, not skipped as unchanged.
    build2 = fake_build_factory(created=True)
    report2 = tmp_path / "report2.json"
    code2 = main(["--report", str(report2)], build=build2, lock=fake_lock, exists=lambda dsn: False)

    assert code2 == 0
    assert build2.calls["n"] == 1
    r2 = load_report(report2)
    assert r2["result"] == "ok" and r2["counts"]["pages_embedded"] == 1


# --- U7: main() accepts a build() that also returns a writer (the real build_store's shape) ------


class RecordingWriter:
    def __init__(self):
        self.replace_calls = []
        self.closed = 0

    def replace_page(self, docs, new_ids, stale_ids):
        self.replace_calls.append((list(docs), list(new_ids), list(stale_ids)))

    def delete(self, ids):
        pass

    def close(self):
        self.closed += 1


def test_a_build_that_returns_a_4th_item_wires_it_as_run_s_writer(tmp_path):
    """build_store (never faked here elsewhere; production only) returns a 4-tuple with an
    AtomicWriter as the 4th item. main() must thread that through to run() as `writer`, so a real
    run always writes atomically; a 3-tuple build() (every other test in this file) must keep
    working exactly as before, with no writer."""
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    writer = RecordingWriter()
    store = InMemoryVectorStore(Counting())
    store.add_documents = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not use the plain path"))

    def build(dsn, model_name):
        return store, (lambda t: len(t.split())), False, writer

    report = tmp_path / "report.json"
    code = main(["--report", str(report)], build=build, lock=fake_lock, exists=fake_exists)

    assert code == 0
    assert len(writer.replace_calls) == 1
    assert writer.closed == 1  # its whole lifetime is this one _build_and_run() call
    assert load_report(report)["counts"]["pages_embedded"] == 1


def test_the_writer_is_closed_even_when_run_raises(tmp_path):
    """Review fix: writer.close() must run on the failure path too (a real AtomicWriter's engine
    would otherwise leak a connection whenever a page's write call raises)."""

    class CrashingWriter(RecordingWriter):
        def replace_page(self, docs, new_ids, stale_ids):
            raise RuntimeError("db down mid-run")

    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    writer = CrashingWriter()
    store = InMemoryVectorStore(Counting())

    def build(dsn, model_name):
        return store, (lambda t: len(t.split())), False, writer

    # main() itself catches every exception (never lets a store failure crash the process, so the
    # report still gets written); the crash still has to propagate up through _build_and_run()'s
    # finally first, which is the thing this test actually pins.
    code = main(["--report", str(tmp_path / "report.json")], build=build, lock=fake_lock, exists=fake_exists)

    assert code == 1
    assert writer.closed == 1


def test_an_unchanged_file_that_starts_failing_validation_is_caught_on_the_next_main_call(tmp_path, monkeypatch):
    """A page embeds fine once. The identical file later starts failing validation (simulated here
    via a patched redact, standing in for a tightened pattern or a contract change). Before the
    has_changes() fix, this would never be looked at again: its hash never changes, so main() would
    keep skipping it as "no_change" forever."""
    write_chunks(tmp_path, "1", [chunk("1", 0, 0, "a")])
    build = fake_build_factory()
    report1 = tmp_path / "r1.json"
    assert main(["--report", str(report1)], build=build, lock=fake_lock, exists=fake_exists) == 0

    import embed.__main__ as mod

    monkeypatch.setattr(mod, "redact", lambda text: (text, ["fake-secret"]))  # same file, now poisoned
    build2 = fake_build_factory(store=build.store)
    report2 = tmp_path / "r2.json"
    code = main(["--report", str(report2)], build=build2, lock=fake_lock, exists=fake_exists)

    assert code == 1  # isolated and reported, not silently skipped
    assert build2.calls["n"] == 1  # has_changes() must have detected it despite the unchanged hash
    r = load_report(report2)
    assert r["counts"]["pages_failed"] == 1
