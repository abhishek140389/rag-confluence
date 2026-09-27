"""Pure logic only (no Postgres, no model). rag_store has no venv of its own that is cheap to build,
so run these from a service that installs it: cd services/retrieve && uv run pytest ../../libs/rag_store/tests"""
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import InterfaceError, OperationalError, ProgrammingError

from rag_store import ID_COLUMN, TABLE, DbUnavailable, _already_exists, _create, _guard, list_chunk_ids


class PgError(Exception):
    def __init__(self, sqlstate=None, orig=None, msg="boom"):
        super().__init__(msg)
        self.sqlstate, self.orig = sqlstate, orig


def test_already_exists_is_decided_by_the_postgres_error_code_found_anywhere_in_the_chain():
    assert _already_exists(PgError("42P07"))  # duplicate table or index
    assert _already_exists(PgError(orig=PgError("42710")))  # wrapped, like SQLAlchemy does
    try:
        raise PgError(msg="outer") from PgError("42P06")
    except PgError as e:
        assert _already_exists(e)


def test_other_failures_are_not_mistaken_for_already_exists_even_if_the_text_says_so():
    assert not _already_exists(PgError("42501", msg="permission denied; relation already exists"))
    assert not _already_exists(Exception("relation already exists"))  # right words, no error code
    assert not _already_exists(PgError(orig=PgError("08006")))  # connection failure


def test_create_returns_true_on_success_false_on_duplicate_and_raises_otherwise():
    assert _create(lambda: None) is True

    def duplicate():
        raise PgError("42P07")

    def broken():
        raise PgError("42501", msg="already exists somewhere in this text")

    assert _create(duplicate) is False
    with pytest.raises(PgError):
        _create(broken)


def sqlite_with_ids(*ids):
    """A real (in-process) SQLAlchemy engine standing in for Postgres: enough to exercise the raw
    SQL list_chunk_ids runs, with no Postgres involved."""
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(text(f'CREATE TABLE "{TABLE}" ("{ID_COLUMN}" TEXT)'))
        for i in ids:
            conn.execute(text(f'INSERT INTO "{TABLE}" VALUES (:i)'), {"i": i})
    return engine


def test_list_chunk_ids_reads_the_id_column_directly():
    engine = sqlite_with_ids("1:0:0", "1:0:1", "2:0:0")
    assert list_chunk_ids(engine) == {"1:0:0", "1:0:1", "2:0:0"}


def test_list_chunk_ids_on_an_empty_table_is_an_empty_set():
    engine = sqlite_with_ids()
    assert list_chunk_ids(engine) == set()


def test_guard_turns_an_operational_error_into_db_unavailable():
    """OperationalError is SQLAlchemy's name for "the connection itself is the problem": refused,
    timed out, gone away."""
    class BrokenOrig(Exception):
        pass

    def boom():
        raise OperationalError("SELECT 1", {}, BrokenOrig("connection refused"))

    with pytest.raises(DbUnavailable):
        _guard(boom)


def test_guard_turns_an_interface_error_into_db_unavailable():
    def boom():
        raise InterfaceError("SELECT 1", {}, Exception("connection already closed"))

    with pytest.raises(DbUnavailable):
        _guard(boom)


def test_guard_lets_a_programming_error_raise_as_itself_not_db_unavailable():
    """A bad query (e.g. a table that does not exist: Postgres raises this as ProgrammingError /
    UndefinedTable, SQLSTATE 42P01) is a schema bug, not "Postgres is down", and must not be
    reported as db_unavailable. Built directly rather than via a real sqlite query: sqlite's own
    driver raises a missing table as OperationalError (unlike psycopg), so a real sqlite query
    would not exercise the Postgres-shaped case this guards against."""
    class UndefinedTable(Exception):
        pass

    def boom():
        raise ProgrammingError("SELECT 1", {}, UndefinedTable('relation "chunks" does not exist'))

    with pytest.raises(ProgrammingError):
        _guard(boom)


def test_guard_lets_a_real_bug_raise_as_itself():
    def boom():
        raise ValueError("not a connection problem")

    with pytest.raises(ValueError):
        _guard(boom)


def test_list_chunk_ids_with_a_dsn_string_disposes_its_own_throwaway_engine(monkeypatch):
    import rag_store

    engine = sqlite_with_ids("1:0:0")
    disposed = {"n": 0}
    real_dispose = engine.dispose
    engine.dispose = lambda: (disposed.__setitem__("n", disposed["n"] + 1), real_dispose())[0]
    monkeypatch.setattr(rag_store, "_engine", lambda dsn: engine)
    assert rag_store.list_chunk_ids("sqlite://ignored") == {"1:0:0"}
    assert disposed["n"] == 1


# --- table_exists / a missing table is not an error --------------------------------------------
#
# table_exists (and list_chunk_ids, which uses it) must treat ONLY the specific "this relation does
# not exist" SQLSTATE (42P01, Postgres's UndefinedTable) as "missing". sqlite has no SQLSTATE
# concept at all, so a real sqlite query cannot exercise either the "missing" or the "genuine
# error" case the way real Postgres actually shapes them: both are built directly here, the same
# way test_guard_lets_a_programming_error_raise_as_itself_not_db_unavailable already does.


class FakeDbConn:
    """A connection whose one query always raises `error`."""

    def __init__(self, error):
        self._error = error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, *a, **k):
        raise self._error


class FakeDbEngine:
    def __init__(self, error):
        self._error = error
        self.disposed = False

    def connect(self):
        return FakeDbConn(self._error)

    def dispose(self):
        self.disposed = True


def test_table_exists_true_when_the_table_is_there():
    from rag_store import table_exists

    engine = sqlite_with_ids("1:0:0")
    assert table_exists(engine) is True


def test_table_exists_false_only_for_the_undefined_table_sqlstate():
    from rag_store import table_exists

    engine = FakeDbEngine(ProgrammingError("SELECT 1", {}, PgError(sqlstate="42P01")))  # UndefinedTable
    assert table_exists(engine) is False


def test_table_exists_still_raises_db_unavailable_on_a_real_connection_failure(monkeypatch):
    import rag_store

    class DeadEngine:
        def connect(self):
            raise OperationalError("SELECT 1", {}, Exception("connection refused"))

        def dispose(self):
            pass

    monkeypatch.setattr(rag_store, "_engine", lambda dsn: DeadEngine())
    with pytest.raises(rag_store.DbUnavailable):
        rag_store.table_exists("sqlite://ignored")


def test_table_exists_does_not_treat_a_connection_drop_mid_query_as_a_missing_table():
    """The bug this closes: ANY OperationalError (or ProgrammingError) used to mean "missing", so a
    transient connection drop, a statement_timeout, or a permission-denied error mid-query all
    reported "table missing" instead of surfacing as db_unavailable or a real error. Only SQLSTATE
    42P01 means missing now; anything else, even the same exception class, must not be swallowed."""
    from rag_store import DbUnavailable, table_exists

    # admin_shutdown: a real "the connection itself is the problem" SQLSTATE, wrapped in
    # OperationalError exactly like a connection refused would be.
    engine = FakeDbEngine(OperationalError("SELECT 1", {}, PgError(sqlstate="57P01")))
    with pytest.raises(DbUnavailable):
        table_exists(engine)


def test_table_exists_lets_a_non_missing_table_programming_error_raise_as_itself():
    """A ProgrammingError that is not UndefinedTable (e.g. a genuine bad-SQL bug) is still a bug,
    not "the table is missing", and must not be reported as either False or db_unavailable."""
    from rag_store import table_exists

    engine = FakeDbEngine(ProgrammingError("SELECT 1", {}, PgError(sqlstate="42601")))  # syntax_error
    with pytest.raises(ProgrammingError):
        table_exists(engine)


def test_list_chunk_ids_on_a_missing_table_is_an_empty_set_not_an_exception():
    """Before this fix, a dropped/never-created table made list_chunk_ids raise (uncaught by the
    narrowed _guard, correctly: it is not a connection problem). embed's --verify needs "no ids in
    a table that is not there" to mean the same thing as "no ids": an empty set, so the caller can
    decide to rebuild instead of crashing or reporting db_unavailable."""
    from rag_store import list_chunk_ids

    engine = FakeDbEngine(ProgrammingError("SELECT 1", {}, PgError(sqlstate="42P01")))
    assert list_chunk_ids(engine) == set()


# --- try_advisory_lock commits right after acquiring (autobegin must not linger) ----------------


class FakeResult:
    def __init__(self, value):
        self._value = value

    def scalar(self):
        return self._value


class FakeConn:
    def __init__(self, got):
        self._got = got
        self.committed = False
        self.closed = False

    def execute(self, *a, **k):
        return FakeResult(self._got)

    def commit(self):
        self.committed = True

    def close(self):
        self.closed = True


class FakeLockEngine:
    def __init__(self, got):
        self.conn = FakeConn(got)
        self.disposed = False

    def connect(self):
        return self.conn

    def dispose(self):
        self.disposed = True


def test_try_advisory_lock_commits_the_connection_right_after_acquiring(monkeypatch):
    import rag_store

    engine = FakeLockEngine(got=True)
    monkeypatch.setattr(rag_store, "_engine", lambda dsn: engine)

    lock = rag_store.try_advisory_lock("sqlite://ignored", key=1)

    assert lock is not None
    assert engine.conn.committed is True  # the implicit autobegin transaction must not be left open
    assert engine.conn.closed is False  # not released yet: the caller still holds the lock
    lock.release()
    assert engine.conn.closed and engine.disposed


def test_try_advisory_lock_busy_never_commits_it_just_closes(monkeypatch):
    """When the lock is not acquired, there is nothing to keep open: no commit needed, just close."""
    import rag_store

    engine = FakeLockEngine(got=False)
    monkeypatch.setattr(rag_store, "_engine", lambda dsn: engine)

    assert rag_store.try_advisory_lock("sqlite://ignored", key=1) is None
    assert engine.conn.committed is False
    assert engine.conn.closed and engine.disposed


# --- replace_page / delete_pages: one transaction, no real Postgres -----------------------------
#
# A fake engine/connection that records every SQL statement (text + params) it is asked to execute,
# and counts how many times `.begin()` (one transaction) is opened. This is enough to prove the
# property that matters: everything replace_page() does for one page happens inside a SINGLE
# begin()/commit block, so a crash between "insert the new rows" and "delete the stale ones" can no
# longer happen (Postgres itself guarantees that once the block is one transaction; a fake DB can't
# simulate a real crash, but it CAN prove no second transaction boundary exists to crash between).


class FakeTxnConn:
    def __init__(self, log):
        self.log = log

    def execute(self, stmt, params=None):
        self.log.append((str(stmt), dict(params or {})))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeTxnEngine:
    def __init__(self):
        self.statements: list[tuple[str, dict]] = []
        self.begin_calls = 0
        self.disposed = False

    def begin(self):
        self.begin_calls += 1
        return FakeTxnConn(self.statements)

    def dispose(self):
        self.disposed = True


class FakeEmbeddings:
    """Deterministic, no model: one fixed-length vector per call, remembers what it was asked."""

    def __init__(self, dim=4):
        self.dim = dim
        self.calls: list[list[str]] = []

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [[float(i)] * self.dim for i in range(len(texts))]


class Doc:
    """Stands in for langchain_core.documents.Document: only page_content and metadata are used."""

    def __init__(self, page_content, metadata):
        self.page_content = page_content
        self.metadata = metadata


def test_replace_page_runs_the_insert_and_the_stale_delete_in_one_transaction():
    from rag_store import ID_COLUMN, TSV_COLUMN, replace_page

    engine = FakeTxnEngine()
    docs = [Doc("new text", {"page_id": "1", "space_id": "9", "version": 2, "url": "u", "title": "T",
                              "heading_path": ["T"], "section_idx": 0, "chunk_idx": 0})]
    replace_page(engine, FakeEmbeddings(), docs, new_ids=["1:0:0"], stale_ids=["1:0:1", "1:0:2"], table="scratch")

    assert engine.begin_calls == 1  # everything below happened inside that one begin()
    sql_texts = [sql for sql, _ in engine.statements]
    assert len(sql_texts) == 2  # one INSERT (one row), one batched DELETE
    insert_sql, insert_params = engine.statements[0]
    assert "INSERT INTO" in insert_sql and TSV_COLUMN in insert_sql and "to_tsvector(" in insert_sql
    assert insert_params["id"] == "1:0:0" and insert_params["content"] == "new text"
    delete_sql, delete_params = engine.statements[1]
    assert "DELETE FROM" in delete_sql and ID_COLUMN in delete_sql
    assert delete_params["ids"] == ["1:0:1", "1:0:2"]


def test_replace_page_with_nothing_stale_still_uses_one_transaction_and_no_delete():
    from rag_store import replace_page

    engine = FakeTxnEngine()
    docs = [Doc("x", {"page_id": "1", "space_id": "9", "version": 1, "url": "u", "title": "T"})]
    replace_page(engine, FakeEmbeddings(), docs, new_ids=["1:0:0"], stale_ids=[], table="scratch")

    assert engine.begin_calls == 1
    assert len(engine.statements) == 1  # insert only, no delete statement at all


def test_replace_page_with_no_docs_and_only_stale_ids_still_one_transaction():
    """A page that lost every chunk: no insert, but the stale delete must still happen, still
    inside a transaction (trivially one, since it is the only statement)."""
    from rag_store import replace_page

    engine = FakeTxnEngine()
    replace_page(engine, FakeEmbeddings(), docs=[], new_ids=[], stale_ids=["1:0:0"], table="scratch")

    assert engine.begin_calls == 1
    assert len(engine.statements) == 1
    assert "DELETE FROM" in engine.statements[0][0]


def test_replace_page_completely_empty_is_a_true_no_op():
    from rag_store import replace_page

    engine = FakeTxnEngine()
    replace_page(engine, FakeEmbeddings(), docs=[], new_ids=[], stale_ids=[], table="scratch")

    assert engine.begin_calls == 0  # nothing to do: not even an empty transaction is opened


def test_replace_page_content_tsv_expression_matches_the_library_exactly():
    """The library's own aadd_embeddings builds `to_tsvector('pg_catalog.english', :tsv_content)`
    (async_vectorstore.py, HybridSearchConfig's default tsv_lang). If this ever drifts, keyword
    search built against rows written by replace_page would silently stop matching rows written by
    the library's own add_documents(), which is the exact bug this function exists to avoid."""
    from rag_store import replace_page

    engine = FakeTxnEngine()
    docs = [Doc("hello world", {"page_id": "1", "space_id": "9", "version": 1, "url": "u", "title": "T"})]
    replace_page(engine, FakeEmbeddings(), docs, new_ids=["1:0:0"], stale_ids=[], table="scratch")

    insert_sql, params = engine.statements[0]
    assert "to_tsvector('pg_catalog.english', :tsv_content)" in insert_sql
    assert params["tsv_content"] == "hello world" == params["content"]


def test_replace_page_metadata_columns_and_json_column_match_the_library_split():
    """page_id/space_id/version/url/title go into their own SQL columns (bound params); anything
    else in the metadata (here heading_path, section_idx, chunk_idx) goes into the JSON
    langchain_metadata column, and is excluded from the per-column values -- the same split
    PGVectorStore.aadd_embeddings does."""
    import json as _json

    from rag_store import replace_page

    engine = FakeTxnEngine()
    docs = [Doc("t", {"page_id": "1", "space_id": "9", "version": 1, "url": "u", "title": "T",
                       "heading_path": ["A", "B"], "section_idx": 2, "chunk_idx": 3})]
    replace_page(engine, FakeEmbeddings(), docs, new_ids=["1:0:0"], stale_ids=[], table="scratch")

    _, params = engine.statements[0]
    assert params["page_id"] == "1" and params["version"] == 1 and params["title"] == "T"
    extra = _json.loads(params["extra"])
    assert extra == {"heading_path": ["A", "B"], "section_idx": 2, "chunk_idx": 3}
    assert "page_id" not in extra and "title" not in extra


def test_replace_page_an_absent_metadata_column_is_sql_null_not_a_bound_param():
    """Matches the library: a metadata column not present on a Document's metadata is written as
    the literal SQL `null`, not a missing/None bound parameter."""
    from rag_store import replace_page

    engine = FakeTxnEngine()
    docs = [Doc("t", {"page_id": "1"})]  # space_id, version, url, title all absent
    replace_page(engine, FakeEmbeddings(), docs, new_ids=["1:0:0"], stale_ids=[], table="scratch")

    insert_sql, params = engine.statements[0]
    assert insert_sql.count(", null") == 4  # space_id, version, url, title
    assert "space_id" not in params and "version" not in params


def test_delete_pages_runs_the_batch_delete_in_one_transaction():
    from rag_store import delete_pages

    engine = FakeTxnEngine()
    delete_pages(engine, ["1:0:0", "1:0:1"], table="scratch")

    assert engine.begin_calls == 1
    assert len(engine.statements) == 1
    sql, params = engine.statements[0]
    assert "DELETE FROM" in sql and params["ids"] == ["1:0:0", "1:0:1"]


def test_delete_pages_with_no_ids_opens_no_transaction():
    from rag_store import delete_pages

    engine = FakeTxnEngine()
    delete_pages(engine, [], table="scratch")

    assert engine.begin_calls == 0


def test_replace_page_deliberate_break_two_separate_calls_use_two_transactions_not_one():
    """Deliberately reintroduces the OLD, non-atomic shape (an insert-only call, then a
    delete-only call, each its own begin()) to prove the "one begin()" gate test above would
    actually have caught it: if replace_page() were ever split back into two calls like this (e.g.
    a future refactor "simplifies" it back to calling store.add_documents() then store.delete()),
    begin_calls would go from 1 to 2, and the len(engine.statements) assertions above would need
    the statements split across two transactions instead of one -- exactly the crash window
    replace_page() exists to remove."""
    from rag_store import delete_pages, replace_page

    engine = FakeTxnEngine()
    docs = [Doc("t", {"page_id": "1", "space_id": "9", "version": 1, "url": "u", "title": "T"})]
    replace_page(engine, FakeEmbeddings(), docs, new_ids=["1:0:0"], stale_ids=[], table="scratch")  # 1st txn: insert
    delete_pages(engine, ["1:0:1"], table="scratch")  # 2nd txn: delete, called separately like the old code did

    assert engine.begin_calls == 2  # the crash window this whole unit closes, reproduced on purpose


# --- _pgvector_supports_iterative_scan: version parsing, and failing OPEN on a broken connection ---


class FakeVersionConn:
    def __init__(self, version):
        self.version = version

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, *a, **k):
        return FakeResult(self.version)


class FakeVersionEngine:
    def __init__(self, version):
        self.version = version
        self.disposed = False

    def connect(self):
        return FakeVersionConn(self.version)

    def dispose(self):
        self.disposed = True


@pytest.mark.parametrize("version,expected", [
    (None, False),      # no pgvector extension row at all
    ("0.7.4", False),   # below 0.8: hnsw.iterative_scan does not exist yet
    ("0.8.0", True),    # exactly the version that added it
    ("0.8.6", True),    # confirmed locally
])
def test_pgvector_supports_iterative_scan_reads_the_real_extversion(monkeypatch, version, expected):
    import rag_store

    monkeypatch.setattr(rag_store, "_engine", lambda dsn: FakeVersionEngine(version))
    assert rag_store._pgvector_supports_iterative_scan("sqlite://ignored") is expected


def test_pgvector_supports_iterative_scan_fails_open_on_db_unavailable(monkeypatch):
    """Review fix: before this, a Postgres that is down made this probe raise DbUnavailable (a
    RuntimeError). open_store() called this unguarded, so retrieve's main() -- which only catches
    (OSError, ValueError) -- would crash with an uncaught traceback and exit 1 instead of its old,
    clean exit 2 (the same outage used to surface only later, as a plain OSError, from
    PGVectorStore.create_sync's own connection attempt). The probe must fail OPEN (return False,
    never raise) so open_store() falls through to that same real connection attempt, which still
    fails the OLD way right after."""
    import rag_store
    from sqlalchemy.exc import OperationalError

    class DeadEngine:
        def connect(self):
            raise OperationalError("SELECT 1", {}, Exception("connection refused"))

        def dispose(self):
            pass

    monkeypatch.setattr(rag_store, "_engine", lambda dsn: DeadEngine())

    assert rag_store._pgvector_supports_iterative_scan("sqlite://ignored") is False  # never raises


def test_pgvector_supports_iterative_scan_fails_open_on_a_bare_oserror(monkeypatch):
    """Same as above, for the OSError case _guard also classifies as DbUnavailable (host
    unreachable, before SQLAlchemy even sees it)."""
    import rag_store

    class UnreachableEngine:
        def connect(self):
            raise OSError("host unreachable")

        def dispose(self):
            pass

    monkeypatch.setattr(rag_store, "_engine", lambda dsn: UnreachableEngine())

    assert rag_store._pgvector_supports_iterative_scan("sqlite://ignored") is False


def test_pgvector_supports_iterative_scan_still_raises_a_real_bug_as_itself(monkeypatch):
    """Only DbUnavailable and OSError are swallowed; a genuine bug (bad SQL, wrong column) must
    still surface as itself, exactly like the rest of this module's `_guard`-wrapped functions."""
    import rag_store

    class BrokenEngine:
        def connect(self):
            raise ValueError("not a connection problem")

        def dispose(self):
            pass

    monkeypatch.setattr(rag_store, "_engine", lambda dsn: BrokenEngine())

    with pytest.raises(ValueError):
        rag_store._pgvector_supports_iterative_scan("sqlite://ignored")


# --- open_store: connect_args only carries the setting when the version check actually passed ----


class FakePGVectorStore:
    """Stands in for langchain_postgres.PGVectorStore so open_store's own decision (whether to pass
    server_settings through to PGEngine.from_connection_string) can be checked without a real
    Postgres or a real model download."""


    @classmethod
    def create_sync(cls, engine, embeddings, table, **kwargs):
        return object()  # only open_store's own decision matters here, not the returned store


def test_open_store_connect_args_reflect_the_version_check_both_ways(monkeypatch):
    """One test, both branches: capture the exact kwargs open_store hands to
    PGEngine.from_connection_string, for a version check that passes and one that fails (which also
    covers the fail-open path from the probe test above: "the probe itself failed" and "the version
    is really too old" must both mean no server_settings, indistinguishably, which is the point)."""
    import rag_store
    import langchain_postgres

    calls = []

    class RecordingFakeEngine:
        def __init__(self, dsn, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(langchain_postgres.PGEngine, "from_connection_string", RecordingFakeEngine)
    monkeypatch.setattr(langchain_postgres.PGVectorStore, "create_sync", FakePGVectorStore.create_sync)

    monkeypatch.setattr(rag_store, "_pgvector_supports_iterative_scan", lambda dsn: True)
    rag_store.open_store("sqlite://ignored", object(), writer=False)
    assert calls[-1]["connect_args"] == {"server_settings": {"hnsw.iterative_scan": "relaxed_order"}}

    monkeypatch.setattr(rag_store, "_pgvector_supports_iterative_scan", lambda dsn: False)
    rag_store.open_store("sqlite://ignored", object(), writer=False)
    assert calls[-1]["connect_args"] == {}
