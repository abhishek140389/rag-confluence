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
