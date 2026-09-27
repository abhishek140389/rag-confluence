"""The pgvector table in one place: embed writes it, retrieve reads it, so the name, columns and
embedding model cannot drift apart. Heavy imports stay inside functions so importing the
constants is cheap.

Not in the root uv workspace: sentence-transformers makes langchain_text_splitters slow to import
and would slow every other service's tests. Services that use it are standalone uv projects."""
from collections.abc import Callable

MODEL = "BAAI/bge-small-en-v1.5"  # 384 dims, reads at most 512 tokens
TABLE = "chunks"
DEFAULT_DSN = "postgresql+asyncpg://rag:rag@localhost:5432/rag"  # local docker-compose database
METADATA_JSON_COLUMN = "langchain_metadata"  # holds chunk_id, heading_path, section_idx, chunk_idx
ID_COLUMN = "chunk_id"  # TEXT, the library default is UUID; ours are "page:section:index"
CONTENT_COLUMN = "content"
TSV_COLUMN = "content_tsv"  # keyword vector the library adds next to the text
# Columns filterable in SQL (space filter now, permissions later). Everything else, including
# heading_path, goes into the store's JSON metadata column.
COLUMNS = (("page_id", "TEXT"), ("space_id", "TEXT"), ("version", "INTEGER"), ("url", "TEXT"), ("title", "TEXT"))


def make_embeddings(model_name: str = MODEL):
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=model_name, encode_kwargs={"normalize_embeddings": True})


class DbUnavailable(RuntimeError):
    """Postgres itself is the problem (connection refused, timed out, gone away), not a data or
    schema problem. embed maps this to stage_report result `db_unavailable` and does not delete
    anything: a reconcile that cannot see the real table state must not act on a guess."""


def _guard(fn: Callable[[], object]) -> object:
    """Run fn(), turning a DB-API connection failure into DbUnavailable. A bad query (wrong SQL,
    wrong table, wrong types) is a bug and must still raise as itself: only OperationalError and
    InterfaceError (SQLAlchemy's own names for "the connection itself is the problem": refused,
    timed out, gone away, admin-killed) and an outright OSError (host unreachable, before
    SQLAlchemy ever sees it) count as `DbUnavailable`. ProgrammingError (bad SQL, undefined table
    or column) is deliberately NOT caught here: an `UndefinedTable` is a schema bug, not "Postgres
    is down", and must not be reported as db_unavailable."""
    from sqlalchemy.exc import InterfaceError, OperationalError

    try:
        return fn()
    except (OperationalError, InterfaceError) as e:
        raise DbUnavailable(type(e.orig).__name__ if e.orig else type(e).__name__) from e
    except OSError as e:
        raise DbUnavailable(type(e).__name__) from e


def _engine(dsn: str):
    from sqlalchemy import create_engine

    return create_engine(dsn.replace("+asyncpg", "+psycopg"), hide_parameters=True)


UNDEFINED_TABLE = "42P01"  # Postgres SQLSTATE: the specific "this relation does not exist" error


def table_exists(dsn_or_engine, table: str = TABLE) -> bool:
    """True if `table` exists right now. Cheap: no rows read. Only the specific SQLSTATE for "this
    relation does not exist" (UNDEFINED_TABLE, 42P01) is treated as "missing", decided the same way
    `_already_exists` decides "already exists": by the driver's own SQLSTATE, never by exception
    class alone. Anything else (a permission error, a transient connection drop mid-query, a
    statement timeout) is NOT the table being missing and must not be reported as such: a
    connection-layer failure still reaches _guard (via `engine.connect()`, or by not matching
    UNDEFINED_TABLE and re-raising below) and comes out as DbUnavailable; any other bug raises as
    itself. `table` exists so a test can point this at a private scratch table instead of the real
    one."""
    from sqlalchemy import text
    from sqlalchemy.exc import ProgrammingError

    own = isinstance(dsn_or_engine, str)
    engine = _engine(dsn_or_engine) if own else dsn_or_engine

    def _check():
        with engine.connect() as conn:  # a real connection failure here still reaches _guard, below
            try:
                conn.execute(text(f'SELECT 1 FROM "{table}" LIMIT 1'))
                return True
            except ProgrammingError as e:
                if getattr(e.orig, "sqlstate", None) == UNDEFINED_TABLE:
                    return False
                raise  # a real bug (bad SQL, wrong column, permission) must still raise as itself

    try:
        return _guard(_check)
    finally:
        if own:
            engine.dispose()


def list_chunk_ids(dsn_or_engine, table: str = TABLE) -> set[str]:
    """Every id currently in `table` (default the real store table), read directly from Postgres
    (bypasses the manifest). embed's `--verify` uses this to catch what the manifest cannot see on
    its own: rows left by a crash, rows of a page the manifest forgot (a lost manifest file), or a
    page whose manifest entry says fresh while its rows are actually gone. Accepts a dsn string (a
    throwaway engine is opened and disposed for the call) or an existing SQLAlchemy Engine (tests
    use a plain in-process one, e.g. sqlite, so this needs no real Postgres to exercise). `table`
    exists so a test can point this at a private scratch table instead of the real one.

    A table that does not exist at all (the database was reset, or `table` was dropped outside
    embed) is not an error here: it has no ids, so this returns an empty set rather than raising.
    This matters for --verify: with the table gone but the manifest recording real ids, "expected
    ids minus what is actually in the store" is then the whole manifest, which forces a rebuild
    instead of reporting `db_unavailable` (or, before this fix, an unhandled ProgrammingError) for
    what is really just a stale manifest next to a fresh database."""
    from sqlalchemy import text

    own = isinstance(dsn_or_engine, str)
    engine = _engine(dsn_or_engine) if own else dsn_or_engine

    def _select():
        if not table_exists(engine, table):
            return set()
        with engine.connect() as conn:
            return {row[0] for row in conn.execute(text(f'SELECT "{ID_COLUMN}" FROM "{table}"')).all()}

    try:
        return _guard(_select)
    finally:
        if own:
            engine.dispose()


def drop_table(dsn: str, table: str = TABLE) -> None:
    """DROP TABLE IF EXISTS `table` (default the real store table), for embed
    `--rebuild --yes-drop-table` only: the next `open_store(writer=True)` recreates it empty, so
    every page is re-embedded. Deletes every vector in that table; callers must have already
    confirmed this with the human-gated flag. `table` exists so a test can point this at a private
    scratch table instead of the real one."""
    from sqlalchemy import text

    engine = _engine(dsn)

    def _drop():
        with engine.begin() as conn:
            conn.execute(text(f'DROP TABLE IF EXISTS "{table}"'))

    try:
        _guard(_drop)
    finally:
        engine.dispose()


ADVISORY_LOCK_KEY = 0x72616765  # arbitrary constant, unique to embed's advisory lock ("rage" in hex)


class AdvisoryLock:
    """Holds a session-level Postgres advisory lock while the wrapped connection stays open. Use as
    a context manager, or call release(). Postgres also drops the lock itself if the connection
    dies, so a crashed embed run does not wedge the next one forever."""

    def __init__(self, engine, conn):
        self._engine, self._conn = engine, conn

    def release(self) -> None:
        self._conn.close()
        self._engine.dispose()

    def __enter__(self) -> "AdvisoryLock":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


def try_advisory_lock(dsn: str, key: int = ADVISORY_LOCK_KEY) -> AdvisoryLock | None:
    """None if another embed run already holds the lock (the caller should fail cleanly rather than
    write); otherwise an AdvisoryLock the caller must release when done."""
    from sqlalchemy import text

    def _open():
        engine = _engine(dsn)
        conn = engine.connect()
        got = conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": key}).scalar()
        if not got:
            conn.close()
            engine.dispose()
            return None
        # SQLAlchemy 2's autobegin started an implicit transaction for that SELECT; left open, the
        # connection sits "idle in transaction" for the whole embed run, and a server or pooler
        # timeout on that state could silently drop it (and the lock with it). A session-level
        # advisory lock survives commit, so this ends the transaction without releasing the lock.
        conn.commit()
        return AdvisoryLock(engine, conn)

    return _guard(_open)


DUPLICATE_OBJECT = {"42P07", "42710", "42P06"}  # Postgres SQLSTATE: relation, object, schema already exists


def _already_exists(error: BaseException | None) -> bool:
    """True only for Postgres "already exists" errors, decided by the SQLSTATE code found anywhere in
    the exception chain (SQLAlchemy wraps the driver error in .orig), never by matching message text."""
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if getattr(error, "sqlstate", None) in DUPLICATE_OBJECT:
            return True
        error = getattr(error, "orig", None) or error.__cause__
    return False


def _create(fn: Callable[[], None]) -> bool:
    """Run a CREATE call. False if the object already exists, so every start can retry:
    a run that died after creating the table still gets its indexes next time."""
    try:
        fn()
        return True
    except Exception as e:
        if not _already_exists(e):
            raise
        return False


def open_store(dsn: str, embeddings, *, writer: bool = False):
    """Returns (store, created). writer=True is for embed: creates the table and both indexes
    (HNSW cosine, GIN keyword) if missing, and fills the keyword column on insert. created=True
    means the table is new and empty. writer=False is for readers: a plain vector store with no
    hybrid config (the library's hybrid search keeps the first question in a shared config object,
    so retrieve does its own keyword search)."""
    from langchain_postgres import Column, PGEngine, PGVectorStore
    from langchain_postgres.v2.hybrid_search_config import HybridSearchConfig, reciprocal_rank_fusion
    from langchain_postgres.v2.indexes import HNSWIndex

    # hide_parameters=True: on a SQL error, SQLAlchemy's exception text otherwise includes the bound
    # parameters, which for embed's INSERT is the actual chunk text (and vector) being written.
    engine = PGEngine.from_connection_string(dsn, hide_parameters=True)
    hybrid = HybridSearchConfig(fusion_function=reciprocal_rank_fusion) if writer else None
    created = False
    if writer:
        created = _create(lambda: engine.init_vectorstore_table(
            TABLE, len(embeddings.embed_query("dimension probe")),
            id_column=Column(ID_COLUMN, "TEXT", nullable=False),
            metadata_columns=[Column(n, t) for n, t in COLUMNS], hybrid_search_config=hybrid,
        ))
    store = PGVectorStore.create_sync(
        engine, embeddings, TABLE, id_column=ID_COLUMN, metadata_columns=[n for n, _ in COLUMNS],
        hybrid_search_config=hybrid,
    )
    if writer:
        _create(lambda: store.apply_vector_index(HNSWIndex()))
        _create(store.apply_hybrid_search_index)  # GIN index on the keyword column
    return store, created
