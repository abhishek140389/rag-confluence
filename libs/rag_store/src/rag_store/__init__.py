"""The pgvector table in one place: embed writes it, retrieve reads it, so the name, columns and
embedding model cannot drift apart. Heavy imports stay inside functions so importing the
constants is cheap.

Not in the root uv workspace: sentence-transformers makes langchain_text_splitters slow to import
and would slow every other service's tests. Services that use it are standalone uv projects."""
import json
import logging
from collections.abc import Callable

log = logging.getLogger("rag_store")

MODEL = "BAAI/bge-small-en-v1.5"  # 384 dims, reads at most 512 tokens
TABLE = "chunks"
DEFAULT_DSN = "postgresql+asyncpg://rag:rag@localhost:5432/rag"  # local docker-compose database
METADATA_JSON_COLUMN = "langchain_metadata"  # holds chunk_id, heading_path, section_idx, chunk_idx
ID_COLUMN = "chunk_id"  # TEXT, the library default is UUID; ours are "page:section:index"
CONTENT_COLUMN = "content"
EMBEDDING_COLUMN = "embedding"  # the library's own default name, never overridden by open_store
TSV_COLUMN = "content_tsv"  # keyword vector the library adds next to the text
TSV_LANG = "pg_catalog.english"  # HybridSearchConfig's own default tsv_lang, reproduced exactly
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


def _split_metadata(metadata: dict) -> tuple[dict, dict]:
    """One Document's metadata split into (values for COLUMNS present in it, everything else, for
    the JSON metadata column). Mirrors PGVectorStore.aadd_embeddings' own split exactly, so a raw
    INSERT built from this matches what the library itself would have written."""
    cols = {name: metadata[name] for name, _ in COLUMNS if name in metadata}
    extra = {k: v for k, v in metadata.items() if k not in cols}
    return cols, extra


def replace_page(dsn_or_engine, embeddings, docs: list, new_ids: list[str], stale_ids: list[str],
                  *, table: str = TABLE) -> None:
    """Writes one page's new chunks and removes its stale ones in a SINGLE transaction.

    Why this exists: the two-call sequence it replaces (`store.add_documents(docs, ids=new_ids)`
    then `store.delete(ids=stale_ids)`, each opening and committing its own connection) has a window
    between the two calls. A crash, a killed process or a lost connection in that window can leave
    a page with both its old and its new chunks live in the store at once (a reader searching in
    between could get one old chunk plus one new chunk of the same page, which is not what any
    single version of the page ever said), or leave a delete undone indefinitely. One transaction
    removes that window: either both halves land, or neither does, and embed's own dirty-marker
    manifest (unchanged by this) still recovers a run that dies before the commit.

    Reproduces PGVectorStore.aadd_embeddings' own INSERT exactly (same columns, same
    `to_tsvector('pg_catalog.english', content)` expression for `content_tsv`, same
    `ON CONFLICT (chunk_id) DO UPDATE` upsert), because the library's own add_documents()/delete()
    do not compose into one transaction (each opens and commits its own connection internally) and
    so cannot be reused here; this writes the same rows the library would have, by hand, inside one
    `engine.begin()`. `embeddings` is any LangChain Embeddings (the same one open_store's writer
    store already holds). `docs` are Documents (page_content + the metadata dict embed already
    builds via to_document()), positionally matched to `new_ids`. `table` exists so a test can point
    this at a private scratch table instead of the real one.

    Either half may be empty (a page that lost all its chunks has no `docs`/`new_ids`; a page with
    nothing stale to remove has no `stale_ids`): each runs only if it has something to do, but always
    inside the same transaction as the other, so a no-op call opens no transaction at all.
    """
    from sqlalchemy import text

    if not docs and not stale_ids:
        return
    own = isinstance(dsn_or_engine, str)
    engine = _engine(dsn_or_engine) if own else dsn_or_engine
    vectors = embeddings.embed_documents([d.page_content for d in docs]) if docs else []

    def _write() -> None:
        with engine.begin() as conn:  # ONE transaction: the whole point of this function
            for doc, chunk_id, vector in zip(docs, new_ids, vectors):
                cols, extra = _split_metadata(doc.metadata)
                insert = f'INSERT INTO "{table}"("{ID_COLUMN}", "{CONTENT_COLUMN}", "{EMBEDDING_COLUMN}", "{TSV_COLUMN}"'
                values_sql = (
                    "VALUES (:id, :content, :embedding, "
                    f"to_tsvector('{TSV_LANG}', :tsv_content)"
                )
                values = {
                    "id": chunk_id, "content": doc.page_content,
                    "embedding": str([float(x) for x in vector]),
                    "tsv_content": doc.page_content,
                }
                for name, _ in COLUMNS:
                    insert += f', "{name}"'
                    if name in cols:
                        values_sql += f", :{name}"
                        values[name] = cols[name]
                    else:
                        values_sql += ", null"  # matches the library: an absent metadata column is SQL null
                insert += f', "{METADATA_JSON_COLUMN}")'
                values_sql += ", :extra)"
                values["extra"] = json.dumps(extra)
                upsert = (
                    f' ON CONFLICT ("{ID_COLUMN}") DO UPDATE SET "{CONTENT_COLUMN}" = EXCLUDED."{CONTENT_COLUMN}", '
                    f'"{EMBEDDING_COLUMN}" = EXCLUDED."{EMBEDDING_COLUMN}", "{TSV_COLUMN}" = EXCLUDED."{TSV_COLUMN}", '
                    f'"{METADATA_JSON_COLUMN}" = EXCLUDED."{METADATA_JSON_COLUMN}"'
                )
                for name, _ in COLUMNS:
                    upsert += f', "{name}" = EXCLUDED."{name}"'
                conn.execute(text(insert + values_sql + upsert + ";"), values)
            if stale_ids:
                conn.execute(
                    text(f'DELETE FROM "{table}" WHERE "{ID_COLUMN}" = ANY(:ids)'), {"ids": list(stale_ids)}
                )

    try:
        _guard(_write)
    finally:
        if own:
            engine.dispose()


def delete_pages(dsn_or_engine, ids, *, table: str = TABLE) -> None:
    """Deletes a batch of chunk ids in one transaction: used for embed's gone-pages pass and its
    `--verify` orphan-cleanup pass, both of which used to call `store.delete(ids=...)` (its own,
    separate connection and transaction, outside embed's own crash bookkeeping). A single
    `DELETE ... WHERE id = ANY(:ids)` is already one statement, so this mostly matches
    `replace_page`'s shape (and the same gate test can assert the same "one begin()" property of
    both). A no-op (empty `ids`) runs no SQL at all, opens no transaction. `table` exists so a test
    can point this at a private scratch table instead of the real one."""
    from sqlalchemy import text

    if not ids:
        return
    own = isinstance(dsn_or_engine, str)
    engine = _engine(dsn_or_engine) if own else dsn_or_engine

    def _delete() -> None:
        with engine.begin() as conn:
            conn.execute(text(f'DELETE FROM "{table}" WHERE "{ID_COLUMN}" = ANY(:ids)'), {"ids": list(ids)})

    try:
        _guard(_delete)
    finally:
        if own:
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


MIN_ITERATIVE_SCAN_VERSION = (0, 8)  # pgvector added hnsw.iterative_scan in 0.8.0


def _pgvector_supports_iterative_scan(dsn: str) -> bool:
    """True if the pgvector extension installed in this database is >= 0.8. Checked once, with its
    own throwaway connection, before deciding whether it is safe to ask every later connection for
    `hnsw.iterative_scan`: an unknown GUC in a connection's startup parameters is a hard connect-time
    error (the connection never completes), not something a query could catch and skip, so this must
    be known in advance rather than discovered by a failed connection.

    Fails OPEN (returns False) on a connection failure, rather than raising DbUnavailable: before
    this probe existed, a Postgres that is down surfaced from open_store() only when
    PGVectorStore.create_sync's own connection attempt failed (an OSError, e.g.
    ConnectionRefusedError). retrieve's main() catches exactly (OSError, ValueError) and exits 2
    with a clean message; DbUnavailable is a RuntimeError, not an OSError, so letting it escape from
    here would turn that clean exit 2 into an uncaught traceback and exit 1. Returning False instead
    means open_store() just skips the setting and falls straight into the same real connection
    attempt PGVectorStore.create_sync always made, which still fails the OLD way immediately after
    (nothing here masks a real outage; it only refuses to be the FIRST thing to raise about it)."""
    from sqlalchemy import text

    engine = _engine(dsn)

    def _check() -> bool:
        with engine.connect() as conn:
            version = conn.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ).scalar()
        if not version:
            return False
        major, minor = (int(p) for p in version.split(".")[:2])
        return (major, minor) >= MIN_ITERATIVE_SCAN_VERSION

    try:
        return _guard(_check)
    except (DbUnavailable, OSError) as e:
        log.warning("rag_store.iterative_scan_probe_failed error=%s: assuming unsupported, "
                    "the real connection below will surface this the usual way", type(e).__name__)
        return False
    finally:
        engine.dispose()


def open_store(dsn: str, embeddings, *, writer: bool = False):
    """Returns (store, created). writer=True is for embed: creates the table and both indexes
    (HNSW cosine, GIN keyword) if missing, and fills the keyword column on insert. created=True
    means the table is new and empty. writer=False is for readers: a plain vector store with no
    hybrid config (the library's hybrid search keeps the first question in a shared config object,
    so retrieve does its own keyword search).

    Every connection this engine opens (writer or reader) also asks Postgres for
    `hnsw.iterative_scan = relaxed_order`, when the installed pgvector supports it (>= 0.8, confirmed
    0.8.6 locally). Without it, HNSW's approximate search can silently return fewer than k rows once
    a filter (retrieve's ACL `page_id IN (...)`) is selective enough that the default `ef_search`
    graph walk exhausts its candidate list before finding k matches: the filter is applied AFTER the
    graph search finds candidates, not before, so a narrow filter can starve it. `relaxed_order`
    keeps searching (at some latency cost) until it either finds k matching rows or exhausts the
    index, which is the correct trade for correctness-sensitive ACL filtering.

    This is set per-connection (via the driver's own connect-time startup parameters, `server_settings`
    for asyncpg), not with `ALTER DATABASE ... SET`: that would apply database-wide with no per-query
    cost, but it requires being the database owner (or superuser), and the `rag` role a real
    deployment runs as is not guaranteed to be either (verified against the local docker-compose
    database: a role with only CONNECT can `SET hnsw.iterative_scan` for its own session, but gets
    "must be owner of database" on `ALTER DATABASE ... SET`). A per-connection setting works
    identically for any role and costs nothing extra beyond the one-time version check here."""
    from langchain_postgres import Column, PGEngine, PGVectorStore
    from langchain_postgres.v2.hybrid_search_config import HybridSearchConfig, reciprocal_rank_fusion
    from langchain_postgres.v2.indexes import HNSWIndex

    connect_args = {}
    if _pgvector_supports_iterative_scan(dsn):
        connect_args = {"server_settings": {"hnsw.iterative_scan": "relaxed_order"}}

    # hide_parameters=True: on a SQL error, SQLAlchemy's exception text otherwise includes the bound
    # parameters, which for embed's INSERT is the actual chunk text (and vector) being written.
    engine = PGEngine.from_connection_string(dsn, hide_parameters=True, connect_args=connect_args)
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
