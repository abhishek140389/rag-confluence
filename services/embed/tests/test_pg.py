"""Needs a real Postgres: opt-in only (`uv run pytest -m pg`; the default suite excludes `pg` via
`addopts` in pyproject.toml). Also skips cleanly here if no DATABASE_URL is configured, so running
this file by name without a database never fails noisily, it just skips.

CAUTION: do not point DATABASE_URL at the live stack's database when running `-m pg`. The table
test below drops a table by name; it uses a private scratch table (never the real `rag_store.TABLE`
constant, "chunks") specifically so this file cannot touch the live index even if it is
accidentally run against the real DATABASE_URL, but a disposable local Postgres (the compose
service, or a throwaway database) is still the intended target.

Start a disposable database first: `docker compose -f infra/docker-compose.yml up -d` (repo root),
then e.g. `DATABASE_URL=postgresql+asyncpg://rag:rag@localhost:5432/rag uv run pytest -m pg`."""
import os

import pytest

from rag_store import TABLE

DSN = os.environ.get("DATABASE_URL")
SCRATCH_TABLE = "embed_pg_test_scratch"  # never TABLE ("chunks"): must not be able to touch the real table

pytestmark = [pytest.mark.pg, pytest.mark.skipif(not DSN, reason="DATABASE_URL not set: no Postgres to test against")]


def test_a_second_run_cannot_take_the_advisory_lock_while_the_first_holds_it():
    from rag_store import try_advisory_lock

    key = 0x1E56ED  # a key private to this test, so it never collides with a live embed run's lock
    first = try_advisory_lock(DSN, key=key)
    assert first is not None
    try:
        assert try_advisory_lock(DSN, key=key) is None  # a second run must fail cleanly, not corrupt data
    finally:
        first.release()
    # released: a later run can take it again
    third = try_advisory_lock(DSN, key=key)
    assert third is not None
    third.release()


def test_list_chunk_ids_and_drop_table_round_trip_against_a_scratch_table():
    """Uses SCRATCH_TABLE throughout, never TABLE ("chunks"): this must be safe to run even if
    DATABASE_URL is accidentally pointed at the live stack's database."""
    assert SCRATCH_TABLE != TABLE and SCRATCH_TABLE != "chunks"  # guard against a future edit reintroducing the real name

    from sqlalchemy import create_engine, text

    from rag_store import ID_COLUMN, drop_table, list_chunk_ids

    engine = create_engine(DSN.replace("+asyncpg", "+psycopg"))
    try:
        drop_table(DSN, table=SCRATCH_TABLE)
        with engine.begin() as conn:
            conn.execute(text(f'CREATE TABLE "{SCRATCH_TABLE}" ("{ID_COLUMN}" TEXT)'))
            conn.execute(text(f'INSERT INTO "{SCRATCH_TABLE}" VALUES (:i)'), {"i": "1:0:0"})
        assert list_chunk_ids(DSN, table=SCRATCH_TABLE) == {"1:0:0"}
        drop_table(DSN, table=SCRATCH_TABLE)
        with engine.connect() as conn:
            assert conn.execute(
                text("SELECT to_regclass(:t)"), {"t": SCRATCH_TABLE}
            ).scalar() is None  # dropped
    finally:
        engine.dispose()


# --- U7: replace_page / delete_pages against real Postgres --------------------------------------
#
# All three tests below use their own scratch table (never SCRATCH_TABLE/TABLE from the tests
# above, and never "chunks"), built by hand with the exact column set init_vectorstore_table()
# creates (rag_store.open_store's writer path), so this stays safe even if DATABASE_URL is
# accidentally pointed at the live stack's database.

REPLACE_SCRATCH_TABLE = "embed_pg_test_replace_scratch"


class _FakeEmbeddings:
    """No model, no network: one deterministic unit vector per text, derived from its own hash so
    two different texts get two different (but repeatable) vectors."""

    def __init__(self, dim=4):
        self.dim = dim

    def embed_documents(self, texts):
        return [self._one(t) for t in texts]

    def _one(self, text):
        import hashlib
        import math

        seed = int(hashlib.sha256(text.encode()).hexdigest(), 16)
        xs = []
        for i in range(self.dim):
            seed, x = divmod(seed, 1_000_003)
            xs.append((x / 1_000_003) - 0.5)
        norm = math.sqrt(sum(x * x for x in xs)) or 1.0
        return [x / norm for x in xs]


def _create_replace_scratch_table(engine, table, dim):
    from sqlalchemy import text

    from rag_store import COLUMNS, CONTENT_COLUMN, EMBEDDING_COLUMN, ID_COLUMN, METADATA_JSON_COLUMN, TSV_COLUMN

    cols_sql = ",\n".join(f'"{name}" {sqltype}' for name, sqltype in COLUMNS)
    with engine.begin() as conn:
        conn.execute(text(f'DROP TABLE IF EXISTS "{table}"'))
        conn.execute(text(
            f'CREATE TABLE "{table}"(\n'
            f'  "{ID_COLUMN}" TEXT PRIMARY KEY,\n'
            f'  "{CONTENT_COLUMN}" TEXT NOT NULL,\n'
            f'  "{EMBEDDING_COLUMN}" vector({dim}) NOT NULL,\n'
            f'  "{TSV_COLUMN}" TSVECTOR NOT NULL,\n'
            f'  {cols_sql},\n'
            f'  "{METADATA_JSON_COLUMN}" JSON\n'
            f");"
        ))


@pytest.fixture
def replace_scratch_engine():
    from sqlalchemy import create_engine

    engine = create_engine(DSN.replace("+asyncpg", "+psycopg"))
    _create_replace_scratch_table(engine, REPLACE_SCRATCH_TABLE, dim=4)
    try:
        yield engine
    finally:
        with engine.begin() as conn:
            from sqlalchemy import text

            conn.execute(text(f'DROP TABLE IF EXISTS "{REPLACE_SCRATCH_TABLE}"'))
        engine.dispose()


def _doc(text_, page_id="1"):
    from langchain_core.documents import Document

    return Document(page_content=text_, metadata={"page_id": page_id, "space_id": "9", "version": 1,
                                                    "url": "http://x", "title": "T"})


def test_content_tsv_matches_the_to_tsvector_expression_exactly(replace_scratch_engine):
    """content_tsv, written by replace_page's own INSERT, must equal what a plain
    `to_tsvector('pg_catalog.english', content)` over the same row's content produces (the exact
    expression PGVectorStore's own add_documents() uses) -- if this ever drifts, keyword search
    against rows replace_page wrote would silently stop matching the way it does for rows the
    library's own add_documents() wrote."""
    from sqlalchemy import text

    from rag_store import replace_page

    replace_page(DSN, _FakeEmbeddings(), [_doc("hello world, searchable text")], new_ids=["1:0:0"],
                 stale_ids=[], table=REPLACE_SCRATCH_TABLE)

    with replace_scratch_engine.connect() as conn:
        matches = conn.execute(
            text(f'SELECT "content_tsv" = to_tsvector(\'pg_catalog.english\', "content") '
                 f'FROM "{REPLACE_SCRATCH_TABLE}" WHERE "chunk_id" = :id'),
            {"id": "1:0:0"},
        ).scalar()
    assert matches is True


def test_a_reader_polling_during_100_replaces_never_sees_old_and_new_chunks_of_one_page_at_once(replace_scratch_engine):
    """The property replace_page exists for: a page's chunk_id changes every "edit" here (like a
    real edit that changes chunk_ids), and the previous chunk_id must be gone in the exact same
    instant the new one appears, from any other connection's point of view. A reader thread polls
    throughout and records every distinct chunk_id set it ever observed for page "1"; if it EVER
    sees more than one (an old AND a new one together), the transaction boundary failed."""
    import threading

    from sqlalchemy import create_engine, text

    from rag_store import replace_page

    stop = threading.Event()
    violations = []

    def poll():
        reader = create_engine(DSN.replace("+asyncpg", "+psycopg"))
        try:
            with reader.connect() as conn:
                while not stop.is_set():
                    ids = {row[0] for row in conn.execute(
                        text(f'SELECT "chunk_id" FROM "{REPLACE_SCRATCH_TABLE}" WHERE "page_id" = :p'),
                        {"p": "1"},
                    ).all()}
                    if len(ids) > 1:
                        violations.append(ids)
        finally:
            reader.dispose()

    reader_thread = threading.Thread(target=poll)
    reader_thread.start()
    try:
        old_id = None
        for i in range(100):
            new_id = f"1:{i}:0"
            replace_page(DSN, _FakeEmbeddings(), [_doc(f"version {i}")], new_ids=[new_id],
                         stale_ids=[old_id] if old_id else [], table=REPLACE_SCRATCH_TABLE)
            old_id = new_id
    finally:
        stop.set()
        reader_thread.join(timeout=10)

    assert violations == []


def test_deliberate_break_two_separate_calls_let_a_reader_see_both_old_and_new_at_once(replace_scratch_engine):
    """Deliberately reverts to the OLD, non-atomic shape (an insert-only replace_page call, then a
    separate delete_pages call, exactly what store.add_documents()+store.delete() used to do) to
    prove the test above would actually have caught a real regression: with the write split into
    two transactions, a reader polling fast enough can catch the window where both the old and the
    new chunk_id are simultaneously visible. This is the one test in this unit expected to be
    flaky-by-design in the OTHER direction (it may occasionally not catch the window, since it is a
    real race), so it retries the whole 100-iteration loop up to 5 times and only fails if the old,
    unsafe code path never once shows the window it is supposed to have."""
    import threading

    from sqlalchemy import create_engine, text

    from rag_store import delete_pages, replace_page

    def one_attempt():
        stop = threading.Event()
        seen_both = threading.Event()

        def poll():
            reader = create_engine(DSN.replace("+asyncpg", "+psycopg"))
            try:
                with reader.connect() as conn:
                    while not stop.is_set():
                        ids = {row[0] for row in conn.execute(
                            text(f'SELECT "chunk_id" FROM "{REPLACE_SCRATCH_TABLE}" WHERE "page_id" = :p'),
                            {"p": "1"},
                        ).all()}
                        if len(ids) > 1:
                            seen_both.set()
            finally:
                reader.dispose()

        reader_thread = threading.Thread(target=poll)
        reader_thread.start()
        try:
            old_id = None
            for i in range(100):
                new_id = f"1:{i}:0"
                # THE OLD SHAPE, reproduced on purpose: add first, delete second, as two
                # transactions -- exactly what store.add_documents()+store.delete() did before
                # this unit.
                replace_page(DSN, _FakeEmbeddings(), [_doc(f"version {i}")], new_ids=[new_id],
                             stale_ids=[], table=REPLACE_SCRATCH_TABLE)
                if old_id:
                    delete_pages(DSN, [old_id], table=REPLACE_SCRATCH_TABLE)
                old_id = new_id
        finally:
            stop.set()
            reader_thread.join(timeout=10)
        return seen_both.is_set()

    assert any(one_attempt() for _ in range(5))


ITERATIVE_SCAN_TABLE = "embed_pg_test_iterative_scan"


def test_iterative_scan_relaxed_order_returns_the_full_k_a_selective_filter_would_otherwise_lose():
    """Reproduces the exact failure U7 fixes: a selective filter (here `page_id = 'target'`, 50
    rows out of 5050 -- standing in for retrieve's ACL `page_id IN (...)` filter over a small
    allowed set) combined with a small `hnsw.ef_search` makes the plain HNSW scan return FEWER than
    the requested k rows, because the filter is applied to the ef_search candidate list AFTER the
    graph search, not before. `hnsw.iterative_scan = relaxed_order` keeps searching until it finds k
    matches or exhausts the index. Unit-norm vectors (real embeddings are normalized, and
    HuggingFaceEmbeddings' encode_kwargs={"normalize_embeddings": True} in rag_store.make_embeddings
    matches this): random uniform (non-normalized) vectors did not reliably reproduce the effect
    when this test was built (all clustered in one octant); normalized Gaussian vectors did,
    consistently, at ef_search=1."""
    import math
    import random

    from sqlalchemy import create_engine, text

    engine = create_engine(DSN.replace("+asyncpg", "+psycopg"))

    def unit_vector(dim=64):
        xs = [random.gauss(0, 1) for _ in range(dim)]
        norm = math.sqrt(sum(x * x for x in xs)) or 1.0
        return "[" + ",".join(str(x / norm) for x in xs) + "]"

    try:
        with engine.begin() as conn:
            conn.execute(text(f'DROP TABLE IF EXISTS "{ITERATIVE_SCAN_TABLE}"'))
            conn.execute(text(f'CREATE TABLE "{ITERATIVE_SCAN_TABLE}" (id serial primary key, '
                               f'page_id text, v vector(64))'))
        with engine.connect() as conn:
            for _ in range(5000):
                conn.execute(text(f'INSERT INTO "{ITERATIVE_SCAN_TABLE}" (page_id, v) '
                                   f"VALUES ('other', CAST(:v AS vector(64)))"), {"v": unit_vector()})
            for _ in range(50):
                conn.execute(text(f'INSERT INTO "{ITERATIVE_SCAN_TABLE}" (page_id, v) '
                                   f"VALUES ('target', CAST(:v AS vector(64)))"), {"v": unit_vector()})
            conn.commit()
        with engine.begin() as conn:
            conn.execute(text(
                f'CREATE INDEX ON "{ITERATIVE_SCAN_TABLE}" USING hnsw (v vector_cosine_ops) '
                f"WITH (m = 16, ef_construction = 64)"
            ))
            conn.execute(text(f'ANALYZE "{ITERATIVE_SCAN_TABLE}"'))

        k = 5
        query = f"SELECT id FROM \"{ITERATIVE_SCAN_TABLE}\" WHERE page_id = 'target' ORDER BY v <=> :q LIMIT {k}"
        without, with_relaxed = [], []
        with engine.connect() as conn:
            conn.execute(text("SET hnsw.ef_search = 1"))
            for _ in range(5):
                q = unit_vector()
                conn.execute(text("SET hnsw.iterative_scan = off"))
                without.append(len(conn.execute(text(query), {"q": q}).all()))
                conn.execute(text("SET hnsw.iterative_scan = relaxed_order"))
                with_relaxed.append(len(conn.execute(text(query), {"q": q}).all()))

        assert with_relaxed == [k] * 5  # relaxed_order always returns the full k requested
        assert without != with_relaxed  # proves the setting is necessary: plain HNSW under-returns here
    finally:
        with engine.begin() as conn:
            conn.execute(text(f'DROP TABLE IF EXISTS "{ITERATIVE_SCAN_TABLE}"'))
        engine.dispose()


def test_open_store_actually_wires_iterative_scan_on_its_own_connection():
    """Review fix: every other test of this setting either SETs it by hand (proving pgvector's own
    behaviour) or monkeypatches around open_store() (proving only our decision logic, offline).
    This one opens a store through the REAL open_store(dsn, ..., writer=False) -- against the real
    `chunks` table, read-only, no mutation, no real model needed since writer=False never calls
    embed_query -- and reads `hnsw.iterative_scan` back over that SAME store's own pooled
    connection, proving the wiring actually reaches a real connection."""
    from sqlalchemy import text

    from rag_store import open_store

    store, _created = open_store(DSN, _FakeEmbeddings(), writer=False)

    async def _show():
        async with store._engine._pool.connect() as conn:  # the PGEngine's own async pool
            result = await conn.execute(text("SHOW hnsw.iterative_scan"))
            return result.scalar()

    value = store._engine._run_as_sync(_show())
    assert value == "relaxed_order"
