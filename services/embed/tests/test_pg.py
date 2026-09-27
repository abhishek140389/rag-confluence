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
