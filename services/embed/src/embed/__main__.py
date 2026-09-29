"""chunks -> vector store. pgvector in production, any LangChain VectorStore in tests.

Incremental per page: a page is re-embedded only if its chunk file (or the model) changed.
A changed page is added first (the store upserts text, vector and metadata by chunk_id), then the
ids that disappeared are deleted, so a crash never leaves a page with no vectors. The manifest
marks the page dirty before it is touched, so an interrupted page is always redone.

CLI (stage_report.v1 exit codes, frozen): 0 ok; 1 failed (includes db_unavailable, and a poison
page: other pages still get embedded, but the run as a whole did not fully succeed); 2 usage or
config error. 3 (auth_failed) does not apply: embed never talks to Confluence, only to Postgres."""
import argparse
import hashlib
import json
import logging
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from rag_common import ValidationError, check, sweep_tmp, write_atomic
from rag_common.redact import redact
from rag_store import DEFAULT_DSN, MODEL, DbUnavailable
from rag_store import drop_table as _drop_table
from rag_store import list_chunk_ids as _list_chunk_ids
from rag_store import table_exists as _table_exists
from rag_store import try_advisory_lock as _try_advisory_lock

MAX_TOKENS = 512  # what MODEL reads; longer chunks are truncated by the model

# Exit codes shared by every stage CLI (contracts/stage_report.v1 description). embed never
# authenticates against Confluence, so it never returns 3.
EXIT = {"ok": 0, "failed": 1, "db_unavailable": 1, "config_error": 2}

log = logging.getLogger("embed")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class EmbedResult:
    pages_embedded: int = 0
    pages_skipped: int = 0
    pages_deleted: int = 0
    pages_failed: int = 0
    orphans_removed: int = 0
    chunks: int = 0
    over_limit: int = 0
    max_tokens: int = 0


def embed_text(chunk: dict) -> str:
    """Heading breadcrumb + text. This one string is embedded, stored and keyword-indexed,
    so meaning search and keyword search see the same words."""
    return " > ".join(chunk["heading_path"]) + "\n\n" + chunk["text"]


def to_document(chunk: dict) -> Document:
    meta = {k: v for k, v in chunk.items() if k not in ("schema_version", "text")}
    return Document(page_content=embed_text(chunk), metadata=meta)


def _load_manifest(path: Path, model: str) -> dict[str, dict]:
    """{page_id: {"hash": str | None, "ids": [chunk_id]}}. After a model change every hash is
    cleared (forcing a re-embed) but the ids are kept so old vectors still get deleted.
    A missing, corrupt or old-shape file means "start over": every page is embedded again, which
    is always safe (only vectors of pages that shrank in the meantime can linger)."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
        pages = {pid: {"hash": e["hash"], "ids": list(e["ids"])} for pid, e in data["pages"].items()}
        stale_model = data["model"] != model
    except (ValueError, KeyError, TypeError, AttributeError):
        log.warning("manifest %s is unreadable, embedding every page again", path)
        return {}
    if stale_model:
        for entry in pages.values():
            entry["hash"] = None
    return pages


def _read_chunks(f: Path, raw: bytes) -> list[dict]:
    """Parse a chunk file, skipping blank lines; errors name the file and line."""
    try:
        text = raw.decode()
    except UnicodeDecodeError as e:
        raise ValueError(f"{f.name}: not valid UTF-8 ({e})") from e
    chunks = []
    for n, line in enumerate(text.splitlines(), 1):
        if line.strip():
            try:
                chunks.append(json.loads(line))
            except ValueError as e:
                raise ValueError(f"{f.name} line {n}: {e}") from e
    return chunks


def _validate_and_load(f: Path) -> list[dict]:
    """Read, parse and check one page's chunk file. Raises before anything reaches the store."""
    pid, raw = f.stem, f.read_bytes()
    chunks = _read_chunks(f, raw)
    for c in chunks:
        check(c, "chunk.v1")
        if c["page_id"] != pid:
            raise ValueError(f"{f.name} contains a chunk of page {c['page_id']}")
        # Second line of defence: parse should already have redacted this. A match here means
        # a gap upstream, so refuse rather than silently store or fix it (never log the value).
        # Checks everything that actually reaches the store or a search result: embed_text
        # (heading_path + text, what is embedded and keyword-indexed) plus the title column.
        _, found = redact(embed_text(c) + "\n" + c["title"])
        if found:
            raise ValueError(f"{c['chunk_id']}: still contains a secret ({found[0]}); parse should redact this")
    return chunks


def _digest(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()


def _chunk_files(chunks_dir: Path) -> list[Path]:
    return sorted(chunks_dir.glob("[0-9]*.jsonl"))


def has_changes(
    chunks_dir: Path,
    pages: dict,
    verify: bool,
    list_store_ids: Callable[[], set] | None,
    table_exists: Callable[[], bool] | None = None,
) -> bool:
    """True if a run would actually touch the store: a page's chunk file changed since the
    manifest was last saved, an unchanged file now fails validation (a redact pattern tightened, a
    contract change), a page vanished, the table itself is missing (the database was reset or
    `chunks` was dropped by hand, while manifest.json was left alone), or (--verify only) the store
    disagrees with what the manifest+chunks on disk say should exist. Used to skip loading the
    (large) embedding model entirely when there is nothing to do. Propagates whatever
    list_store_ids() or table_exists() raises (main() maps a real connection failure to
    db_unavailable): a broken check must not silently look like "nothing changed".

    Every file's current validity is re-checked here, even one whose hash is unchanged: a page that
    was fine and is poisoned now (not by an edit, but by a rule that changed) would otherwise never
    be looked at again once its hash stops changing, since run() only revalidates files this
    function decides to touch. table_exists is checked last, and only if nothing else already found
    a change, since the whole point is to avoid the extra query/model-load when real work is
    already going to happen anyway."""
    if not chunks_dir.is_dir():
        return True  # let the real run raise the real FileNotFoundError with its message
    live: set[str] = set()
    expected: set[str] = set()
    changed = False
    for f in _chunk_files(chunks_dir):
        pid = f.stem
        live.add(pid)
        entry = pages.get(pid)
        try:
            _validate_and_load(f)
            poisoned = False
        except Exception:
            poisoned = True
        if poisoned or entry is None or entry.get("hash") != _digest(f):
            changed = True
        else:
            expected |= set(entry.get("ids") or [])
    if any(pid not in live for pid in pages):
        changed = True
    if verify:
        store_ids = set(list_store_ids())
        if expected - store_ids:
            changed = True  # a "fresh" page's rows are actually missing
        all_ids: set[str] = set()
        for entry in pages.values():
            all_ids |= set(entry.get("ids") or [])
        if store_ids - all_ids:
            changed = True  # an orphan id with no live manifest entry
    if not changed and table_exists is not None and not table_exists():
        changed = True  # the manifest thinks every page is fine, but the table itself is gone
    return changed


def run(
    data_dir: Path,
    store: VectorStore,
    *,
    count_tokens: Callable[[str], int],
    model_name: str = MODEL,
    max_tokens: int = MAX_TOKENS,
    allow_empty: bool = False,
    verify: bool = False,
    list_store_ids: Callable[[], set] | None = None,
    writer: object | None = None,
) -> EmbedResult:
    """Sync data/chunks/*.jsonl into the store. Token stats cover only pages embedded this run.
    Raises if data/chunks is missing, or if it is empty while pages are stored, unless allow_empty
    (a missing or half-run chunk stage must not look like "delete everything").

    Poison isolation: a page whose chunk file fails validation (a chunk.v1 contract violation, a
    page_id mismatch, or a secret rag_common.redact still finds) is caught, its own rows are
    removed (never half-updated), it is recorded and skipped, and the run continues: other pages
    still get embedded and the delete pass for genuinely vanished pages still runs. The caller
    (main()) exits 1 if any page failed. A failure from the store itself (store.add_documents or
    store.delete raising, e.g. Postgres briefly refusing a write) is NOT caught here: it propagates
    out of run() so the whole call fails, and the existing dirty-marker manifest heals it on the
    next run instead (see the crash-recovery tests).

    --verify: list_store_ids() (typically rag_store.list_chunk_ids against Postgres) is called
    first. If it raises, this propagates before anything is touched: no deletes happen. Otherwise
    a page whose manifest hash matches but whose rows are missing from the store is re-embedded
    anyway, and at the end any store id with no corresponding live manifest entry is deleted.

    writer: when given (build_store attaches one for the real pgvector store; see AtomicWriter),
    every store write below goes through it instead of store.add_documents()/store.delete(), so a
    page's new chunks and its stale ones land in one transaction (rag_store.replace_page), and a
    batch of deletes (the gone-pages pass, the orphan pass) runs in one transaction too
    (rag_store.delete_pages). None (the default, and what every test using a generic VectorStore
    like InMemoryVectorStore gets) keeps the old two-call behaviour, unchanged: this parameter only
    changes HOW a write reaches the store, never when or which ids are written."""
    chunks_dir, manifest_path = data_dir / "chunks", data_dir / "embed" / "manifest.json"
    if not chunks_dir.is_dir():
        raise FileNotFoundError(f"{chunks_dir} not found: run the chunk stage first")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pages = _load_manifest(manifest_path, model_name)

    def save() -> None:
        write_atomic(manifest_path, json.dumps({"model": model_name, "pages": pages}))

    store_ids: set[str] | None = None
    if verify:
        if list_store_ids is None:
            raise ValueError("verify=True needs list_store_ids")
        store_ids = set(list_store_ids())  # raises before anything below runs: no deletes on a broken check

    r, live, too_long, failed_pages = EmbedResult(), set(), [], []
    for f in _chunk_files(chunks_dir):
        pid = f.stem
        # Poison isolation covers bad DATA only (contract violation, page_id mismatch, a secret that
        # should have been redacted upstream): this page is abandoned, every id the manifest
        # currently associates with it is removed from the store (no half-updated row survives),
        # its manifest entry is dropped (the next run retries it from scratch), and the loop moves
        # on. The file still exists, so it stays "live": the vanished-page delete pass below must
        # not also claim it. A failure from the store itself (store.add_documents/delete raising,
        # e.g. Postgres briefly refusing a write) is NOT caught here: it propagates so the run stops
        # rather than hammering a possibly-broken connection on every remaining page, and the
        # existing dirty-marker crash recovery (below) heals it on the next run.
        try:
            chunks = _validate_and_load(f)
        except Exception as e:
            live.add(pid)
            dirty_ids = sorted(set(pages.get(pid, {}).get("ids", [])))
            if dirty_ids:
                if writer is not None:
                    writer.delete(dirty_ids)
                else:
                    store.delete(ids=dirty_ids)
                if store_ids is not None:
                    store_ids -= set(dirty_ids)
            pages.pop(pid, None)
            save()
            failed_pages.append(pid)
            log.error("embed.page_failed page_id=%s error=%s", pid, type(e).__name__)
            continue

        live.add(pid)
        digest = _digest(f)
        old_ids = pages.get(pid, {}).get("ids", [])
        new_ids = [c["chunk_id"] for c in chunks]
        fresh = pages.get(pid, {}).get("hash") == digest
        missing_rows = store_ids is not None and bool(set(old_ids) - store_ids)
        if fresh and not missing_rows:
            r.pages_skipped += 1
            continue

        docs = [to_document(c) for c in chunks]
        # Mark dirty first, with old and new ids: a crash midway must not look like "page is
        # fine", and vectors added by the crashed run must stay known so a later run can clean
        # them up.
        pages[pid] = {"hash": None, "ids": sorted(set(old_ids) | set(new_ids))}
        save()
        stale = sorted(set(old_ids) - set(new_ids))
        if writer is not None:
            writer.replace_page(docs, new_ids, stale)  # one transaction: add + stale-delete together
        else:
            if docs:
                store.add_documents(docs, ids=new_ids)
            if stale:
                store.delete(ids=stale)
        if store_ids is not None:
            store_ids = (store_ids | set(new_ids)) - set(stale)
        pages[pid] = {"hash": digest, "ids": new_ids}
        save()

        r.pages_embedded += 1
        r.chunks += len(docs)
        for d in docs:
            n = count_tokens(d.page_content)
            r.max_tokens = max(r.max_tokens, n)
            if n > max_tokens:
                r.over_limit += 1
                too_long.append(d.metadata["chunk_id"])

    gone = [p for p in pages if p not in live]
    if gone and not live and not allow_empty:
        raise RuntimeError(
            f"{chunks_dir} has no chunk files but {len(gone)} pages are stored; refusing to delete them "
            "all (pass allow_empty=True, or set EMBED_ALLOW_EMPTY=1, if that is intended)"
        )
    for pid in gone:
        if pages[pid]["ids"]:
            if writer is not None:
                writer.delete(pages[pid]["ids"])
            else:
                store.delete(ids=pages[pid]["ids"])
            if store_ids is not None:
                store_ids -= set(pages[pid]["ids"])
        del pages[pid]
        r.pages_deleted += 1
    save()

    if store_ids is not None:
        expected: set[str] = set()
        for entry in pages.values():
            expected |= set(entry.get("ids") or [])
        if orphans := sorted(store_ids - expected):
            if writer is not None:
                writer.delete(orphans)
            else:
                store.delete(ids=orphans)
            store_ids -= set(orphans)
            r.orphans_removed = len(orphans)
        log.info("embed.verify orphans_deleted=%d", r.orphans_removed)

    r.pages_failed = len(failed_pages)
    failed_path = data_dir / "embed" / "_failed.jsonl"
    if failed_pages:
        write_atomic(failed_path, "".join(json.dumps({"page_id": p}) + "\n" for p in sorted(failed_pages)))
    else:
        failed_path.unlink(missing_ok=True)  # a clean run must not leave a stale list from an earlier one

    if too_long:
        log.warning("%d chunks exceed %d tokens and are truncated by the model, e.g. %s",
                    len(too_long), max_tokens, too_long[:5])
    log.info(
        "embed pages_embedded=%d skipped=%d deleted=%d failed=%d orphans_removed=%d chunks=%d "
        "over_limit=%d max_tokens=%d model=%s",
        r.pages_embedded, r.pages_skipped, r.pages_deleted, r.pages_failed, r.orphans_removed,
        r.chunks, r.over_limit, r.max_tokens, model_name,
    )
    return r


class AtomicWriter:
    """Binds rag_store's one-transaction replace_page()/delete_pages() to one dsn and embeddings
    model, so run() can call store writes through it instead of the plain VectorStore
    add_documents()/delete() (see run()'s `writer` parameter). Only build_store (the real wiring)
    constructs one: a test's own fake build() returns a plain (store, count_tokens, created) with no
    writer, so it keeps exercising the old two-call path against InMemoryVectorStore, unchanged.

    Holds ONE sync engine for its whole lifetime (built here, once, on construction), reused for
    every replace_page()/delete_pages() call a run makes, and closed exactly once via close()
    (_build_and_run calls it when the run ends, success or failure). Without this, every single
    call would open and dispose its own throwaway connection (rag_store.replace_page's own
    dsn-as-string path does exactly that, by design, for callers that only ever call it once) --
    fine for one page, wasteful over a whole --rebuild's worth of pages (a fresh TCP+auth handshake
    per page)."""

    def __init__(self, dsn: str, embeddings: object):
        from rag_store import _engine

        self.embeddings = embeddings
        self._engine = _engine(dsn)  # one connection-pool engine, reused for the run's lifetime

    def replace_page(self, docs: list[Document], new_ids: list[str], stale_ids: list[str]) -> None:
        from rag_store import replace_page

        replace_page(self._engine, self.embeddings, docs, new_ids, stale_ids)

    def delete(self, ids: list[str]) -> None:
        from rag_store import delete_pages

        delete_pages(self._engine, ids)

    def close(self) -> None:
        self._engine.dispose()


def build_store(dsn: str, model_name: str = MODEL):
    """Real wiring: local embedding model + the pgvector table (rag_store owns its shape).
    Returns (store, count_tokens, created, writer); created=True means the table is new and empty.
    `writer` is an AtomicWriter bound to this dsn and embeddings model, so a real run always writes
    atomically (see run()'s `writer` parameter). The caller (_build_and_run) must call
    writer.close() when the run ends. Heavy imports live here so gate tests, and a no-change run,
    stay fast: this is the one place that actually loads the embedding model."""
    from rag_store import make_embeddings, open_store

    emb = make_embeddings(model_name)
    store, created = open_store(dsn, emb, writer=True)
    tokenizer = emb._client.tokenizer
    return store, lambda text: len(tokenizer(text)["input_ids"]), created, AtomicWriter(dsn, emb)


def _report(path: Path, mode: str, result: str, started: str, counts: dict) -> None:
    """Ids and counts only, never a title or an email (stage_report.v1)."""
    changed = any(counts.get(k) for k in ("pages_embedded", "pages_deleted", "orphans_removed", "pages_failed"))
    report = {
        "schema_version": 1, "stage": "embed", "mode": mode, "result": result,
        "started_at": started, "finished_at": now_iso(), "changed": changed, "counts": counts,
    }
    check(report, "stage_report.v1")
    write_atomic(path, json.dumps(report))


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="embed", description="data/chunks/*.jsonl -> pgvector table")
    p.add_argument("--report", type=Path, help="write a stage_report.v1 here")
    p.add_argument("--verify", action="store_true",
                   help="reconcile the store against the manifest and chunk files: re-embeds a page "
                        "whose rows are missing despite an unchanged hash, and deletes orphan ids")
    p.add_argument("--rebuild", action="store_true",
                   help="drop and recreate the table, forcing every page to be re-embedded; "
                        "requires --yes-drop-table, and alone is refused and does nothing")
    p.add_argument("--yes-drop-table", action="store_true",
                   help="confirms --rebuild's DROP TABLE (only meaningful together with --rebuild)")
    return p


def _build_and_run(
    data_dir: Path, manifest_path: Path, build, dsn: str, exists: Callable[[str], bool], *, verify: bool,
    allow_empty: bool, list_store_ids: Callable[[], set] | None,
) -> EmbedResult:
    """Only called once the advisory lock is held. Loads the model (build()), then runs the sync.

    If the table is currently missing, the manifest is deleted BEFORE build() runs, not only after
    it returns: a crash partway through build() (e.g. open_store's apply_vector_index raising right
    after CREATE TABLE succeeds) must still leave the manifest gone, so the next tick's
    has_changes() does not see an intact "fresh" manifest next to an empty table and skip forever
    (table_exists() would then say True, every hash would still match, and the run would silently
    no-op as no_change). The `if created:` delete right after build() returns is kept as a second
    safety net for the ordinary case where nothing decided in advance that the table was missing
    (e.g. a genuinely first-ever run with no prior exists() check at all).

    writer.close() (when build() returned one) always runs before this returns, success or
    failure: this is the writer's whole lifetime (see AtomicWriter's docstring), and this function
    is the only place both its construction (build()) and its last use (run()) are in scope."""
    if not exists(dsn):
        manifest_path.unlink(missing_ok=True)
    built = build(dsn, MODEL)
    # build_store (the real one) returns a 4th item, an AtomicWriter; a test's injected fake build()
    # keeps returning the old 3-tuple, which means no atomic writer and the old two-call behaviour
    # in run() (see run()'s `writer` parameter). Accepting either arity here means no existing test's
    # fake build() needs to change shape just because the real one gained atomic writes.
    store, count_tokens, created = built[0], built[1], built[2]
    writer = built[3] if len(built) > 3 else None
    if created:  # empty table (new database, or just dropped): a leftover manifest would skip everything
        manifest_path.unlink(missing_ok=True)
    try:
        return run(
            data_dir, store, count_tokens=count_tokens, model_name=MODEL,
            allow_empty=allow_empty, verify=verify, list_store_ids=list_store_ids, writer=writer,
        )
    finally:
        if writer is not None:
            writer.close()


def main(
    argv: list[str] | None = None,
    *,
    build: Callable[[str, str], tuple] | None = None,
    list_ids: Callable[[str], set] | None = None,
    lock: Callable[[str], object] | None = None,
    drop: Callable[[str], None] | None = None,
    exists: Callable[[str], bool] | None = None,
) -> int:
    """build/list_ids/lock/drop/exists default to the real rag_store functions; tests inject fakes
    so the default suite never opens a real Postgres connection."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    build = build or build_store
    list_ids = list_ids or _list_chunk_ids
    lock = lock or _try_advisory_lock
    drop = drop or _drop_table
    exists = exists or _table_exists

    args = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.rebuild and not args.yes_drop_table:
        print("embed --rebuild needs --yes-drop-table to confirm (refusing: nothing dropped)", file=sys.stderr)
        return 2
    if args.yes_drop_table and not args.rebuild:
        print("embed --yes-drop-table only makes sense with --rebuild", file=sys.stderr)
        return 2

    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    dsn = os.environ.get("DATABASE_URL", DEFAULT_DSN)
    embed_dir = data_dir / "embed"
    if embed_dir.is_dir():
        sweep_tmp(embed_dir)
    manifest_path = embed_dir / "manifest.json"
    mode = "rebuild" if args.rebuild else ("verify" if args.verify else "run")

    started, result, r, held_lock = now_iso(), "failed", EmbedResult(), None
    try:
        if args.rebuild:
            # The lock is acquired BEFORE anything destructive: a rebuild that cannot get the lock
            # must do nothing at all (no drop, no manifest unlink), same as a busy lock on a normal
            # run.
            held_lock = lock(dsn)
            if held_lock is None:
                log.error("embed.locked reason=another_run_holds_the_advisory_lock")
                result = "failed"
            else:
                drop(dsn)
                manifest_path.unlink(missing_ok=True)
                r = _build_and_run(data_dir, manifest_path, build, dsn, exists, verify=False,
                                    allow_empty=True, list_store_ids=None)
                result = "failed" if r.pages_failed else "ok"
        else:
            pages = _load_manifest(manifest_path, MODEL)
            store_ids_fn = (lambda: list_ids(dsn)) if args.verify else None
            table_exists_fn = lambda: exists(dsn)  # noqa: E731 (always checked: see has_changes' docstring)

            if has_changes(data_dir / "chunks", pages, args.verify, store_ids_fn, table_exists_fn):
                held_lock = lock(dsn)
                if held_lock is None:
                    log.error("embed.locked reason=another_run_holds_the_advisory_lock")
                    result = "failed"
                else:
                    r = _build_and_run(
                        data_dir, manifest_path, build, dsn, exists, verify=args.verify,
                        allow_empty=os.environ.get("EMBED_ALLOW_EMPTY") == "1", list_store_ids=store_ids_fn,
                    )
                    result = "failed" if r.pages_failed else "ok"
            else:
                log.info("embed.skip reason=no_change")
                result = "ok"
    except DbUnavailable:
        log.error("embed.failed reason=db_unavailable")
        result = "db_unavailable"
    except FileNotFoundError as e:
        log.error("embed.failed reason=%s", e)
    except ValidationError:
        log.error("embed.failed error=contract_violation")  # never the message: it quotes the data
    except Exception as e:
        # Type name only, never str(e) or the traceback body: a driver error can otherwise embed
        # bound query parameters (chunk text) in its message, matching ingest's never-log-the-body
        # convention.
        log.error("embed.failed error=%s", type(e).__name__)
    finally:
        if held_lock is not None:
            try:
                held_lock.release()
            except Exception as e:
                # A release failure (e.g. the connection already died in the outage that got us
                # here) must never stop the report from being written in this same finally block.
                log.error("embed.lock_release_failed error=%s", type(e).__name__)
        counts = {
            "pages_embedded": r.pages_embedded, "pages_skipped": r.pages_skipped,
            "pages_deleted": r.pages_deleted, "pages_failed": r.pages_failed,
            "orphans_removed": r.orphans_removed, "chunks": r.chunks, "over_limit": r.over_limit,
        }
        if args.report:
            try:
                _report(args.report, mode, result, started, counts)
            except Exception:
                log.exception("embed.report_failed")
                result = "failed" if result == "ok" else result
    return EXIT[result]


if __name__ == "__main__":
    raise SystemExit(main())
