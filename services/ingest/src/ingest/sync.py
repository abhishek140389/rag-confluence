"""Incremental sync: only pages whose version changed are fetched with body."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from rag_common import ValidationError, check, contracts_dir, write_atomic
from rag_common.acl import ACCOUNT_ID

from .client import AttachmentDownloadError, AttachmentTooLarge, AuthFailed, ConfluenceClient, NotFound, parse_ts

log = logging.getLogger("ingest")

# The contract enum is the single list of supported attachment types (decision 2): loaded from
# the schema, not duplicated, so ingest and extract can never drift apart.
SUPPORTED_MEDIA_TYPES = frozenset(
    json.loads((contracts_dir() / "raw_attachment.v1.schema.json").read_text())
    ["properties"]["media_type"]["enum"]
)

# 25 MB: checked against the listed fileSize before downloading, and enforced again during the
# streamed download itself (a self-reported size is never trusted).
MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024

# Mass-delete guard: one run may remove at most max(3, 20% of the known count), pages and
# attachments counted separately. There is deliberately no environment override; the only way
# past it is the per-run `--allow-mass-delete` flag.
MASS_DELETE_FLOOR = 3
MASS_DELETE_PERCENT = 20


class MassDeleteRefused(Exception):
    """The run wanted to delete more than the guard allows. Raised before any write or fetch, so a
    refused run leaves data/raw byte-identical."""

    def __init__(self, kind: str, wanted: int, allowed: int) -> None:
        self.kind, self.wanted, self.allowed = kind, wanted, allowed
        super().__init__(f"refusing to delete {wanted} {kind} (limit {allowed}); use --allow-mass-delete")


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _tombstone(path: Path, ident: str, reason: str) -> None:
    """Every removal, whatever the path, leaves one line: what went, why, and when."""
    with path.open("a") as f:
        f.write(json.dumps({"id": ident, "reason": reason, "at": now_iso()}) + "\n")


def _guard(kind: str, gone: list[str], known: int, allow: bool) -> MassDeleteRefused | None:
    """None if the deletes may go ahead; else the exception for the caller to raise once it has saved
    what it legitimately fetched (a refused run deletes nothing)."""
    allowed = max(MASS_DELETE_FLOOR, known * MASS_DELETE_PERCENT // 100)
    if len(gone) <= allowed or allow:
        return None
    log.error("mass_delete_refused kind=%s wanted=%d allowed=%d known=%d", kind, len(gone), allowed, known)
    return MassDeleteRefused(kind, len(gone), allowed)


def _in_scope(state: dict[str, dict], space_id: str | None) -> list[str]:
    return [k for k, v in state.items() if space_id is None or v.get("space_id") == space_id]


def _gone_pages(state: dict[str, dict], listing: list[dict], space_id: str | None) -> list[str]:
    """Set-difference deletes: in-scope pages in state that the listing no longer has. A space-filtered
    run says nothing about other spaces. An empty listing is an API problem, not a mass delete."""
    seen = {str(m["id"]) for m in listing}
    gone = [p for p in _in_scope(state, space_id) if p not in seen]
    if gone and not seen:
        log.warning("listing returned no pages; skipping deletion of %d pages", len(gone))
        return []
    return gone


def _gone_attachments(state: dict[str, dict], listing: list[dict], space_id: str | None) -> list[str]:
    """Same, for attachments: gone if not in the listing as `current` (a trashed one is not current)."""
    seen = {str(a["id"]) for a in listing if a.get("status") == "current"}
    gone = [a for a in _in_scope(state, space_id) if a not in seen]
    if gone and not seen:
        log.warning("attachment listing returned nothing; skipping deletion of %d attachments", len(gone))
        return []
    return gone


def check_delete_guards(
    data_dir: Path, page_listing: list[dict], att_listing: list[dict],
    space_id: str | None, allow: bool,
) -> None:
    """Run both guards from state plus the listings, before anything is fetched or written.
    Raises MassDeleteRefused; a refused run touches nothing. Only set-difference deletes are counted.
    Attachments removed because their page was confirmed deleted (unknown_page) are exempt on purpose:
    the page guard already bounds how many pages can go, and per-id confirmed deletes are evidence-based."""
    page_state = _load_state(data_dir / "raw" / "_state.json")
    att_state = _load_attachment_state(data_dir / "raw" / "attachments" / "_state.json")
    for kind, state, gone in (
        ("pages", page_state, _gone_pages(page_state, page_listing, space_id)),
        ("attachments", att_state, _gone_attachments(att_state, att_listing, space_id)),
    ):
        if refused := _guard(kind, gone, len(_in_scope(state, space_id)), allow):
            raise refused


def _delete_confirmed(raw_dir: Path, state: dict[str, dict], result: "SyncResult", pid: str, reason: str) -> None:
    """Remove one page on positive evidence (a 404 with a passing canary in the same run). Exempt from
    the mass-delete guard. U4's targeted path reuses this with its own reasons."""
    had = pid in state or (raw_dir / f"{pid}.json").exists()
    (raw_dir / f"{pid}.json").unlink(missing_ok=True)
    state.pop(pid, None)
    if had:
        result.deleted.append(pid)
        _tombstone(raw_dir / "_deleted.jsonl", pid, reason)


@dataclass
class SyncResult:
    changed: list[str] = field(default_factory=list)
    changed_pages: list[dict] = field(default_factory=list)  # new versions only: page_id, version, edited_at
    deleted: list[str] = field(default_factory=list)
    gone_404: list[str] = field(default_factory=list)
    unchanged: int = 0
    unconfirmed: int = 0  # by-id re-checks that proved nothing (5xx, 429, 403 with a passing canary, malformed)


@dataclass
class AttachmentSyncResult:
    listed: int = 0
    kept: int = 0
    downloaded: int = 0
    unchanged: int = 0
    rewritten: int = 0  # metadata-only JSON rewrites (no download)
    download_failed: int = 0
    removed: int = 0  # every removal path, each of which wrote a tombstone
    skipped_type: int = 0
    skipped_size: int = 0
    skipped_unknown_page: int = 0
    deleted: list[str] = field(default_factory=list)
    failed_ids: list[str] = field(default_factory=list)  # downloads that failed and are worth retrying next run
    unconfirmed: int = 0  # by-id checks before a removal that proved nothing (the attachment is kept)


class ChangedPagesLoader(BaseLoader):
    """LangChain loader plus what ConfluenceLoader lacks: cheap version listing, skips pages that
    are still fresh, and remembers every id it saw (for delete detection). `is_fresh` gets the
    listing entry (id, title, spaceId, version), so a rename or move is not mistaken for "unchanged".
    A 404 on a listed page re-runs the canary (AuthFailed aborts the run); if the canary passes the
    page is confirmed gone and `on_gone(pid)` deletes it at once (it stays in `seen`, so it never counts
    toward the set-difference guard). Yields one Document per
    changed page: page_content = storage-format body, metadata = the raw_page contract fields."""

    def __init__(
        self,
        client: ConfluenceClient,
        is_fresh: Callable[[dict], bool],
        space_id: str | None = None,
        listing: list[dict] | None = None,
        on_gone: Callable[[str], None] | None = None,
    ) -> None:
        self.client, self.is_fresh, self.space_id = client, is_fresh, space_id
        self.listing, self.on_gone = listing, on_gone
        self.seen: set[str] = set()
        self.unchanged = 0

    def lazy_load(self) -> Iterator[Document]:
        self.seen, self.unchanged = set(), 0
        for meta in self.listing if self.listing is not None else self.client.list_page_versions(self.space_id):
            pid = str(meta["id"])
            self.seen.add(pid)
            if self.is_fresh(meta):
                self.unchanged += 1
                continue
            try:
                page = self.client.get_page(pid)
            except NotFound:
                self.client.canary(self.space_id)  # raises AuthFailed: abort, nothing deleted
                if self.on_gone:
                    self.on_gone(pid)
                continue
            yield _page_document(self.client, pid, page)


def _page_document(client: ConfluenceClient, pid: str, page: dict) -> Document:
    return Document(
        page_content=page["body"]["storage"]["value"],
        metadata={
            "id": pid,
            "title": page["title"],
            "space_id": str(page["spaceId"]),
            "version": int(page["version"]["number"]),
            "url": client.page_url(page),
            "edited_at": page["version"].get("createdAt"),  # popped by the caller, not in raw_page
        },
    )


def _page_is_fresh(state: dict[str, dict], raw_dir: Path, meta: dict) -> bool:
    """`meta` is a listing entry (id, title, spaceId, version): a rename or move is not "unchanged"."""
    pid = str(meta["id"])
    have = state.get(pid, {})
    return (
        have.get("version") == int(meta["version"]["number"])
        and have.get("title") == meta.get("title")
        and have.get("space_id") == str(meta["spaceId"])
        and (raw_dir / f"{pid}.json").exists()
    )


def _store_page(raw_dir: Path, state: dict[str, dict], result: SyncResult, doc: Document) -> None:
    """Validate and write one fetched page, update state, and record it as a changed page if its version is new.
    The one place a page body reaches data/raw, for full, delta and pages."""
    meta = dict(doc.metadata)
    edited_at = meta.pop("edited_at", None)
    record = {"schema_version": 1, **meta, "body_storage": doc.page_content}
    check(record, "raw_page.v1")
    pid = record["id"]
    if state.get(pid, {}).get("version") != record["version"]:
        if edited_at:
            result.changed_pages.append({"page_id": pid, "version": record["version"], "edited_at": edited_at})
        else:
            log.warning("page %s version %d has no version.createdAt", pid, record["version"])
    write_atomic(raw_dir / f"{pid}.json", json.dumps(record, ensure_ascii=False))
    state[pid] = {"version": record["version"], "space_id": record["space_id"], "title": record["title"]}
    result.changed.append(pid)


def _load_state(path: Path) -> dict[str, dict]:
    """{page_id: {"version": int, "space_id": str, "title": str}}. The old {id: version} format is dropped,
    which just means one full refetch."""
    state = json.loads(path.read_text()) if path.exists() else {}
    return state if all(isinstance(v, dict) for v in state.values()) else {}


def sync(
    client: ConfluenceClient,
    data_dir: Path,
    space_id: str | None = None,
    allow_mass_delete: bool = False,
    listing: list[dict] | None = None,
    prune: bool = True,
) -> SyncResult:
    """`listing` is the pre-fetched page listing (`ingest full` fetches it first so the guard can run
    before any write). Without it, sync lists and guards itself. `prune=False` is for a partial listing
    (`ingest delta`): a page that is merely absent from it says nothing, so nothing is deleted by absence."""
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    state_path = raw_dir / "_state.json"
    state = _load_state(state_path)
    if listing is None:
        listing = list(client.list_page_versions(space_id))
    gone = _gone_pages(state, listing, space_id) if prune else []
    if refused := _guard("pages", gone, len(_in_scope(state, space_id)), allow_mass_delete):
        raise refused
    result = SyncResult()

    def on_gone(pid: str) -> None:
        _delete_confirmed(raw_dir, state, result, pid, "confirmed_404")
        result.gone_404.append(pid)

    loader = ChangedPagesLoader(client, lambda meta: _page_is_fresh(state, raw_dir, meta), space_id, listing, on_gone)
    for doc in loader.lazy_load():
        _store_page(raw_dir, state, result, doc)
    result.unchanged = loader.unchanged

    for pid in gone:
        _delete_confirmed(raw_dir, state, result, pid, "not_in_listing")

    write_atomic(state_path, json.dumps(state))
    log.info(
        "sync changed=%d deleted=%d unchanged=%d gone_404=%d",
        len(result.changed), len(result.deleted), result.unchanged, len(result.gone_404),
    )
    return result


def _normalise_media_type(media_type: str) -> str:
    """Lowercase, strip "; params" (e.g. "image/PNG; x=y" -> "image/png")."""
    return media_type.split(";", 1)[0].strip().lower()


def _load_attachment_state(path: Path) -> dict[str, dict]:
    """{att_id: {"version": int, "page_id": str, "sha256": str}}. An unreadable or old-shape file
    means one full re-download, same fallback as the page state."""
    state = json.loads(path.read_text()) if path.exists() else {}
    return state if all(isinstance(v, dict) for v in state.values()) else {}


def sync_attachments(
    client: ConfluenceClient,
    data_dir: Path,
    known_page_ids: dict[str, str] | set[str],
    space_id: str | None = None,
    allow_mass_delete: bool = False,
    listing: list[dict] | None = None,
    removals: dict[str, str] | None = None,
) -> AttachmentSyncResult:
    """Mirrors sync()'s invariant (decision 7): after this run, the set of <id>.json/<id>.bin
    pairs in data/raw/attachments equals the set of listed attachments that are current, on a
    known page, of a supported type, and within the size cap. Anything else with files is removed
    and logged to _deleted.jsonl. known_page_ids is the pages ingest already has synced (read from
    data/raw/_state.json by the caller): a `{page_id: space_id}` mapping if deletion scoping by
    space is wanted (mirrors sync()'s own space scoping exactly), or a bare set of ids (deletion
    is then scoped to `space_id` only via the caller not passing one — every attachment is then
    treated as in scope). An attachment on an unsynced page is skipped as unknown_page rather than
    silently indexed or crashing. `listing` is the pre-fetched attachment listing; the guard runs on it
    before any write. Removals after that point (unsupported type, too large, unknown page, a 404 on
    download with a passing canary) are rule-based or per-id evidence and not counted by the guard;
    unknown_page cascades from a confirmed page delete, which the page guard already bounds.
    `removals` ({attachment id: tombstone reason}) is for a partial listing (`ingest delta`, `ingest pages`):
    it replaces the set-difference deletes and the guard, so only those ids go, each on per-page evidence,
    and the skip log is merged instead of rewritten."""
    page_space_of: dict[str, str] = known_page_ids if isinstance(known_page_ids, dict) else {}
    att_dir = data_dir / "raw" / "attachments"
    att_dir.mkdir(parents=True, exist_ok=True)
    state_path = att_dir / "_state.json"
    state = _load_attachment_state(state_path)

    if listing is None:
        listing = list(client.list_attachments())
    gone = _gone_attachments(state, listing, space_id) if removals is None else []
    if refused := _guard("attachments", gone, len(_in_scope(state, space_id)), allow_mass_delete):
        raise refused
    deleted_path = att_dir / "_deleted.jsonl"
    result = AttachmentSyncResult()
    not_current = {str(a["id"]) for a in listing if a.get("status") != "current"}
    skipped: list[dict] = []

    def drop(aid: str, reason: str) -> None:
        """Remove an attachment's files and state entry. If anything was actually there, leave a
        tombstone with the reason (a skip of something never stored is not a removal)."""
        had = aid in state or (att_dir / f"{aid}.json").exists() or (att_dir / f"{aid}.bin").exists()
        (att_dir / f"{aid}.json").unlink(missing_ok=True)
        (att_dir / f"{aid}.bin").unlink(missing_ok=True)
        state.pop(aid, None)
        if had:
            result.removed += 1
            _tombstone(deleted_path, aid, reason)

    for att in listing:
        aid = str(att["id"])
        if att.get("status") != "current":
            continue
        result.listed += 1
        page_id = str(att["pageId"]) if att.get("pageId") else None
        media_type = _normalise_media_type(att.get("mediaType", ""))
        file_size = int(att.get("fileSize") or 0)
        title = att.get("title", "")

        # Reason precedence, checked in this order, one reason per attachment (decision 8).
        reason = None
        if not page_id or page_id not in known_page_ids:
            reason = "unknown_page"
        elif media_type not in SUPPORTED_MEDIA_TYPES:
            reason = "unsupported_type"
        elif file_size > MAX_ATTACHMENT_BYTES:
            reason = "too_large"

        if reason:
            if reason == "unknown_page":
                result.skipped_unknown_page += 1
            elif reason == "unsupported_type":
                result.skipped_type += 1
            else:
                result.skipped_size += 1
            skipped.append({
                "id": aid, "page_id": page_id, "media_type": media_type,
                "file_size": file_size, "reason": reason,
            })
            drop(aid, reason)
            continue

        result.kept += 1
        version = int(att["version"]["number"])
        have = state.get(aid, {})
        att_space = page_space_of.get(page_id)
        json_path, bin_path = att_dir / f"{aid}.json", att_dir / f"{aid}.bin"
        if have.get("version") == version and json_path.exists() and bin_path.exists():
            if have.get("page_id") == page_id and have.get("title") == title:
                have["space_id"] = att_space
                result.unchanged += 1
                continue
            # Same bytes, new metadata (moved to another page, or renamed): rewrite the JSON
            # only. The bytes and their sha256 are already on disk, so no download.
            try:
                record = json.loads(json_path.read_text())
                record.update(page_id=page_id, title=title)
                check(record, "raw_attachment.v1")
            except (ValueError, ValidationError):
                record = None  # unreadable record: fall through to a real download
            if record is not None:
                write_atomic(json_path, json.dumps(record, ensure_ascii=False))
                state[aid] = {**have, "page_id": page_id, "title": title, "space_id": att_space}
                result.rewritten += 1
                continue

        download_link = att.get("_links", {}).get("download", "")
        try:
            data = client.download_attachment(download_link, MAX_ATTACHMENT_BYTES)
        except AttachmentTooLarge:
            skipped.append({
                "id": aid, "page_id": page_id, "media_type": media_type,
                "file_size": file_size, "reason": "too_large",
            })
            result.skipped_size += 1
            result.kept -= 1
            drop(aid, "too_large")
            continue
        except AttachmentDownloadError as e:
            # One bad attachment must not lose the run's progress, so this is a soft skip, recorded in
            # _skipped.jsonl. AttachmentDownloadError carries only the status code, never a URL/token.
            # 403 (or 404/410) on one attachment could be a bad token rather than a bad attachment:
            # re-run the canary, and abort (AuthFailed) if it fails.
            skipped.append({
                "id": aid, "page_id": page_id, "media_type": media_type,
                "file_size": file_size, "reason": f"download_failed:{e.status_code}",
            })
            result.download_failed += 1
            if e.status_code not in (404, 410):
                result.failed_ids.append(aid)  # kept, and the delta cursor must not move past it
            if e.status_code in (403, 404, 410):
                client.canary(space_id)
            if e.status_code in (404, 410):
                # Canary passed: the file really is gone at the source, so stale bytes must not
                # keep being read by extract and chunk.
                result.kept -= 1
                drop(aid, f"download_failed:{e.status_code}")
            # Anything else (403 with a passing canary, 429, 5xx, ...) is transient or unclear: keep
            # what is stored and count it; state still holds the old version, so the next run retries.
            continue

        sha256 = hashlib.sha256(data).hexdigest()
        record = {
            "schema_version": 1,
            "id": aid,
            "page_id": page_id,
            "title": title,
            "media_type": media_type,
            "version": version,
            "size": len(data),
            "sha256": sha256,
        }
        check(record, "raw_attachment.v1")
        write_atomic(bin_path, data)  # bytes before the record, so a record never
        write_atomic(json_path, json.dumps(record, ensure_ascii=False))  # points at missing bytes
        state[aid] = {
            "version": version, "page_id": page_id, "sha256": sha256,
            "space_id": att_space, "title": title,
        }
        result.downloaded += 1

    for aid in gone:
        drop(aid, "not_current" if aid in not_current else "not_in_listing")
        result.deleted.append(aid)
    for aid, why in (removals or {}).items():
        drop(aid, why)
        result.deleted.append(aid)

    write_atomic(state_path, json.dumps(state))
    if removals is not None:  # a partial run must not forget earlier skips of attachments it did not list
        listed_ids = {str(a["id"]) for a in listing}
        skipped_path = att_dir / "_skipped.jsonl"
        old = [json.loads(x) for x in skipped_path.read_text().splitlines() if x.strip()] if skipped_path.exists() else []
        skipped = [s for s in old if s.get("id") not in listed_ids] + skipped
    write_atomic(att_dir / "_skipped.jsonl", "".join(json.dumps(s) + "\n" for s in skipped))
    log.info(
        "attachments listed=%d kept=%d downloaded=%d unchanged=%d rewritten=%d "
        "skipped_type=%d skipped_size=%d skipped_unknown_page=%d download_failed=%d deleted=%d",
        result.listed, result.kept, result.downloaded, result.unchanged, result.rewritten,
        result.skipped_type, result.skipped_size, result.skipped_unknown_page,
        result.download_failed, len(result.deleted),
    )
    return result


# --- by-id re-check (`ingest pages`, drift ids of `ingest delta`) and the delta cursor

def refetch_page(
    client: ConfluenceClient, raw_dir: Path, state: dict[str, dict], result: SyncResult,
    pid: str, space_id: str | None, force: bool,
) -> str:
    """Re-check one page by id: "stored" (body written), "current" (unchanged, not rewritten; only when
    not `force`), "deleted" or "unconfirmed" (kept). A delete needs positive evidence, and is exempt from
    the mass-delete guard: 200 with status != current (`not_current`), 200 with another space
    (`out_of_scope`), or 404 while the canary passes in this same run (`confirmed_404`). Everything else
    (5xx, 429 after retries, 403 with a passing canary, a malformed body) keeps the page. A failing
    canary raises AuthFailed: the run aborts with nothing deleted."""
    try:
        page = client.get_page(pid)
    except NotFound:
        client.canary(space_id)  # AuthFailed: abort, nothing deleted
        had = pid in state or (raw_dir / f"{pid}.json").exists()
        _delete_confirmed(raw_dir, state, result, pid, "confirmed_404")
        if had:  # a stale id we never stored is not a page that went away
            result.gone_404.append(pid)
        return "deleted"
    except AuthFailed as e:
        if e.status_code == 403:
            client.canary(space_id)  # fails: the token broke (exit 3). Passes: only this page is unreadable
            result.unconfirmed += 1
            return "unconfirmed"
        raise
    except (httpx.HTTPError, ValueError):  # ValueError: a body that is not JSON
        result.unconfirmed += 1
        return "unconfirmed"
    try:
        status, page_space = page["status"] if "status" in page else "current", str(page["spaceId"])
        if not isinstance(status, str):
            raise TypeError
        reason = "not_current" if status != "current" else (
            "out_of_scope" if space_id and page_space != space_id else None)
        if reason:
            _delete_confirmed(raw_dir, state, result, pid, reason)
            return "deleted"
        doc = _page_document(client, pid, page)
        if not force and _page_is_fresh(state, raw_dir, {
            "id": pid, "version": {"number": doc.metadata["version"]},
            "title": doc.metadata["title"], "spaceId": page_space,
        }):
            return "current"
        _store_page(raw_dir, state, result, doc)
        return "stored"
    except (KeyError, TypeError, ValueError, ValidationError):  # never log the message: it can quote the data
        result.unconfirmed += 1
        return "unconfirmed"


def refetch_pages(
    client: ConfluenceClient, data_dir: Path, space_id: str | None, pids: list[str], force: bool,
) -> tuple[SyncResult, dict[str, str]]:
    """`refetch_page` for each id; state is saved even if a later id aborts the run. Also returns the
    outcome per id (stored, current, deleted or unconfirmed); the ones that still exist are the ones whose
    attachment list is worth reading."""
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    state = _load_state(raw_dir / "_state.json")
    result, outcomes = SyncResult(), {}
    try:
        for pid in pids:
            outcomes[pid] = refetch_page(client, raw_dir, state, result, pid, space_id, force)
    finally:
        write_atomic(raw_dir / "_state.json", json.dumps(state))
    return result, outcomes


def sync_pages_attachments(
    client: ConfluenceClient, data_dir: Path, space_id: str | None, pids: list[str], candidates: list[dict] = (),
) -> AttachmentSyncResult:
    """Attachments for a partial run. For each page in `pids` read its complete attachment list (one call
    each): what it lists is processed by the normal rule. A stored attachment of that page it no longer
    lists is removed as `page_listing` only after a by-id read of the attachment: 200 and current keeps it
    (a move to another page rewrites its JSON; a move need not bump its createdAt, so the delta listing may
    never show it), 404 with a passing canary or a status other than current removes it, anything else keeps
    it and counts `unconfirmed`. Stored attachments whose page is not in the page state (deleted earlier,
    perhaps by a run that aborted before it got here) are removed as `unknown_page`. `candidates` (the delta
    attachment listing) are processed by the normal rule too. Nothing is removed for being absent from `candidates`."""
    att_state = _load_attachment_state(data_dir / "raw" / "attachments" / "_state.json")
    known = {pid: meta["space_id"] for pid, meta in _load_state(data_dir / "raw" / "_state.json").items()}
    listing = {str(a["id"]): a for a in candidates}
    maybe_gone: list[str] = []
    for pid in pids:
        try:
            items = list(client.list_page_attachments(pid))
        except NotFound:
            client.canary(space_id)  # AuthFailed: abort. Passes: this page has no readable list, so no evidence
            continue
        listed = set()
        for a in items:
            a.setdefault("pageId", pid)
            listing[str(a["id"])] = a
            listed.add(str(a["id"]))
        maybe_gone += [aid for aid, m in att_state.items() if m.get("page_id") == pid and aid not in listed]
    removals = {aid: "unknown_page" for aid, m in att_state.items() if m.get("page_id") not in known}
    unconfirmed = 0
    for aid in dict.fromkeys(maybe_gone):
        if aid in removals or (listing.get(aid) or {}).get("status") == "current":
            continue  # already going, or listed as current by a candidate or another page (a move)
        try:
            item = client.get_attachment(aid)
            if not isinstance(item, dict) or str(item.get("id")) != aid or not isinstance(item.get("status"), str):
                raise ValueError
            if item["status"] != "current":
                removals[aid] = "page_listing"
            elif isinstance(item.get("pageId"), str) and isinstance(item.get("version"), dict):
                listing[aid] = item  # current: the normal rule keeps it, and rewrites the JSON if its page changed
            else:
                raise ValueError
        except NotFound:
            client.canary(space_id)  # AuthFailed: abort. Passes: the attachment is gone at the source
            removals[aid] = "page_listing"
        except AuthFailed as e:
            if e.status_code != 403:
                raise
            client.canary(space_id)
            unconfirmed += 1
        except (httpx.HTTPError, ValueError):
            unconfirmed += 1
    current = {aid for aid, a in listing.items() if a.get("status") == "current"}
    removals = {aid: why for aid, why in removals.items() if aid not in current or why == "unknown_page"}
    result = sync_attachments(client, data_dir, known, space_id, listing=list(listing.values()), removals=removals)
    result.unconfirmed = unconfirmed
    return result


def load_drift(path: Path) -> list[str]:
    """Page ids `ingest acl` flagged. Missing or malformed file means none; ids that are not numeric are ignored."""
    try:
        ids = json.loads(path.read_text())["page_ids"]
        return sorted({i for i in ids if isinstance(i, str) and re.fullmatch(r"[0-9]+", i)})
    except (OSError, ValueError, KeyError, TypeError):
        return []


FUTURE_SLACK = timedelta(minutes=10)  # a stamp further ahead than this is a bad clock or a bad item, never a cursor


def load_crawl(path: Path) -> dict:
    """{pages_cursor, attachments_cursor, drift_sha256, drift_ok}. A cursor that is missing, unparseable or
    in the future is None (a full listing, no deletes); the future case is logged."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        data = {}
    data = data if isinstance(data, dict) else {}
    out: dict = {}
    for k in ("pages_cursor", "attachments_cursor"):
        when = parse_ts(data.get(k))
        if when and when > datetime.now(timezone.utc) + FUTURE_SLACK:
            log.warning("ingest.delta cursor_in_future key=%s", k)
            when = None
        out[k] = data[k] if when else None
    sha, ok = data.get("drift_sha256"), data.get("drift_ok")
    out["drift_sha256"] = sha if isinstance(sha, str) else None
    out["drift_ok"] = sorted({i for i in ok if isinstance(i, str) and re.fullmatch(r"[0-9]+", i)}) if isinstance(ok, list) else []
    return out


def newest(items: list[dict], old: str | None, cap: datetime | None = None) -> str | None:
    """The latest version.createdAt of `old` and the items, compared as UTC instants, returned as the
    original string. Never moves backwards. A stamp more than 10 minutes in the future is ignored (counted
    in a warning): one bad item must not push the cursor past real edits. Items later than `cap` are left out."""
    stamps = [(parse_ts((i.get("version") or {}).get("createdAt")), (i.get("version") or {}).get("createdAt")) for i in items]
    stamps = [(t, s) for t, s in stamps if t and (cap is None or t <= cap)]
    stamps.append((parse_ts(old), old))
    limit = datetime.now(timezone.utc) + FUTURE_SLACK
    future = sum(1 for t, _ in stamps if t and t > limit)
    if future:
        log.warning("ingest.delta future_timestamps count=%d", future)
    stamps = [(t, s) for t, s in stamps if t and t <= limit]
    return max(stamps, key=lambda x: x[0])[1] if stamps else None


# --- permission sync (`ingest acl`): data/acl/acl.json (acl_snapshot.v1) and data/raw/_drift.json

class AclUnreadable(Exception):
    """A permission fact could not be read for a reason that is not the token (e.g. 403 on one group's
    members with a passing canary). The run fails (exit 1) and writes nothing: a group with unknown members
    must not silently become empty."""


class PersonalSpaceRefused(Exception):
    """The scoped space is a personal space. Its readers are usually one owner, and nothing here is
    meant to index one: a config error (exit 2), nothing written."""


@dataclass
class AclResult:
    pages: int = 0
    open: int = 0
    restricted: int = 0
    missing: int = 0  # candidates omitted because their read levels could not be resolved (fail closed)
    changed: int = 0  # restrictions changed since the previous snapshot
    ancestor_mismatch: int = 0  # omitted because v1 and v2 ancestor chains disagree, or v2 was malformed
    drift: dict[str, list[str]] = field(default_factory=dict)  # kind -> page ids

    @property
    def drift_pages(self) -> list[str]:
        return sorted({p for ids in self.drift.values() for p in ids})


def _parse_level(op: object) -> list[dict] | None:
    """One read restriction object -> its entries [{type, id}], [] if unrestricted, None if it cannot be
    trusted (shape missing, truncated, or every entry lacks a usable id). Ids only: only accountId
    (user) and id (group) are ever read from an entry, so no email, name or title can be copied."""
    r = op.get("restrictions") if isinstance(op, dict) else None
    if not isinstance(r, dict):
        return None
    entries: dict[tuple[str, str], dict] = {}
    dropped = 0
    for kind, key in (("user", "accountId"), ("group", "id")):
        sub = r.get(kind)
        if not isinstance(sub, dict) or not isinstance(sub.get("results"), list):
            return None
        results = sub["results"]
        size, limit = sub.get("size", len(results)), sub.get("limit")
        # v1 `size` is the returned count, not the total, so a full page (size >= limit) may be truncated.
        if "next" in (sub.get("_links") or {}) or size != len(results) or (isinstance(limit, int) and size >= limit):
            return None  # cannot be sure the list is complete: re-read it, and if still unsure the page is omitted
        for e in results:
            ident = e.get(key) if isinstance(e, dict) else None
            if isinstance(ident, str) and ACCOUNT_ID.fullmatch(ident):
                entries[(kind, ident)] = {"type": kind, "id": ident}
            else:
                dropped += 1  # dropping an entry only narrows access
    if dropped and not entries:
        return None  # restricted to someone we cannot name: nobody may read
    return [entries[k] for k in sorted(entries)]


def _previous_hashes(path: Path) -> dict[str, str]:
    """{page_id: restrictions_hash} of the last snapshot; {} if it is missing or invalid."""
    try:
        data = json.loads(path.read_text())
        check(data, "acl_snapshot.v1")
        return {pid: p["restrictions_hash"] for pid, p in data["pages"].items()}
    except (OSError, ValueError, ValidationError):
        return {}


def sync_acl(client: ConfluenceClient, data_dir: Path, space_id: str) -> AclResult:
    """Read every permission fact first, build and validate the snapshot, and only then write: any listing
    error raises before a byte is written, so the previous acl.json stays as it was and ages out
    (retrieve fails closed on a stale snapshot). Pages that cannot be fully resolved are left out."""
    synced_at = now_iso()  # taken before the reads: the snapshot is never newer than it claims
    space = client.get_space(space_id)
    if space.get("type") == "personal":
        raise PersonalSpaceRefused(f"space {space_id} is a personal space; ingest acl will not sync it")
    if not isinstance(space.get("key"), str):
        raise NotFound("space has no key")  # cannot scope the CQL listing: fail the run, write nothing
    space_key, space_type = space["key"], str(space.get("type", ""))

    raw_dir, acl_path = data_dir / "raw", data_dir / "acl" / "acl.json"
    state = _load_state(raw_dir / "_state.json")
    att_state = _load_attachment_state(raw_dir / "attachments" / "_state.json")
    prev = _previous_hashes(acl_path)

    readers: dict[tuple[str, str], dict] = {}
    for a in client.space_permissions(space_id):
        op, who = a.get("operation") or {}, a.get("principal") or {}
        ident = who.get("id")
        if (op.get("key"), op.get("targetType")) == ("read", "space") and who.get("type") in (
            "user", "group", "access-class",
        ) and isinstance(ident, str) and ACCOUNT_ID.fullmatch(ident):
            readers[(who["type"], ident)] = {"type": who["type"], "id": ident}

    listed: dict[str, dict] = {}
    not_current: set[str] = set()  # a trashed page the search index still lists: never a candidate
    for item in client.list_content_acl(space_key):
        pid = str(item["id"])
        if (item.get("space") or {}).get("key") != space_key:
            continue  # other space or no space shown: not listed; if ingest knows it, get_content below decides
        if item.get("status", "current") == "current":
            listed[pid] = item
        else:
            not_current.add(pid)

    def fallback_level(pid: str) -> list[dict] | None:
        try:
            data = client.get_restrictions(pid)
        except NotFound:
            return None
        except AuthFailed as e:
            if e.status_code == 403:
                client.canary(space_id)  # AuthFailed if the token is what broke; else just this page
                return None
            raise
        read = next((r for r in data.get("results", []) if isinstance(r, dict) and r.get("operation") == "read"), None)
        return _parse_level(read)

    own: dict[str, list[dict] | None] = {}

    def level_of(pid: str) -> list[dict] | None:
        if pid not in own:
            item = listed.get(pid)
            level = _parse_level(((item or {}).get("restrictions") or {}).get("read")) if item else None
            own[pid] = level if level is not None else fallback_level(pid)
        return own[pid]

    result = AclResult()
    infos: dict[str, dict] = dict(listed)
    for pid in _in_scope(state, space_id):
        if pid in listed or pid in not_current:
            continue
        try:  # in state but not in the CQL result: trashed, moved, or just not indexed yet
            info = client.get_content(pid)
        except NotFound:
            continue  # gone: absent from the snapshot, flagged below as drift
        except AuthFailed as e:
            if e.status_code != 403:
                raise
            client.canary(space_id)
            result.missing += 1
            continue
        if info.get("status", "current") == "current" and (info.get("space") or {}).get("key") == space_key:
            infos[pid] = info  # trashed or moved out of the space: left out, flagged below as drift

    pages: dict[str, dict] = {}
    for pid, info in sorted(infos.items()):
        ancestors = info.get("ancestors")
        version = (info.get("version") or {}).get("number")
        if not re.fullmatch(r"[0-9]+", pid) or not isinstance(ancestors, list) or not isinstance(version, int) or version < 1:
            result.missing += 1
            continue
        # The chain is v1 `expand=ancestors`, which may omit Cloud folders (their restrictions would then be
        # missed: fail-open). Guard: the v2 `pages/{id}/ancestors` chain must have the same id set and only
        # `page` types, else the page is omitted. An element we cannot name is never skipped: dropping an
        # ancestor could widen access.
        if not all(isinstance(a, dict) and isinstance(a.get("id"), str) for a in ancestors):
            result.missing += 1
            continue
        try:
            v2 = client.get_ancestors_v2(pid)
        except NotFound:
            log.warning("acl.ancestors_v2_not_found page=%s", pid)
            result.missing += 1
            continue
        except AuthFailed as e:
            if e.status_code != 403:
                raise
            client.canary(space_id)  # AuthFailed if the token is what broke; else just this page
            log.warning("acl.ancestors_v2_forbidden page=%s", pid)
            result.missing += 1
            continue
        except ValueError:
            v2 = None
        if v2 is None or not all(isinstance(a, dict) and isinstance(a.get("id"), str) for a in v2):
            log.warning("acl.ancestor_mismatch page=%s reason=malformed", pid)
            result.ancestor_mismatch += 1
            result.missing += 1
            continue
        v1_ids = {a["id"] for a in ancestors}
        v2_ids = {a["id"] for a in v2}
        if v1_ids != v2_ids or any(a.get("type") != "page" for a in v2):
            log.warning("acl.ancestor_mismatch page=%s v1=%d v2=%d non_page=%d", pid, len(v1_ids), len(v2_ids),
                        sum(1 for a in v2 if a.get("type") != "page"))
            result.ancestor_mismatch += 1
            result.missing += 1
            continue
        levels, ok = [], True
        for ident in [a["id"] for a in ancestors] + [pid]:
            level = level_of(ident)
            if level is None:
                ok = False
                break
            if level:
                levels.append(level)
        if not ok:
            result.missing += 1
            continue
        digest = hashlib.sha256(json.dumps(levels, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        pages[pid] = {"space_id": space_id, "version": version, "restrictions_hash": digest, "read_levels": levels}

    referenced = {r["id"] for r in readers.values() if r["type"] == "group"}
    referenced |= {e["id"] for p in pages.values() for lv in p["read_levels"] for e in lv if e["type"] == "group"}
    groups: dict[str, dict] = {}
    for gid in sorted(referenced):
        try:
            members = {
                u["accountId"] for u in client.group_members(gid)
                if isinstance(u, dict) and isinstance(u.get("accountId"), str) and ACCOUNT_ID.fullmatch(u["accountId"])
            }  # anything else is skipped: fewer members only narrows access
        except NotFound:
            members = set()  # a deleted group grants nothing
        except AuthFailed as e:
            if e.status_code == 403:
                client.canary(space_id)  # AuthFailed (exit 3) if the token broke
                raise AclUnreadable() from None  # a permission gap on this group: fail, but not auth_failed
            raise
        groups[gid] = {"members": sorted(members)}

    att_listing = list(client.list_attachments())

    snapshot = {
        "schema_version": 1, "synced_at": synced_at, "scope": {"space_ids": [space_id]},
        "spaces": {space_id: {"type": space_type, "readers": sorted(readers.values(), key=lambda r: (r["type"], r["id"]))}},
        "pages": pages, "groups": groups,
    }
    check(snapshot, "acl_snapshot.v1")

    result.pages = len(pages)
    result.restricted = sum(1 for p in pages.values() if p["read_levels"])
    result.open = result.pages - result.restricted
    result.changed = sum(1 for pid, p in pages.items() if pid in prev and prev[pid] != p["restrictions_hash"])
    in_state = set(_in_scope(state, space_id))
    drift = {
        "new": [p for p in pages if p not in state],
        "version_mismatch": [p for p, meta in pages.items() if p in state and state[p].get("version") != meta["version"]],
        "gone": sorted(in_state - set(pages)),
    }
    current_att = {str(a["id"]) for a in att_listing if a.get("status") == "current"}
    if current_att:  # an empty listing is an API problem, not "every attachment vanished" (same rule as ingest full)
        drift["attachment_vanished"] = sorted({
            str(att_state[a]["page_id"]) for a in _in_scope(att_state, space_id)
            if a not in current_att and att_state[a].get("page_id")
        })
    result.drift = {k: sorted(v) for k, v in drift.items() if v}

    # Writes last. _drift.json first: if the run dies between the two, the old acl.json ages out and the
    # next run repeats both. acl.json is the commit point.
    write_atomic(raw_dir / "_drift.json", json.dumps({"page_ids": result.drift_pages}))
    write_atomic(acl_path, json.dumps(snapshot))
    return result
