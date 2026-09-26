"""Incremental sync: only pages whose version changed are fetched with body."""
from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from rag_common import ValidationError, check, contracts_dir, write_atomic

from .client import AttachmentDownloadError, AttachmentTooLarge, ConfluenceClient, NotFound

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
            yield Document(
                page_content=page["body"]["storage"]["value"],
                metadata={
                    "id": pid,
                    "title": page["title"],
                    "space_id": str(page["spaceId"]),
                    "version": int(page["version"]["number"]),
                    "url": self.client.page_url(page),
                    "edited_at": page["version"].get("createdAt"),  # popped by the caller, not in raw_page
                },
            )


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
) -> SyncResult:
    """`listing` is the pre-fetched page listing (`ingest full` fetches it first so the guard can run
    before any write). Without it, sync lists and guards itself."""
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    state_path = raw_dir / "_state.json"
    state = _load_state(state_path)
    if listing is None:
        listing = list(client.list_page_versions(space_id))
    gone = _gone_pages(state, listing, space_id)
    if refused := _guard("pages", gone, len(_in_scope(state, space_id)), allow_mass_delete):
        raise refused
    result = SyncResult()

    def is_fresh(meta: dict) -> bool:
        pid = str(meta["id"])
        have = state.get(pid, {})
        return (
            have.get("version") == int(meta["version"]["number"])
            and have.get("title") == meta.get("title")
            and have.get("space_id") == str(meta["spaceId"])
            and (raw_dir / f"{pid}.json").exists()
        )

    def on_gone(pid: str) -> None:
        _delete_confirmed(raw_dir, state, result, pid, "confirmed_404")
        result.gone_404.append(pid)

    loader = ChangedPagesLoader(client, is_fresh, space_id, listing, on_gone)
    for doc in loader.lazy_load():
        meta = dict(doc.metadata)
        edited_at = meta.pop("edited_at", None)
        record = {"schema_version": 1, **meta, "body_storage": doc.page_content}
        check(record, "raw_page.v1")
        pid = record["id"]
        if state.get(pid, {}).get("version") != record["version"]:
            if edited_at:
                result.changed_pages.append(
                    {"page_id": pid, "version": record["version"], "edited_at": edited_at}
                )
            else:
                log.warning("page %s version %d has no version.createdAt", pid, record["version"])
        write_atomic(raw_dir / f"{pid}.json", json.dumps(record, ensure_ascii=False))
        state[pid] = {"version": record["version"], "space_id": record["space_id"], "title": record["title"]}
        result.changed.append(pid)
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
    unknown_page cascades from a confirmed page delete, which the page guard already bounds."""
    page_space_of: dict[str, str] = known_page_ids if isinstance(known_page_ids, dict) else {}
    att_dir = data_dir / "raw" / "attachments"
    att_dir.mkdir(parents=True, exist_ok=True)
    state_path = att_dir / "_state.json"
    state = _load_attachment_state(state_path)

    if listing is None:
        listing = list(client.list_attachments())
    gone = _gone_attachments(state, listing, space_id)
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

    write_atomic(state_path, json.dumps(state))
    write_atomic(att_dir / "_skipped.jsonl", "".join(json.dumps(s) + "\n" for s in skipped))
    log.info(
        "attachments listed=%d kept=%d downloaded=%d unchanged=%d rewritten=%d "
        "skipped_type=%d skipped_size=%d skipped_unknown_page=%d download_failed=%d deleted=%d",
        result.listed, result.kept, result.downloaded, result.unchanged, result.rewritten,
        result.skipped_type, result.skipped_size, result.skipped_unknown_page,
        result.download_failed, len(result.deleted),
    )
    return result
