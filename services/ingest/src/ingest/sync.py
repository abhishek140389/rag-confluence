"""Incremental sync: only pages whose version changed are fetched with body."""
from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from rag_common import check, contracts_dir, write_atomic

from .client import AttachmentDownloadError, AttachmentTooLarge, ConfluenceClient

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


@dataclass
class SyncResult:
    changed: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: int = 0


@dataclass
class AttachmentSyncResult:
    listed: int = 0
    kept: int = 0
    downloaded: int = 0
    unchanged: int = 0
    skipped_type: int = 0
    skipped_size: int = 0
    skipped_unknown_page: int = 0
    deleted: list[str] = field(default_factory=list)


class ChangedPagesLoader(BaseLoader):
    """LangChain loader plus what ConfluenceLoader lacks: cheap version listing, skips pages that
    are still fresh, and remembers every id it saw (for delete detection). Yields one Document per
    changed page: page_content = storage-format body, metadata = the raw_page contract fields."""

    def __init__(
        self,
        client: ConfluenceClient,
        is_fresh: Callable[[str, int], bool],
        space_id: str | None = None,
    ) -> None:
        self.client, self.is_fresh, self.space_id = client, is_fresh, space_id
        self.seen: set[str] = set()
        self.unchanged = 0

    def lazy_load(self) -> Iterator[Document]:
        self.seen, self.unchanged = set(), 0
        for meta in self.client.list_page_versions(self.space_id):
            pid, version = str(meta["id"]), int(meta["version"]["number"])
            self.seen.add(pid)
            if self.is_fresh(pid, version):
                self.unchanged += 1
                continue
            page = self.client.get_page(pid)
            yield Document(
                page_content=page["body"]["storage"]["value"],
                metadata={
                    "id": pid,
                    "title": page["title"],
                    "space_id": str(page["spaceId"]),
                    "version": int(page["version"]["number"]),
                    "url": self.client.page_url(page),
                },
            )


def _load_state(path: Path) -> dict[str, dict]:
    """{page_id: {"version": int, "space_id": str}}. The old {id: version} format is dropped,
    which just means one full refetch."""
    state = json.loads(path.read_text()) if path.exists() else {}
    return state if all(isinstance(v, dict) for v in state.values()) else {}


def sync(client: ConfluenceClient, data_dir: Path, space_id: str | None = None) -> SyncResult:
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    state_path = raw_dir / "_state.json"
    state = _load_state(state_path)

    loader = ChangedPagesLoader(
        client,
        lambda pid, v: state.get(pid, {}).get("version") == v and (raw_dir / f"{pid}.json").exists(),
        space_id,
    )
    result = SyncResult()
    for doc in loader.lazy_load():
        record = {"schema_version": 1, **doc.metadata, "body_storage": doc.page_content}
        check(record, "raw_page.v1")
        write_atomic(raw_dir / f"{record['id']}.json", json.dumps(record, ensure_ascii=False))
        state[record["id"]] = {"version": record["version"], "space_id": record["space_id"]}
        result.changed.append(record["id"])
    result.unchanged = loader.unchanged

    # Only pages in the scope we just listed can be judged deleted: a space-filtered run says
    # nothing about other spaces. An empty listing is treated as an API problem, not a mass delete.
    gone = [p for p in state if p not in loader.seen and (space_id is None or state[p]["space_id"] == space_id)]
    if gone and not loader.seen:
        log.warning("listing returned no pages; skipping deletion of %d pages", len(gone))
        gone = []
    for pid in gone:
        (raw_dir / f"{pid}.json").unlink(missing_ok=True)
        del state[pid]
        result.deleted.append(pid)
        with (raw_dir / "_deleted.jsonl").open("a") as f:
            f.write(json.dumps({"id": pid}) + "\n")

    write_atomic(state_path, json.dumps(state))
    log.info(
        "sync changed=%d deleted=%d unchanged=%d",
        len(result.changed), len(result.deleted), result.unchanged,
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
) -> AttachmentSyncResult:
    """Mirrors sync()'s invariant (decision 7): after this run, the set of <id>.json/<id>.bin
    pairs in data/raw/attachments equals the set of listed attachments that are current, on a
    known page, of a supported type, and within the size cap. Anything else with files is removed
    and logged to _deleted.jsonl. known_page_ids is the pages ingest already has synced (read from
    data/raw/_state.json by the caller): a `{page_id: space_id}` mapping if deletion scoping by
    space is wanted (mirrors sync()'s own space scoping exactly), or a bare set of ids (deletion
    is then scoped to `space_id` only via the caller not passing one — every attachment is then
    treated as in scope). An attachment on an unsynced page is skipped as unknown_page rather than
    silently indexed or crashing."""
    page_space_of: dict[str, str] = known_page_ids if isinstance(known_page_ids, dict) else {}
    att_dir = data_dir / "raw" / "attachments"
    att_dir.mkdir(parents=True, exist_ok=True)
    state_path = att_dir / "_state.json"
    state = _load_attachment_state(state_path)

    result = AttachmentSyncResult()
    seen: set[str] = set()
    skipped: list[dict] = []

    for att in client.list_attachments():
        if att.get("status") != "current":
            continue
        result.listed += 1
        aid = str(att["id"])
        page_id = str(att["pageId"]) if att.get("pageId") else None
        media_type = _normalise_media_type(att.get("mediaType", ""))
        file_size = int(att.get("fileSize") or 0)
        seen.add(aid)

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
            (att_dir / f"{aid}.json").unlink(missing_ok=True)
            (att_dir / f"{aid}.bin").unlink(missing_ok=True)
            state.pop(aid, None)
            continue

        result.kept += 1
        version = int(att["version"]["number"])
        fresh = (
            state.get(aid, {}).get("version") == version
            and (att_dir / f"{aid}.json").exists()
            and (att_dir / f"{aid}.bin").exists()
        )
        if fresh:
            result.unchanged += 1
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
            (att_dir / f"{aid}.json").unlink(missing_ok=True)
            (att_dir / f"{aid}.bin").unlink(missing_ok=True)
            state.pop(aid, None)
            continue
        except AttachmentDownloadError as e:
            # Any non-2xx (403 from the media host, a 5xx that survives retries, 404/410 after
            # retries) is a soft skip, not a run-aborting raise: one bad attachment must not lose
            # the whole run's progress (state, other attachments) the way an uncaught exception
            # would. AttachmentDownloadError carries only the status code, never a URL/token.
            skipped.append({
                "id": aid, "page_id": page_id, "media_type": media_type,
                "file_size": file_size, "reason": f"download_failed:{e.status_code}",
            })
            result.kept -= 1
            # Mirrors the too-large/unsupported-type skip paths above: a stale download must not
            # be left on disk just because this run's retry failed for an unrelated reason (e.g. a
            # re-download forced by a version bump that then 404s never gets its old files pruned
            # here, since it's already out of state and the normal deletion pass never looks for it).
            (att_dir / f"{aid}.json").unlink(missing_ok=True)
            (att_dir / f"{aid}.bin").unlink(missing_ok=True)
            state.pop(aid, None)
            continue

        sha256 = hashlib.sha256(data).hexdigest()
        record = {
            "schema_version": 1,
            "id": aid,
            "page_id": page_id,
            "title": att.get("title", ""),
            "media_type": media_type,
            "version": version,
            "size": len(data),
            "sha256": sha256,
        }
        check(record, "raw_attachment.v1")
        write_atomic(att_dir / f"{aid}.bin", data)  # bytes before the record, so a record never
        write_atomic(att_dir / f"{aid}.json", json.dumps(record, ensure_ascii=False))  # points at missing bytes
        state[aid] = {
            "version": version, "page_id": page_id, "sha256": sha256,
            "space_id": page_space_of.get(page_id),
        }
        result.downloaded += 1

    # Deletion mirrors sync()'s scoping exactly: an attachment is gone only if it's not in the
    # current listing and its recorded page's space is in scope for this run. A space-filtered
    # run says nothing about attachments on pages in other spaces.
    gone = [
        a for a in state
        if a not in seen and (space_id is None or state[a].get("space_id") == space_id)
    ]
    if gone and not seen:
        log.warning("attachment listing returned nothing; skipping deletion of %d attachments", len(gone))
        gone = []
    deleted_path = att_dir / "_deleted.jsonl"
    for aid in gone:
        (att_dir / f"{aid}.json").unlink(missing_ok=True)
        (att_dir / f"{aid}.bin").unlink(missing_ok=True)
        del state[aid]
        result.deleted.append(aid)
        with deleted_path.open("a") as f:
            f.write(json.dumps({"id": aid}) + "\n")

    write_atomic(state_path, json.dumps(state))
    write_atomic(att_dir / "_skipped.jsonl", "".join(json.dumps(s) + "\n" for s in skipped))
    log.info(
        "attachments listed=%d kept=%d downloaded=%d unchanged=%d "
        "skipped_type=%d skipped_size=%d skipped_unknown_page=%d deleted=%d",
        result.listed, result.kept, result.downloaded, result.unchanged,
        result.skipped_type, result.skipped_size, result.skipped_unknown_page, len(result.deleted),
    )
    return result
