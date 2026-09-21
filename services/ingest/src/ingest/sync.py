"""Incremental sync: only pages whose version changed are fetched with body."""
from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from rag_common import check, write_atomic

from .client import ConfluenceClient

log = logging.getLogger("ingest")


@dataclass
class SyncResult:
    changed: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: int = 0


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
