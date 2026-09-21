"""Incremental sync: only pages whose version changed are fetched with body."""
from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from jsonschema import validate
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from .client import ConfluenceClient

log = logging.getLogger("ingest")

SCHEMA_PATH = Path(__file__).resolve().parents[4] / "contracts" / "raw_page.v1.schema.json"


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


def sync(client: ConfluenceClient, data_dir: Path, space_id: str | None = None) -> SyncResult:
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    state_path = raw_dir / "_state.json"
    state: dict[str, int] = json.loads(state_path.read_text()) if state_path.exists() else {}
    schema = json.loads(SCHEMA_PATH.read_text())

    loader = ChangedPagesLoader(
        client,
        lambda pid, v: state.get(pid) == v and (raw_dir / f"{pid}.json").exists(),
        space_id,
    )
    result = SyncResult()
    for doc in loader.lazy_load():
        record = {"schema_version": 1, **doc.metadata, "body_storage": doc.page_content}
        validate(record, schema)
        (raw_dir / f"{record['id']}.json").write_text(json.dumps(record, ensure_ascii=False))
        state[record["id"]] = record["version"]
        result.changed.append(record["id"])
    result.unchanged = loader.unchanged

    # deletions only detectable on a full listing; scope by space when filtered
    for pid in [p for p in state if p not in loader.seen]:
        (raw_dir / f"{pid}.json").unlink(missing_ok=True)
        del state[pid]
        result.deleted.append(pid)
        with (raw_dir / "_deleted.jsonl").open("a") as f:
            f.write(json.dumps({"id": pid}) + "\n")

    state_path.write_text(json.dumps(state))
    log.info(
        "sync changed=%d deleted=%d unchanged=%d",
        len(result.changed), len(result.deleted), result.unchanged,
    )
    return result
