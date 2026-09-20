"""Incremental sync: only pages whose version changed are fetched with body."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from jsonschema import validate

from .client import ConfluenceClient

log = logging.getLogger("ingest")

SCHEMA_PATH = Path(__file__).resolve().parents[4] / "contracts" / "raw_page.v1.schema.json"


@dataclass
class SyncResult:
    changed: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: int = 0


def sync(client: ConfluenceClient, data_dir: Path, space_id: str | None = None) -> SyncResult:
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    state_path = raw_dir / "_state.json"
    state: dict[str, int] = json.loads(state_path.read_text()) if state_path.exists() else {}
    schema = json.loads(SCHEMA_PATH.read_text())

    result = SyncResult()
    seen: set[str] = set()

    for meta in client.list_page_versions(space_id):
        pid, version = str(meta["id"]), int(meta["version"]["number"])
        seen.add(pid)
        if state.get(pid) == version and (raw_dir / f"{pid}.json").exists():
            result.unchanged += 1
            continue
        page = client.get_page(pid)
        record = {
            "schema_version": 1,
            "id": pid,
            "title": page["title"],
            "space_id": str(page["spaceId"]),
            "version": int(page["version"]["number"]),
            "url": client.page_url(page),
            "body_storage": page["body"]["storage"]["value"],
        }
        validate(record, schema)
        (raw_dir / f"{pid}.json").write_text(json.dumps(record, ensure_ascii=False))
        state[pid] = record["version"]
        result.changed.append(pid)

    # deletions only detectable on a full listing; scope by space when filtered
    for pid in [p for p in state if p not in seen]:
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
