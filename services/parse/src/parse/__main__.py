import json
import logging
import os
from pathlib import Path

from jsonschema import validate
from langchain_core.documents import Document

from .storage import StorageToSections

META = ("id", "title", "space_id", "version", "url")

CONTRACTS = Path(__file__).resolve().parents[4] / "contracts"


def run(data_dir: Path) -> tuple[int, int]:
    """Parse every raw page. Returns (parsed, removed). Removes parsed files whose raw is gone."""
    raw_dir, out_dir = data_dir / "raw", data_dir / "parsed"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_schema = json.loads((CONTRACTS / "raw_page.v1.schema.json").read_text())
    out_schema = json.loads((CONTRACTS / "parsed_page.v1.schema.json").read_text())

    transformer = StorageToSections()
    live = set()
    for f in sorted(raw_dir.glob("[0-9]*.json")):
        raw = json.loads(f.read_text())
        validate(raw, raw_schema)
        live.add(f.name)
        doc = Document(page_content=raw["body_storage"], metadata={k: raw[k] for k in META})
        parsed = {
            "schema_version": 1,
            **doc.metadata,
            "sections": [
                {"heading_path": d.metadata["heading_path"], "markdown": d.page_content}
                for d in transformer.transform_documents([doc])
            ],
        }
        validate(parsed, out_schema)
        (out_dir / f.name).write_text(json.dumps(parsed, ensure_ascii=False))

    removed = 0
    for f in out_dir.glob("*.json"):
        if f.name not in live:
            f.unlink()
            removed += 1
    return len(live), removed


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    n, r = run(Path(os.environ.get("DATA_DIR", "data")))
    logging.getLogger("parse").info("parsed=%d removed=%d", n, r)
