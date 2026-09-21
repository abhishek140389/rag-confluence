import json
import logging
import os
from pathlib import Path

from langchain_core.documents import Document
from rag_common import check, prune, write_atomic

from .storage import StorageToSections

META = ("id", "title", "space_id", "version", "url")


def run(data_dir: Path) -> tuple[int, int]:
    """Parse every raw page. Returns (parsed, removed). Removes parsed files whose raw is gone."""
    raw_dir, out_dir = data_dir / "raw", data_dir / "parsed"
    out_dir.mkdir(parents=True, exist_ok=True)

    transformer = StorageToSections()
    live = set()
    for f in sorted(raw_dir.glob("[0-9]*.json")):
        raw = json.loads(f.read_text())
        check(raw, "raw_page.v1")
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
        check(parsed, "parsed_page.v1")
        write_atomic(out_dir / f.name, json.dumps(parsed, ensure_ascii=False))

    removed = prune(out_dir, live)
    return len(live), removed


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    n, r = run(Path(os.environ.get("DATA_DIR", "data")))
    logging.getLogger("parse").info("parsed=%d removed=%d", n, r)
