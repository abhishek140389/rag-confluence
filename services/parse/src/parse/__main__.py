import json
import logging
import os
from pathlib import Path

from langchain_core.documents import Document
from rag_common import check, prune, write_atomic
from rag_common.redact import redact

from .storage import StorageToSections

META = ("id", "title", "space_id", "version", "url")
log = logging.getLogger("parse")


def _redact_section(section: dict) -> dict:
    """Redact both the text and the heading path (a heading could itself carry a secret)."""
    markdown, found_md = redact(section["markdown"])
    heading_path, found_hp = [], []
    for h in section["heading_path"]:
        clean, f = redact(h)
        heading_path.append(clean)
        found_hp += f
    return {"heading_path": heading_path, "markdown": markdown}, found_md + found_hp


def run(data_dir: Path) -> tuple[int, int]:
    """Parse every raw page. Returns (parsed, removed). Removes parsed files whose raw is gone.
    Every section is redacted before it is written (see rag_common.redact); never logs a value."""
    raw_dir, out_dir = data_dir / "raw", data_dir / "parsed"
    out_dir.mkdir(parents=True, exist_ok=True)

    transformer = StorageToSections()
    live = set()
    for f in sorted(raw_dir.glob("[0-9]*.json")):
        raw = json.loads(f.read_text())
        check(raw, "raw_page.v1")
        live.add(f.name)
        # The title also flows through unchanged into chunk.v1's title column and pgvector, so it
        # needs its own redaction pass; each section's heading_path[0] is redacted separately below
        # and kept in sync with this so the two copies never disagree.
        title, redacted_kinds = redact(raw["title"])
        meta = {k: raw[k] for k in META}
        meta["title"] = title
        doc = Document(page_content=raw["body_storage"], metadata=meta)
        sections = []
        for d in transformer.transform_documents([doc]):
            section, found = _redact_section({"heading_path": d.metadata["heading_path"], "markdown": d.page_content})
            sections.append(section)
            redacted_kinds += found
        parsed = {"schema_version": 1, **doc.metadata, "sections": sections}
        check(parsed, "parsed_page.v1")
        write_atomic(out_dir / f.name, json.dumps(parsed, ensure_ascii=False))
        if redacted_kinds:
            log.info("redacted=%d kinds=%s page=%s", len(redacted_kinds), sorted(set(redacted_kinds)), raw["id"])

    removed = prune(out_dir, live)
    return len(live), removed


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    n, r = run(Path(os.environ.get("DATA_DIR", "data")))
    log.info("parsed=%d removed=%d", n, r)
