"""parsed pages -> chunks (contract chunk v1).

Cheap and deterministic, so every run rechunks every page. The expensive stage to make
incremental is embed, which diffs on chunk_id + text."""
import json
import logging
import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag_common import check, prune, write_atomic

# ~1200 chars is ~300 tokens for English prose; bge-small reads at most 512 tokens (1600 chars overshot on 2 of 40 real chunks).
# Token-exact length comes with the embed stage, which owns the tokenizer.
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
META = ("title", "space_id", "version", "url")

log = logging.getLogger("chunk")
_REDACTED = "[REDACTED:"


def _sections_contain_redaction(sections: list[dict]) -> bool:
    return any(
        _REDACTED in value
        for section in sections
        for value in [*section["heading_path"], section["markdown"]]
    )


def _page_has_redaction(page: dict, attachments: list[dict]) -> bool:
    if _REDACTED in page["title"] or _REDACTED in page["url"]:
        return True
    return _sections_contain_redaction(page["sections"]) or any(
        _REDACTED in attachment["title"] or _sections_contain_redaction(attachment["sections"])
        for attachment in attachments
    )


def _redaction_sentinel(page: dict) -> dict:
    """Replace a page containing any redacted field with one non-content search record.

    The stable first chunk id causes embed to replace this page's previous vectors and delete its
    stale chunks. Answer suppresses the marker-bearing sentinel before prompts or citations.
    """
    return {
        "schema_version": 1,
        "chunk_id": f"{page['id']}:0:0",
        "page_id": page["id"],
        **{k: page[k] for k in META},
        # Never retain source-identifying fields on the suppression record.
        "title": "",
        "url": "",
        "heading_path": ["[REDACTED:page-content]"],
        "section_idx": 0,
        "chunk_idx": 0,
        "text": "[REDACTED:page-content]",
    }


def _split_sections(
    sections: list[dict], id_prefix: str, page: dict, splitter: RecursiveCharacterTextSplitter,
    heading_prefix: list[str] | None = None,
) -> list[dict]:
    """Sections -> chunk records for one page or one attachment. Sections are split separately
    so a chunk never crosses a heading. chunk_id = id_prefix:section_idx:chunk_idx (stable
    across runs). heading_prefix (the page title) is prepended for attachment sections so a
    citation shows which page and file a chunk came from."""
    docs = [
        Document(
            page_content=s["markdown"],
            metadata={"heading_path": (heading_prefix or []) + s["heading_path"], "section_idx": i},
        )
        for i, s in enumerate(sections)
    ]
    next_idx: dict[int, int] = {}
    chunks = []
    for d in splitter.split_documents(docs):
        sec = d.metadata["section_idx"]
        idx = next_idx.get(sec, 0)
        next_idx[sec] = idx + 1
        chunks.append({
            "schema_version": 1,
            "chunk_id": f"{id_prefix}:{sec}:{idx}",
            "page_id": page["id"],
            **{k: page[k] for k in META},
            "heading_path": d.metadata["heading_path"],
            "section_idx": sec,
            "chunk_idx": idx,
            "text": d.page_content,
        })
    return chunks


def chunk_page(page: dict, splitter: RecursiveCharacterTextSplitter) -> list[dict]:
    """One parsed page -> chunk records. chunk_id = page_id:section_idx:chunk_idx."""
    return _split_sections(page["sections"], page["id"], page, splitter)


def chunk_attachment(page: dict, attachment: dict, splitter: RecursiveCharacterTextSplitter) -> list[dict]:
    """One extracted attachment (belonging to `page`) -> chunk records, filed under the parent
    page's metadata (title/space_id/version/url) since a citation opens the page, not the file.
    chunk_id = page_id:att_id:section_idx:chunk_idx."""
    return _split_sections(
        attachment["sections"], f"{page['id']}:{attachment['id']}", page, splitter,
        heading_prefix=[page["title"]],
    )


def load_attachments(data_dir: Path) -> dict[str, list[dict]]:
    """Extracted attachments grouped by page_id, in numeric attachment-id order (att9 before
    att10). Missing data/extracted means "no attachments" (identical output to before extract
    existed)."""
    ext_dir = data_dir / "extracted"
    by_page: dict[str, list[dict]] = {}
    if not ext_dir.is_dir():
        return by_page
    files = sorted(ext_dir.glob("att[0-9]*.json"), key=lambda f: int(f.stem[len("att"):]))
    for f in files:
        att = json.loads(f.read_text())
        check(att, "extracted_attachment.v2")
        if att["id"] != f.stem:  # output is named by id; a mismatch would strand stale chunks
            raise ValueError(f"{f.name} contains attachment id {att['id']}")
        by_page.setdefault(att["page_id"], []).append(att)
    return by_page


def run(
    data_dir: Path, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
) -> tuple[int, int]:
    """Chunk every parsed page. Returns (chunks_written, files_removed).
    Removes chunk files whose parsed page is gone."""
    in_dir, out_dir = data_dir / "parsed", data_dir / "chunks"
    out_dir.mkdir(parents=True, exist_ok=True)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    attachments_by_page = load_attachments(data_dir)

    live: set[str] = set()
    sizes: list[int] = []
    attachment_chunk_count = 0
    redacted_pages_suppressed = 0
    for f in sorted(in_dir.glob("[0-9]*.json")):
        page = json.loads(f.read_text())
        check(page, "parsed_page.v1")
        if page["id"] != f.stem:  # output is named by id; a mismatch would strand stale chunks
            raise ValueError(f"{f.name} contains page id {page['id']}")
        attachments = attachments_by_page.pop(page["id"], [])
        if _page_has_redaction(page, attachments):
            # No section from this page may remain searchable: otherwise a clean sibling chunk
            # could identify a page whose other section contains redacted credentials.
            chunks = [_redaction_sentinel(page)]
            redacted_pages_suppressed += 1
        else:
            chunks = chunk_page(page, splitter)
            for att in attachments:
                att_chunks = chunk_attachment(page, att, splitter)
                attachment_chunk_count += len(att_chunks)
                chunks += att_chunks  # page's own chunks first, then its attachments' chunks
        for c in chunks:
            check(c, "chunk.v1")
            sizes.append(len(c["text"]))
        name = f"{page['id']}.jsonl"
        write_atomic(out_dir / name, "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks))
        live.add(name)

    # Attachments left over belong to a page that has no parsed file (deleted, or on a page
    # outside sync scope). Skipped rather than crashing the run; counted for the log line.
    orphan_attachments = sum(len(v) for v in attachments_by_page.values())

    removed = prune(out_dir, live, "*.jsonl")
    log.info(
        "chunk chunks=%d pages=%d removed=%d avg_chars=%d max_chars=%d attachment_chunks=%d orphan_attachments=%d redacted_pages_suppressed=%d",
        len(sizes), len(live), removed, sum(sizes) // max(len(sizes), 1), max(sizes, default=0),
        attachment_chunk_count, orphan_attachments, redacted_pages_suppressed,
    )
    return len(sizes), removed


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(Path(os.environ.get("DATA_DIR", "data")))
