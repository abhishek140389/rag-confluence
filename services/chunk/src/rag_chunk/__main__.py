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


def chunk_page(page: dict, splitter: RecursiveCharacterTextSplitter) -> list[dict]:
    """One parsed page -> chunk records. Sections are split separately so a chunk never
    crosses a heading. chunk_id = page_id:section_idx:chunk_idx (stable across runs)."""
    docs = [
        Document(page_content=s["markdown"], metadata={"heading_path": s["heading_path"], "section_idx": i})
        for i, s in enumerate(page["sections"])
    ]
    next_idx: dict[int, int] = {}
    chunks = []
    for d in splitter.split_documents(docs):
        sec = d.metadata["section_idx"]
        idx = next_idx.get(sec, 0)
        next_idx[sec] = idx + 1
        chunks.append({
            "schema_version": 1,
            "chunk_id": f"{page['id']}:{sec}:{idx}",
            "page_id": page["id"],
            **{k: page[k] for k in META},
            "heading_path": d.metadata["heading_path"],
            "section_idx": sec,
            "chunk_idx": idx,
            "text": d.page_content,
        })
    return chunks


def run(
    data_dir: Path, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
) -> tuple[int, int]:
    """Chunk every parsed page. Returns (chunks_written, files_removed).
    Removes chunk files whose parsed page is gone."""
    in_dir, out_dir = data_dir / "parsed", data_dir / "chunks"
    out_dir.mkdir(parents=True, exist_ok=True)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    live: set[str] = set()
    sizes: list[int] = []
    for f in sorted(in_dir.glob("[0-9]*.json")):
        page = json.loads(f.read_text())
        check(page, "parsed_page.v1")
        if page["id"] != f.stem:  # output is named by id; a mismatch would strand stale chunks
            raise ValueError(f"{f.name} contains page id {page['id']}")
        chunks = chunk_page(page, splitter)
        for c in chunks:
            check(c, "chunk.v1")
            sizes.append(len(c["text"]))
        name = f"{page['id']}.jsonl"
        write_atomic(out_dir / name, "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks))
        live.add(name)

    removed = prune(out_dir, live, "*.jsonl")
    log.info(
        "chunk chunks=%d pages=%d removed=%d avg_chars=%d max_chars=%d",
        len(sizes), len(live), removed, sum(sizes) // max(len(sizes), 1), max(sizes, default=0),
    )
    return len(sizes), removed


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(Path(os.environ.get("DATA_DIR", "data")))
