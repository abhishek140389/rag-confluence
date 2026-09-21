"""chunks -> vector store. pgvector in production, any LangChain VectorStore in tests.

Incremental per page: a page is re-embedded only if its chunk file (or the model) changed.
Changed pages are deleted then re-added, never upserted in place: the pgvector upsert only
rewrites text and vector, so a same-id chunk would keep stale metadata."""
import hashlib
import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from rag_common import check, write_atomic

MODEL = "BAAI/bge-small-en-v1.5"  # 384 dims, reads at most 512 tokens
MAX_TOKENS = 512
TABLE = "chunks"
# Columns filterable in SQL (space filter now, permissions later). Everything else, including
# heading_path, goes into the store's JSON metadata column.
COLUMNS = (("page_id", "TEXT"), ("space_id", "TEXT"), ("version", "INTEGER"), ("url", "TEXT"), ("title", "TEXT"))

log = logging.getLogger("embed")


@dataclass
class EmbedResult:
    pages_embedded: int = 0
    pages_skipped: int = 0
    pages_deleted: int = 0
    chunks: int = 0
    over_limit: int = 0
    max_tokens: int = 0


def embed_text(chunk: dict) -> str:
    """Heading breadcrumb + text. This one string is embedded, stored and keyword-indexed,
    so meaning search and keyword search see the same words."""
    return " > ".join(chunk["heading_path"]) + "\n\n" + chunk["text"]


def to_document(chunk: dict) -> Document:
    meta = {k: v for k, v in chunk.items() if k not in ("schema_version", "text")}
    return Document(page_content=embed_text(chunk), metadata=meta)


def _load_manifest(path: Path, model: str) -> dict[str, dict]:
    """{page_id: {"hash": str | None, "ids": [chunk_id]}}. After a model change every hash is
    cleared (forcing a re-embed) but the ids are kept so old vectors still get deleted."""
    data = json.loads(path.read_text()) if path.exists() else {"model": model, "pages": {}}
    if data["model"] != model:
        for entry in data["pages"].values():
            entry["hash"] = None
    return data["pages"]


def run(
    data_dir: Path,
    store: VectorStore,
    *,
    count_tokens: Callable[[str], int],
    model_name: str = MODEL,
    max_tokens: int = MAX_TOKENS,
) -> EmbedResult:
    """Sync data/chunks/*.jsonl into the store. Token stats cover only pages embedded this run."""
    chunks_dir, manifest_path = data_dir / "chunks", data_dir / "embed" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pages = _load_manifest(manifest_path, model_name)

    def save() -> None:
        write_atomic(manifest_path, json.dumps({"model": model_name, "pages": pages}))

    r, live, too_long = EmbedResult(), set(), []
    for f in sorted(chunks_dir.glob("[0-9]*.jsonl")):
        pid, raw = f.stem, f.read_bytes()
        chunks = [json.loads(line) for line in raw.decode().splitlines()]
        for c in chunks:
            check(c, "chunk.v1")
            if c["page_id"] != pid:
                raise ValueError(f"{f.name} contains a chunk of page {c['page_id']}")
        live.add(pid)

        digest = hashlib.sha256(raw).hexdigest()
        if pages.get(pid, {}).get("hash") == digest:
            r.pages_skipped += 1
            continue

        docs = [to_document(c) for c in chunks]
        old_ids = pages.get(pid, {}).get("ids", [])
        new_ids = [c["chunk_id"] for c in chunks]
        # Mark dirty first: a crash between delete and add must not look like "page is fine".
        pages[pid] = {"hash": None, "ids": sorted(set(old_ids) | set(new_ids))}
        save()
        store.delete(ids=pages[pid]["ids"])  # also covers ids in the store that the manifest never saw
        if docs:
            store.add_documents(docs, ids=new_ids)
        pages[pid] = {"hash": digest, "ids": new_ids}
        save()

        r.pages_embedded += 1
        r.chunks += len(docs)
        for d in docs:
            n = count_tokens(d.page_content)
            r.max_tokens = max(r.max_tokens, n)
            if n > max_tokens:
                r.over_limit += 1
                too_long.append(d.metadata["chunk_id"])

    for pid in [p for p in pages if p not in live]:
        if pages[pid]["ids"]:
            store.delete(ids=pages[pid]["ids"])
        del pages[pid]
        r.pages_deleted += 1
    save()

    if too_long:
        log.warning("%d chunks exceed %d tokens and are truncated by the model, e.g. %s",
                    len(too_long), max_tokens, too_long[:5])
    log.info("embed pages_embedded=%d skipped=%d deleted=%d chunks=%d over_limit=%d max_tokens=%d model=%s",
             r.pages_embedded, r.pages_skipped, r.pages_deleted, r.chunks, r.over_limit, r.max_tokens, model_name)
    return r


def build_store(dsn: str, model_name: str = MODEL):
    """Real wiring: local embedding model + pgvector table (HNSW cosine index, keyword column).
    Returns (store, count_tokens, created); created=True means the table is new and empty.
    Heavy imports live here so gate tests stay fast."""
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_postgres import Column, PGEngine, PGVectorStore
    from langchain_postgres.v2.hybrid_search_config import HybridSearchConfig, reciprocal_rank_fusion
    from langchain_postgres.v2.indexes import HNSWIndex

    emb = HuggingFaceEmbeddings(model_name=model_name, encode_kwargs={"normalize_embeddings": True})
    engine = PGEngine.from_connection_string(dsn)
    hybrid = HybridSearchConfig(fusion_function=reciprocal_rank_fusion)
    created = True
    try:
        engine.init_vectorstore_table(
            TABLE, len(emb.embed_query("dimension probe")),
            id_column=Column("chunk_id", "TEXT", nullable=False),  # default is UUID; ours are "page:sec:idx"
            metadata_columns=[Column(n, t) for n, t in COLUMNS], hybrid_search_config=hybrid,
        )
    except Exception as e:  # table already exists from an earlier run
        if "already exists" not in str(e):
            raise
        created = False
    store = PGVectorStore.create_sync(
        engine, emb, TABLE, id_column="chunk_id", metadata_columns=[n for n, _ in COLUMNS],
        hybrid_search_config=hybrid,
    )
    if created:
        store.apply_vector_index(HNSWIndex())
        store.apply_hybrid_search_index()  # GIN index on the keyword column
    tokenizer = emb._client.tokenizer
    return store, lambda text: len(tokenizer(text)["input_ids"]), created


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    store, count_tokens, created = build_store(
        os.environ.get("DATABASE_URL", "postgresql+asyncpg://rag:rag@localhost:5432/rag")
    )
    if created:  # empty table (new database, or dropped): a leftover manifest would skip everything
        (data_dir / "embed" / "manifest.json").unlink(missing_ok=True)
    run(data_dir, store, count_tokens=count_tokens)


if __name__ == "__main__":
    main()
