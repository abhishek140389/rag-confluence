"""The pgvector table in one place: embed writes it, retrieve reads it, so the name, columns and
embedding model cannot drift apart. Heavy imports stay inside functions so importing the
constants is cheap.

Not in the root uv workspace: sentence-transformers makes langchain_text_splitters slow to import
and would slow every other service's tests. Services that use it are standalone uv projects."""
from collections.abc import Callable

MODEL = "BAAI/bge-small-en-v1.5"  # 384 dims, reads at most 512 tokens
TABLE = "chunks"
DEFAULT_DSN = "postgresql+asyncpg://rag:rag@localhost:5432/rag"  # local docker-compose database
METADATA_JSON_COLUMN = "langchain_metadata"  # holds chunk_id, heading_path, section_idx, chunk_idx
ID_COLUMN = "chunk_id"  # TEXT, the library default is UUID; ours are "page:section:index"
CONTENT_COLUMN = "content"
TSV_COLUMN = "content_tsv"  # keyword vector the library adds next to the text
# Columns filterable in SQL (space filter now, permissions later). Everything else, including
# heading_path, goes into the store's JSON metadata column.
COLUMNS = (("page_id", "TEXT"), ("space_id", "TEXT"), ("version", "INTEGER"), ("url", "TEXT"), ("title", "TEXT"))


def make_embeddings(model_name: str = MODEL):
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=model_name, encode_kwargs={"normalize_embeddings": True})


DUPLICATE_OBJECT = {"42P07", "42710", "42P06"}  # Postgres SQLSTATE: relation, object, schema already exists


def _already_exists(error: BaseException | None) -> bool:
    """True only for Postgres "already exists" errors, decided by the SQLSTATE code found anywhere in
    the exception chain (SQLAlchemy wraps the driver error in .orig), never by matching message text."""
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if getattr(error, "sqlstate", None) in DUPLICATE_OBJECT:
            return True
        error = getattr(error, "orig", None) or error.__cause__
    return False


def _create(fn: Callable[[], None]) -> bool:
    """Run a CREATE call. False if the object already exists, so every start can retry:
    a run that died after creating the table still gets its indexes next time."""
    try:
        fn()
        return True
    except Exception as e:
        if not _already_exists(e):
            raise
        return False


def open_store(dsn: str, embeddings, *, writer: bool = False):
    """Returns (store, created). writer=True is for embed: creates the table and both indexes
    (HNSW cosine, GIN keyword) if missing, and fills the keyword column on insert. created=True
    means the table is new and empty. writer=False is for readers: a plain vector store with no
    hybrid config (the library's hybrid search keeps the first question in a shared config object,
    so retrieve does its own keyword search)."""
    from langchain_postgres import Column, PGEngine, PGVectorStore
    from langchain_postgres.v2.hybrid_search_config import HybridSearchConfig, reciprocal_rank_fusion
    from langchain_postgres.v2.indexes import HNSWIndex

    engine = PGEngine.from_connection_string(dsn)
    hybrid = HybridSearchConfig(fusion_function=reciprocal_rank_fusion) if writer else None
    created = False
    if writer:
        created = _create(lambda: engine.init_vectorstore_table(
            TABLE, len(embeddings.embed_query("dimension probe")),
            id_column=Column(ID_COLUMN, "TEXT", nullable=False),
            metadata_columns=[Column(n, t) for n, t in COLUMNS], hybrid_search_config=hybrid,
        ))
    store = PGVectorStore.create_sync(
        engine, embeddings, TABLE, id_column=ID_COLUMN, metadata_columns=[n for n, _ in COLUMNS],
        hybrid_search_config=hybrid,
    )
    if writer:
        _create(lambda: store.apply_vector_index(HNSWIndex()))
        _create(store.apply_hybrid_search_index)  # GIN index on the keyword column
    return store, created
