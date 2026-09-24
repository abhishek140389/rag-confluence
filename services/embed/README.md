# embed
`data/chunks/*.jsonl` -> pgvector table `chunks` (contract in: `contracts/chunk.v1.schema.json`).

- The table's shape (name, columns, model, indexes) lives in `libs/rag_store`, shared with retrieve so writer and reader cannot drift.
- Uses LangChain: `HuggingFaceEmbeddings` (local `BAAI/bge-small-en-v1.5`, 384 dims, normalized) and `PGVectorStore` (`langchain-postgres`).
- Table: id `chunk_id` (TEXT, the library default is UUID), SQL columns `page_id, space_id, version, url, title`, everything else (`heading_path`, indexes) in JSON metadata. HNSW cosine index plus a keyword column `content_tsv` with a GIN index, created only when the table is new.
- Embedded text = `Title > Heading > Sub` + blank line + chunk text. Stored, vectorised and keyword-indexed as that one string. Attachment chunks flow through unchanged: chunk_ids are opaque strings (distinguishing page text from attachment text at query time is the retrieve service's job).
- Incremental per page via `data/embed/manifest.json` (`{page_id: {hash, ids}}`, hash = sha256 of the chunk file). Unchanged page: skipped. Changed page: add the new chunks (the store upserts text, vector and metadata by `chunk_id`), then delete the ids that disappeared, so a page never has zero vectors.
- Crash safety: a page is marked dirty (hash null, ids = old + new) in the manifest before it is touched, so an interrupted run redoes it and leaves no orphans.
- Manifest handling: a new table deletes it (automatic); a model change clears every hash (all pages re-embedded); a missing, corrupt or old-shape file means embed everything again.
- Guards: a missing `data/chunks` raises; an empty `data/chunks` while pages are stored raises unless `EMBED_ALLOW_EMPTY=1`. Both indexes (HNSW, GIN) are ensured on every start. A chunk whose text still matches a `rag_common.redact` pattern raises before it reaches the store (parse should already have redacted it; this is the backstop).
- Chunks over 512 tokens are counted and logged, and still embedded (the model truncates them). Token stats cover pages embedded in that run.
- Gate tests use LangChain's in-memory store (no Postgres, no model download). Real-pgvector behaviour is checked by hand against Docker.

Own environment (not in the root workspace): `sentence-transformers` makes `langchain_text_splitters` take ~4s to import, which would slow every other service's tests if they shared one venv.

Run: `docker compose -f infra/docker-compose.yml up -d`, then `cd services/embed && DATA_DIR=../../data uv run python -m embed` (`DATABASE_URL` from `.env`). First run downloads the model (~130 MB).
Test: `cd services/embed && uv run pytest` (first run builds the venv, several minutes)
Trace: `embed pages_embedded=N skipped=N deleted=N chunks=N over_limit=N max_tokens=N model=...`
Reset after dropping the table by hand: delete `data/embed/manifest.json` (automatic if the table is recreated by this service).
Known gaps: chunk size is in characters, not tokens (embed warns if a chunk goes over 512 tokens); no bulk-load path for very large corpora; table name and columns are duplicated knowledge that the retrieve stage must match. If the manifest is lost, vectors of pages that shrank in the meantime can linger; drop the table to rebuild.
