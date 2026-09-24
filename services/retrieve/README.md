# retrieve
Question -> ranked chunks. Writes `data/retrieval/results.jsonl` (contract `contracts/retrieval_result.v1.schema.json`) for evals, or prints hits for one question.

- Vector branch: LangChain `PGVectorStore.similarity_search` (bge-small, via `libs/rag_store`).
- Keyword branch: own SQL on the `content_tsv` column: OR of the question's words (`keyword_query`, letters and digits only, so nothing acts as query syntax), `to_tsquery('english', ...)`, ranked by `ts_rank_cd`.
- Merge: hand-written reciprocal rank fusion (`rrf`, k=60). Ties keep first-appearance order.
- Optional rerank: `sentence_transformers.CrossEncoder("BAAI/bge-reranker-base")` over the top `--fetch` (30) fused candidates. About 1 GB download, about 2 s per question on Apple GPU, loaded only in that mode.
- Modes: `vector`, `keyword`, `hybrid` (default, best on the 41 golden questions), `hybrid+rerank`. `--prefix` adds bge's query instruction to vector queries (measured worse, off).
- Why not the library's hybrid search: it stores the first question in a shared config object and reuses it for every later question, and it ANDs all words of the question. Verified against the real database.

Own uv environment (not in the root workspace): the model libraries would slow every other service's tests.

**Run: batch mode (eval scoring)**
From `services/retrieve` (DATABASE_URL from the environment, default `postgresql+asyncpg://rag:rag@localhost:5432/rag`, see libs/rag_store DEFAULT_DSN):
- `DATA_DIR=../../data uv run python -m retrieve run [--mode hybrid] [--top 20] [--fetch 30]`, then from the repo root `uv run --package rag-evals python -m evals score` (add `--k 1` for a stricter view).
- `DATA_DIR=../../data uv run python -m retrieve ask "your question" [--mode hybrid]` (manual smoke test).

**Run: serve mode (online, HTTP API)**
`cd services/retrieve && uv run python -m retrieve serve --mode hybrid --port 8001` (default 127.0.0.1:8001, single-threaded) answers `POST /search` with search_request.v1 in, search_response.v1 out (hits include title, url, heading_path, clean chunk text without embedded heading prefix). `/health` returns 200. Mode is fixed at startup (the reranker is a 1 GB load, so reranking is a startup choice). Requests are processed one at a time (the store and cross-encoder are not thread-safe). Logs: one line per request with request_id, status, latency.

Test: `cd services/retrieve && uv run pytest` (fake backends, no Postgres, no model). The shared `libs/rag_store` has 3 tests, run from this environment: `uv run pytest ../../libs/rag_store/tests`.

Known gaps: English only (search dictionary and embedding model; Finnish questions retrieve poorly); no space filter yet; page-level scoring only; no chunk-level correctness; reranker untested on a large corpus; first rerank call has an 8 s warm-up; title fallback skips only the page title, a section-only chunk with empty page title is skipped.
