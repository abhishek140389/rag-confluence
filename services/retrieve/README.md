# retrieve
Question -> ranked chunks. Writes `data/retrieval/results.jsonl` (contract `contracts/retrieval_result.v2.schema.json`) for evals, or prints hits for one question.

- Vector branch: LangChain `PGVectorStore.similarity_search` (bge-small, via `libs/rag_store`).
- Keyword branch: own SQL on the `content_tsv` column: OR of the question's words (`keyword_query`, letters and digits only, so nothing acts as query syntax), `to_tsquery('english', ...)`, ranked by `ts_rank_cd`.
- Merge: hand-written reciprocal rank fusion (`rrf`, k=60). Ties keep first-appearance order.
- Optional rerank: `sentence_transformers.CrossEncoder("BAAI/bge-reranker-base")` over the top `--fetch` (30) fused candidates. About 1 GB download, about 2 s per question on Apple GPU, loaded only in that mode.
- Modes: `vector`, `keyword`, `hybrid` (default, best on the 41 golden questions), `hybrid+rerank`. `--prefix` adds bge's query instruction to vector queries (measured worse, off).
- Why not the library's hybrid search: it stores the first question in a shared config object and reuses it for every later question, and it ANDs all words of the question. Verified against the real database.

**Redaction safety:** chunk drops any chunk whose text, title, url or heading path carries an unsafe `[REDACTED:...]` marker before it ever reaches embed (a `url-credentials` marker in the strict shape `[REDACTED:url-credentials]@host` is kept, see `chunk/README.md`), so most marked content never reaches retrieve at all. As defense in depth, `search()` also drops any candidate chunk that still carries an unsafe marker (`has_unsafe_marker`), chunk-level, before fusion or reranking -- a clean sibling chunk from the same page is not suppressed (retrieve already enforces the ACL on it, so the page is no more exposed than Confluence itself already allows). Branch trace payloads keep every candidate's chunk id but omit a marked chunk's own text; the final search trace reflects only what search() actually returned. Answer has its own chunk-level guard too, since retrieve and answer deploy independently.

**Access control (why retrieve filters, not only the chat)**
Confluence page restrictions decide who may read a page. `ingest acl` writes a snapshot of them (`data/acl/acl.json`, contract `acl_snapshot.v1`, ids only). retrieve enforces it on every request, in two steps, with the rule itself in `rag_common.acl` (shared with evals, so it exists once):
1. Filter before ranking. The snapshot is turned into the set of page ids the principal may read. Both branches only see those pages (vector: `filter={"page_id": {"$in": [...]}}`; keyword: `AND page_id = ANY(:allowed)`), so a restricted chunk never reaches fusion or the reranker. An empty set returns nothing and runs no query. Attachment chunks carry the parent page id, so they inherit its permission.
2. Check after ranking, before the top-N cut. The snapshot is re-read if it changed during the request. A hit is dropped if its page is no longer readable, or if the chunk's indexed `version` differs from the snapshot's page version (a page edited but not yet re-embedded is hidden until the next index run; failing closed on purpose). Logged as `retrieve.check request_id= principal_ref= snapshot_age_s= dropped_acl= dropped_stale= dropped_redacted=` (`dropped_redacted` counts dropped chunks, not pages).

Fails closed: a missing, invalid, future-dated or older-than-`RETRIEVE_ACL_MAX_AGE_S` snapshot gives `503 upstream_unavailable` on `/search` (reason in the message and in `retrieve.acl_unavailable reason=missing|stale|future|invalid`), and exit 2 with no results file on `run` and `ask`. `/health` stays liveness only, so a fresh machine can start. Recovery: run `ingest acl` (or the refresh worker's acl job); the next request reloads the file, no restart. Staleness is judged from the snapshot's `synced_at`, the file mtime is only the reload key.

Settings (see `.env.example`): `RETRIEVE_PRINCIPAL` (`open` by default, or `account:<accountId>`; `--principal` overrides it on `run`, `ask`, `serve`), `RETRIEVE_ACL_MAX_AGE_S` (3600), `ACL_PSEUDONYM_KEY` (required for a non-open principal; logs show only `principal_ref`, an HMAC of the account id, never the id). retrieve never reads `CONFLUENCE_*` (tested); `scripts/local_stack.sh` passes it only the base keys plus its own `SVC` list: `DATA_DIR`, `DATABASE_URL`, the three settings above, LangSmith, HF and `RAG_CONTRACTS_DIR`. Logs contain only chunk ids, counts and the pseudonym. Traces are ids-only by default; `LANGSMITH_PAYLOAD` explicitly controls question and full-text capture.

Limits: the check is against the last snapshot, so a restriction added in Confluence takes effect at the next `ingest acl` run (target 6 minutes), not instantly. Real SQL and pgvector filtering are proven by the Gate 2 evals, not by the gate tests (fake backends). Gate 2 (2026-09-26, real Postgres, 41 questions): principal `open` recall@5 0.878 / MRR 0.854 with 0 restricted-page items in 820 ranked items; the owner recall@5 1.000 / MRR 0.976. Known recall limit: pgvector applies the page filter after the HNSW index scan (ef_search default 40), so a very selective filter can return fewer than the 30 vector candidates and lower hybrid recall for a restricted principal such as `open`; `hnsw.iterative_scan = relaxed_order` (set in `libs/rag_store` when pgvector is 0.8 or newer, U7) is the fix.

Own uv environment (not in the root workspace): the model libraries would slow every other service's tests.

**Run: batch mode (eval scoring)**
From `services/retrieve` (DATABASE_URL from the environment, default `postgresql+asyncpg://rag:rag@localhost:5432/rag`, see libs/rag_store DEFAULT_DSN):
- `DATA_DIR=../../data uv run python -m retrieve run [--mode hybrid] [--top 20] [--fetch 30]`, then from the repo root `uv run --package rag-evals python -m evals score` (add `--k 1` for a stricter view).
- `DATA_DIR=../../data uv run python -m retrieve ask "your question" [--mode hybrid]` (manual smoke test).

**Run: serve mode (online, HTTP API)**
`cd services/retrieve && uv run python -m retrieve serve --mode hybrid --port 8001` (default 127.0.0.1:8001, single-threaded) answers `POST /search` with search_request.v1 in, search_response.v1 out (hits include title, url, heading_path, clean chunk text without embedded heading prefix). `/health` returns 200. Mode is fixed at startup (the reranker is a 1 GB load, so reranking is a startup choice). Requests are processed one at a time (the store and cross-encoder are not thread-safe). Logs: one line per request with request_id, status, latency.

Test: `cd services/retrieve && uv run pytest` (fake backends, no Postgres, no model). The shared `libs/rag_store` has 36 tests, run from this environment: `uv run pytest ../../libs/rag_store/tests`.

Known gaps: English only (search dictionary and embedding model; Finnish questions retrieve poorly); no space filter yet (page-level access filter: see Access control); page-level scoring only; no chunk-level correctness; reranker untested on a large corpus; first rerank call has an 8 s warm-up; title fallback skips only the page title, a section-only chunk with empty page title is skipped.
