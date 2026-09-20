# Plan

Goal: answer questions over Confluence with cited page URLs, and learn each RAG stage well enough to defend it in an interview.

Outcome metric: recall@5 on `services/evals/golden.jsonl` (30-50 real questions). Target 0.85 for retrieval before adding the LLM. Faithfulness threshold set when the judge exists.

## Decisions
| Choice | Pick | Why |
|---|---|---|
| Source | Confluence Cloud REST v2, live | Real data, incremental sync via `version.number` |
| Vector store | pgvector (HNSW, cosine) | One DB for vectors, metadata filters and full-text |
| Language | Python | Ecosystem |
| Embeddings | `bge-small-en-v1.5`, local | No hosted API, free, 384 dims |
| Keyword search | Postgres `tsvector` (BM25-like) | Avoids a second engine. Revisit if ranking is weak. |
| Rerank | cross-encoder `bge-reranker-base`, local | Biggest precision gain per effort |
| LLM | via `services/llm` wrapping local Claude Code | Global rule: no direct hosted API calls |

## Stages
| # | Service | Output | Status |
|---|---|---|---|
| 1 | ingest | `data/raw/*.json` (raw_page v1) | done, untested on live API |
| 2 | parse | `data/parsed/*.json` (parsed_page v1) | done, check on real pages |
| 3 | chunk | `data/chunks/*.jsonl` (chunk v1) | next |
| 4 | embed | pgvector table `chunks` | todo |
| 5 | retrieve | hybrid + RRF + rerank, top-k with scores | todo |
| 6 | llm | Claude Code wrapper, own contract and evals | todo |
| 7 | answer | grounded answer, citations, refuse on weak context | todo |
| 8 | evals | recall@k, MRR, faithfulness, correctness | todo (write golden set early) |

## Stage notes (what to be able to explain)
- **chunk:** split by heading path, then by size (~400 tokens, 10-15% overlap). Prefix title and heading path into the embedded text. Keep tables and code blocks whole where possible. Chunk id = `page_id:section_idx:chunk_idx`. Re-chunk only pages whose version changed.
- **embed:** upsert by chunk id, delete chunks of removed pages and old versions. Store `page_id, space_id, version, url, heading_path, text, embedding, tsv`. Index: HNSW on embedding, GIN on tsv.
- **retrieve:** vector top-50 + tsvector top-50, merge with reciprocal rank fusion (k=60), rerank top-30, return top-5. Metadata filter on `space_id`. Ablate each part and log the delta.
- **answer:** context = top chunks with URLs. Prompt forces citations and "I don't know" when the reranker score is below a threshold.
- **evals:** retrieval evals are deterministic and gate-fast. LLM judge evals are periodic with a pass threshold.

## Known gaps to close
- Page restrictions and per-user ACLs (filter at retrieval time, sync restrictions in ingest).
- Attachments, blog posts, comments.
- Parse fidelity for `ac:task-list` and `ac:layout`.
- Scale: what breaks at 1M chunks (HNSW build time and memory, sync duration, rerank latency).

## Interview prep checklist
- [ ] Why this chunk size? Show the eval sweep.
- [ ] Vector-only vs hybrid: show a query where each fails.
- [ ] Retrieval quality vs generation quality: which metric isolates each.
- [ ] Stale and deleted pages: how the index stays correct.
- [ ] HNSW vs IVFFlat, cosine vs dot product, embedding dims trade-off.
- [ ] Hallucination controls in `answer`.
- [ ] Permissions in RAG: pre-filter vs post-filter.

## Results
| Date | Change | recall@5 | MRR | Note |
|---|---|---|---|---|
| | baseline | | | |
