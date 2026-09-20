# Plan

Goal: answer questions over Confluence with cited page URLs, and learn each RAG stage well enough to defend it in an interview.

Outcome metric: recall@5 on `services/evals/golden.jsonl` (30-50 real questions). Target 0.85 for retrieval before adding the LLM. Faithfulness threshold set when the judge exists.

## Decisions
All choices and the reasoning are in `decisions.md`. Summary: live Confluence API, pgvector, Python, local embeddings/reranker, LLM only via `services/llm`.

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

## Interview prep
Questions to practise are at the end of `decisions.md`.

## Results
| Date | Change | recall@5 | MRR | Note |
|---|---|---|---|---|
| | baseline | | | |
