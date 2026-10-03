# chunk

If a page title, URL, section heading/body, or any extracted attachment section contains a `[REDACTED:...]` marker, chunk writes one stable marker-only sentinel for the page and omits every page and attachment chunk. The sentinel has no title or URL; retrieve drops marker-bearing hits before its response, and answer also rejects marked hits as a defense for existing indexes. This prevents clean sibling chunks from making a credential-bearing page searchable or citeable. After deploying a redaction rule change, re-run parse, chunk, and embed on existing data so the username is redacted and the page's old vector rows are replaced.
`data/parsed/*.json` + `data/extracted/att*.json` -> `data/chunks/<page_id>.jsonl`, one chunk per line (contract `contracts/chunk.v1.schema.json`).

Splits each heading section on its own with LangChain `RecursiveCharacterTextSplitter` (paragraph, then line, then word), so a chunk never crosses a heading.

- Size 1200 chars (about 300 tokens), overlap 150. Short sections stay one chunk. Was 1600/200 until 2 of 40 real chunks exceeded the model's 512-token limit; at 1200, 0 of 48 do (max 432 tokens).
- Page text chunks: `chunk_id = page_id:section_idx:chunk_idx`. Attachment chunks: `chunk_id = page_id:attachment_id:section_idx:chunk_idx`. Same input gives the same ids, so embed can upsert.
- Attachment chunks inherit the parent page's title, space_id, version, and url; their heading path is `[page_title, attachment_filename, ...]` so a citation shows which page and file the chunk came from.
- Attachments whose parent page has no parsed file (deleted or outside sync scope) are skipped and counted as `orphan_attachments`.
- Rechunks every page each run (cheap, no model). Chunk files of deleted pages are removed.
- No LLM. No caching.
- Known gaps: size is in characters, not tokens (embed owns the tokenizer, add a token-limit check there). A big table splits between rows and later pieces lose the header row. No minimum chunk size yet.

Package is `rag_chunk`, not `chunk`: Python 3.12 ships a stdlib module named `chunk` that wins outside pytest.

Run: `uv run --package rag-chunk python -m rag_chunk` (env vars: `DATA_DIR`)
Test: `cd services/chunk && uv run pytest`
Trace: log line includes `chunk chunks=N pages=N removed=N avg_chars=N max_chars=N attachment_chunks=N orphan_attachments=N`.
