# chunk

If a built chunk's text, title, url or heading path carries a `[REDACTED:...]` marker (left there by parse's or extract's redaction of the source section), chunk drops that one chunk and writes the rest of the page's chunks unchanged -- chunk ids are not renumbered, so a gap (e.g. `2424861:0:0, 0:1, 0:3`) is expected. Only 1-2% of real chunks carry a marker (6 of 57 across the 3 known-affected pages), so this is sufficient: a clean sibling chunk citing the same page is not suppressed, since retrieve already enforces the ACL on it and anyone who can see the citation could already open that page in Confluence directly. Retrieve and answer each also drop any marked hit they see, chunk-level, as defense in depth. After deploying a redaction rule change, run `refresh reindex --space <SPACE_ID> --wait` so already-indexed pages are rechunked under the new rule -- a plain `delta` sync cycle can skip reprocessing if Confluence itself sees no upstream change to the page. If a later verification scan still finds old unredacted content in pgvector, the fallback is `refresh rebuild --yes-drop-table` (destructive; needs explicit human confirmation, never run unattended).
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
