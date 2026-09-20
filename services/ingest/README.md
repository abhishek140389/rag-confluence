# ingest
Confluence Cloud REST v2 -> `data/raw/<page_id>.json` (contract `contracts/raw_page.v1.schema.json`).

- Lists pages without bodies (cheap), fetches the body only when `version.number` changed.
- Pages missing from the listing are deleted from `data/raw/` and appended to `data/raw/_deleted.jsonl`.
- Caveat: deletion detection assumes the same `CONFLUENCE_SPACE_ID` filter between runs. Changing it deletes the other space's pages.
- Not handled yet: page permissions/restrictions (needed before multi-user use), attachments, blog posts.

Run (from repo root, with `.env` exported): `uv run --package rag-ingest python -m ingest`
Test: `cd services/ingest && uv run pytest`
Metric/trace: log line `sync changed=N deleted=N unchanged=N`.
