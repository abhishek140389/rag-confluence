# ingest
Confluence Cloud REST v2 (pages and attachments) -> `data/raw/` (contracts `raw_page.v1.schema.json`, `raw_attachment.v1.schema.json`).

**Pages:** Lists pages without bodies (cheap), fetches the body only when `version.number` changed. Pages missing from the listing are deleted from `data/raw/` and appended to `data/raw/_deleted.jsonl`. Deletes are scoped: `_state.json` records each page's space, and a run only deletes pages inside the space it listed (no filter = all). An empty listing deletes nothing and logs a warning. Old-format state is refetched once. Retries: 429 and 5xx up to 4 attempts (3 retries); `Retry-After` used if numeric (cap 60s), else exponential backoff.

**Attachments:** lists all attachments via the global `/wiki/api/v2/attachments` endpoint (not space-filtered). Keeps only those on synced pages with type in the `raw_attachment.v1` enum and size at most 25 MB. Downloads only when version changed or files missing; skipped ones logged to `data/raw/attachments/_skipped.jsonl` with reason (unknown_page, unsupported_type, too_large, download_failed:<status>). Removed attachments (not in latest listing, within run's space scope) deleted from disk and appended to `data/raw/attachments/_deleted.jsonl`. Stores `<id>.bin` (file bytes) then `<id>.json` (schema_version, id, page_id, title, media_type, version, size, sha256). Downloads via basic-auth GET to `/wiki` + `_links.download`, which 302-redirects to a signed URL on another host; httpx drops Confluence auth on cross-host redirect (the signed URL needs no auth). HTTP logger set to WARNING to silence signed URLs in logs. On real data: lists 99 attachments, keeps 92 (7 SVGs skipped; out-of-scope formats).

Required env: `CONFLUENCE_BASE_URL`, `CONFLUENCE_EMAIL`, `CONFLUENCE_API_TOKEN` (exits 2 if missing). Optional: `CONFLUENCE_SPACE_ID`, `DATA_DIR` (default `data`). Export before running (services do not load `.env` themselves): `set -a; . ./.env; set +a`.

Run (from repo root): `uv run --package rag-ingest python -m ingest`

Test: `cd services/ingest && uv run pytest`

Metric/trace: log line `sync changed=N deleted=N unchanged=N` for pages; log line `attachments listed=N kept=N downloaded=N unchanged=N skipped_type=N skipped_size=N skipped_unknown_page=N deleted=N`.

Known gaps: no page permissions/restrictions tracking (needed before multi-user use, a high-priority gap if the space is ever shared); blog posts not synced.
