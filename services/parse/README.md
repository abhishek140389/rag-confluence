# parse
`data/raw/*.json` -> `data/parsed/*.json` (contract `contracts/parsed_page.v1.schema.json`).

Storage format to markdown, split into heading-scoped sections. `heading_path` starts with the page title.
Dropped: toc/children/pagetree macros, images, attachments. Kept: info/note/panel bodies, code macros (fenced), tables, lists, links.
Parsed files whose raw page was deleted are removed.

Every section's text and heading path is redacted before it is written. The raw page title is also redacted. Redaction is done via `rag_common.redact_section` (shared with extract), which replaces URL credentials, SonarQube/GitHub/AWS/Slack tokens, private key blocks, JWTs, username/password pairs in credential records, and labelled secrets (e.g., `password=value`) with `[REDACTED:kind]`. Redaction patterns live in `libs/rag_common/src/rag_common/redact.py` and catch: url-credentials, private-key (including OCR-tolerant base64 prefixes), sonarqube-token (with OCR misread tolerance), github-token, aws-access-key, slack-token, jwt, credential-username (a username, login, email or account field next to a password field, inline, on the next line, or in a markdown table row; the password cell in a table row is redacted as labelled-secret), and labelled-secret (inline, next-line, and password table cells). A standalone email address is not redacted. Known gaps in the redaction (as documented in that file): non-English field labels (e.g. German "Benutzername"/"Passwort"), Google API keys, Stripe/npm/PyPI/GitLab tokens, bearer tokens without JWT shape, database URLs without http(s) scheme, and private-key bodies cropped so severely OCR/screenshot cannot anchor them. A per-page count is logged, never the value: `redacted=N kinds=[...] page=<id>`.

Run: `uv run --package rag-parse python -m parse` (env vars: `DATA_DIR`)
Test: `cd services/parse && uv run pytest`
Known gaps: `ac:task-list`, `ac:layout` columns fall through the generic recursion; verify on your real pages.
