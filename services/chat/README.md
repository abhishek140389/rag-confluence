# chat
CLI and web UI for the answer service. The browser keeps the visible transcript in page memory; each submitted question is still sent independently.

## CLI
`python -m chat ask "question"` prints the answer and the pages it cites, or says plainly that it cannot answer.
`python -m chat` (no args) is an interactive read-eval loop; blank line or Ctrl-D exits.

POSTs answer_request.v1 to `ANSWER_URL` (default http://127.0.0.1:8003) with `user_ref = CHAT_USER_REF` (env var, default `local`). `CHAT_USER_REF` must be an opaque identifier (letters, digits, `-`, `.`, `_`), not an email — if you pass an email, the request is rejected before any network call, with a clear message.

On answer: prints the answer, then `Sources:` with one line per unique page: `[1][3] title - url` (all marker numbers for that page, deduplicated pages in first-appearance order).
On refusal: prints `I can't answer that from the indexed pages.` plus a plain-language reason (no Sources block). The reason texts live once in `REASONS` in `chat/__main__.py`; the web page gets them from the server (meta tag), so CLI and web always match: `weak_retrieval` "I could not find a page that matches your question well.", `model_declined` "The pages I found do not contain the answer.", `no_citation` "I could not base an answer on your pages. I only answer questions about your Confluence content, so try asking about a specific page or topic."
On upstream error (HTTP >=300 from answer): prints `answer service unavailable at <url> (<code>, HTTP <n>)` to stderr, exit 2.
On contract breach: prints `chat: bad request or response: ...` to stderr, exit 2.

## Web UI
`python -m chat serve --port 8004` (or included in `bash scripts/local_stack.sh start`, which starts it as the fourth service) serves a one-page web UI on 127.0.0.1 only. GET / serves index.html, which loads `/app.js` and `/app.css` (a fixed allowlist of three files, CSP `script-src 'self'` forbids inline). POST /api/ask accepts JSON `{schema_version: 1, user_ref: string, question: string}`, returns JSON `{schema_version: 1, request_id: string, answer: string, refused: bool, refusal_reason?: string, citations?: [{n: int, title: string, url: string, page_id: string}]}`. GET /health returns 200.

Each server starts with only the base keys (`PATH`, `HOME`, proxies) plus the keys it needs, not your whole `.env` or shell: retrieve gets `DATA_DIR`, `DATABASE_URL`, `RETRIEVE_PRINCIPAL`, `RETRIEVE_ACL_MAX_AGE_S`, `ACL_PSEUDONYM_KEY`, LangSmith and HF keys; llm gets the AWS and Bedrock keys and LangSmith; answer gets its URLs, thresholds, `DATA_DIR` and LangSmith; chat-ui gets `ANSWER_URL`, `CHAT_USER_REF`, `CONFLUENCE_BASE_URL`; the refresh worker gets the `CONFLUENCE_*` keys, `DATA_DIR`, `DATABASE_URL`, `INGEST_DELTA_OVERLAP_S`, `RAG_ROOT`, its `REFRESH_*` settings and HF keys. `CONFLUENCE_API_TOKEN` and `CONFLUENCE_EMAIL` reach only the refresh worker, which passes them to its ingest child. To give a service another key, add its name to that service's list in `SVC` in `scripts/local_stack.sh`; `--dry-run` prints the key names per service, never values.

No login. The browser transcript is cleared on reload or with New chat and is not persisted; follow-up questions do not include prior turns as model context. Set `CONFLUENCE_BASE_URL` (e.g., https://wiki.example.test) so source titles and markers become links; without it they are shown as plain text and no URL is ever printed. Wait limit is 190 seconds (fixed: answer's worst case is 60 s retrieve + 120 s llm + margin).

**Web UI behaviour:**
- The responsive chat screen uses green accents with light and dark neutral palettes. It keeps the transcript and a growing message composer inside one tall panel. Earlier turns remain visible during the page session, and New chat clears them. A light/dark toggle defaults to the system preference. It reflows at 620px and 380px, supports narrow 320px screens, and honors reduced-motion settings. Example prompts fill the composer; they do not send until the user submits.
- Status line (aria-live, for screen readers) reports request progress. Refusal reasons appear in the amber block under the matching question. The conversation region (`#result`) receives focus after a reply.
- Sources: one line per page (grouped by `page_id`, else url; first-appearance order), e.g. `[3][4] Deploy runbook`. Each marker is its own link to ITS citation's url, so when the answer service puts a heading anchor in the url (`.../pages/11#Rollback`) the click lands on that section; the title links to the first url of that page that passes the link rule. Markers sharing one url are a single link (one tab stop). A marker whose url fails the link rule is plain text, and no url is ever printed as text. Marker links carry an `aria-label` such as `Source 3: Deploy runbook`; inline markers show the model's exact text (`[01]` stays `[01]`). The CLI prints the first citation's url per page.
- Inline `[n]` in the answer text becomes a link to citation n only when the response has that n, its url passes the link rule AND the url carries a `#fragment` (it leads somewhere more specific than the page top). Otherwise it is a muted, small, non-focusable `<span class="cite">[n]</span>` (fixed class, marker text via textContent only), so an answer citing one page 14 times is not 14 links to the same place. The Sources line is how you open the page (it stays a normal link). Only `[` + 1 to 3 digits + `]` is a marker; `[1,2]`, `[a]`, `[ 1 ]`, `[1000]`, and markers inside `**bold**` stay literal. A marker with no citation stays literal text. `groupSources` in app.js mirrors the CLI grouping; a test runs both on one sample.
- Answer text renders a small markdown subset, parsed by `parseAnswer` (pure, linear time, no HTML parsing) and built with createElement/textContent: paragraphs (blank-line separated, single newlines become line breaks), `**bold**` (within one line), numbered lists (`1. `; a list keeps its start number and continues across blank lines), bullet lists (`- ` or `* `), headings (`#` to `######` at line start plus a space and text; rendered as `div role=heading` with `aria-level` 3 to 6, not `h1`..`h6`, so the page's own h1/h2 outline is not changed by model text; no ids), fenced code blocks (a line of exactly three backticks plus an optional language word of up to 20 letters, digits, `+ - #`; closed by the next exact three-backtick line; built as `pre > code` with textContent, no inline parsing inside, scrolls sideways inside the block only and is keyboard focusable (`tabIndex=0`, `aria-label="Code"`, focus outline) so Safari users can scroll it; the language word is dropped, never put in an attribute or class; an unclosed fence makes the rest of the answer code, because code is never interpreted, so that is the inert choice), and inline code (`` `x` `` on one line; a run of 2 or more backticks, an empty pair or an unmatched backtick stays literal; `**` and `[n]` inside a span are not parsed, and a bold span cannot enclose a code span). `[n]` markers and bold work inside heading text. Not supported on purpose, shown as literal text: links, images, italics, tables, nested lists, fences inside list items or indented fences, setext headings (`===`), HTML. An unmatched `**` stays literal.

**Security (loopback-only, no login, so only localhost can reach):**
- Host header check: blocks DNS rebinding attacks (only 127.0.0.1 and localhost allowed).
- JSON-only POST: Content-Type must be application/json.
- Same-origin Origin check: origin must match the Host header (blocks cross-site requests).
- Strict Content-Security-Policy: blocks inline scripts and external loads (data: and javascript: URLs rejected).
- Page built with textContent only: no HTML parsing of model output, so tags render as inert text.
- Links only to the Confluence host: citation URLs are checked and only linked if they point at the configured wiki (absolute URL enforcement).
- Logs carry ids and status only: no question or answer text.

Env: `ANSWER_URL` (default http://127.0.0.1:8003), `CHAT_USER_REF` (default `local`), `CONFLUENCE_BASE_URL` (optional, e.g. https://wiki.example.test).

Run web: `uv run --package rag-chat python -m chat serve --port 8004` (requires answer service running). Manual smoke test: `curl -X POST -H "Content-Type: application/json" -d '{"schema_version":1,"user_ref":"local","question":"help"}' http://127.0.0.1:8004/api/ask` (web server must be running).

Test: `cd services/chat && uv run pytest` (web and CLI mocked answer service, no network).

Known limits: responsive layout and dark mode have not been visually checked in a browser or device emulator. Links to sources always open in a new tab (prevents accidental back to chat). Only the markdown subset above is rendered (model text is never parsed as HTML). No way to report an answer as wrong or incomplete (future feature).

Manual browser checklist (start `python tests/fake_answer.py 18901`, then `ANSWER_URL=http://127.0.0.1:18901 python -m chat serve --port 18902`; needs `CONFLUENCE_BASE_URL=https://wiki.example.test` for links):
- `twochunks`: Sources shows two lines (`[3][4] Deploy runbook`, `[5] Publish steps`); hover `[3]` and `[4]`: the two links end in different `#...` anchors. Status line reads `Answer ready.`
- `plainpage`: the answer has many `[1]` `[2]` `[3]`, all small grey plain text (not links, no underline, line height unchanged, Tab skips them); the single Sources line `[1][2][3] Deploy runbook` is a link to the page. Check light and dark.
- `deeplink`: `[1]` and `[2]` in the answer are links (different anchors), `[9]`, `[1000]`, `[1,2]` are plain text.
- `markdown`: bold is bold, a 3-item numbered list, a bullet list, a paragraph; no literal asterisks.
- `codeblock`: two small bold headings (the second has a working `[1]` link), a numbered list with `projects` in a code chip, a grey block with the shell command showing `<dir>`, `&` and `[REDACTED:sonarqube-token]` as text and the long line scrolling inside the block; the page itself does not scroll sideways at narrow width; `sync()` is a code chip and `[2]` is a link. Check light and dark.
- `xss`: tags appear as literal text, no alert, only the good link is a link.
- `refuse`: orange block reads "I can't answer that from the indexed pages. I could not find a page that matches your question well." and the reason appears only there; the line by the button says just `No answer.`
- Dark mode, narrow width, keyboard focus on the answer after Ask.
