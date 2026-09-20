# parse
`data/raw/*.json` -> `data/parsed/*.json` (contract `contracts/parsed_page.v1.schema.json`).

Storage format to markdown, split into heading-scoped sections. `heading_path` starts with the page title.
Dropped: toc/children/pagetree macros, images, attachments. Kept: info/note/panel bodies, code macros (fenced), tables, lists, links.
Parsed files whose raw page was deleted are removed.

Run: `uv run --package rag-parse python -m parse`
Test: `cd services/parse && uv run pytest`
Known gaps: `ac:task-list`, `ac:layout` columns fall through the generic recursion; verify on your real pages.
