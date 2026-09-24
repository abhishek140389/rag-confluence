# extract
`data/raw/attachments/*.json` (+ sibling `.bin`) -> `data/extracted/*.json` (contract `contracts/extracted_attachment.v2.schema.json`).

Turns each downloaded attachment (PDF, plain text, PNG/JPEG via OCR, DOCX, XLSX, PPTX) into `{heading_path, markdown}` sections in the same format parse produces for pages, redacted the same way, so chunk can merge attachment text into a page's chunk file without knowing the source. Each attachment carries a `truncated` flag on the record (not per-section).

Formats: PDF via `pypdf` (text only, no OCR for scanned PDFs); PNG/JPEG via `pytesseract.image_to_string(image, lang="eng+fin", timeout=60)` (the tesseract binary; prerequisite: `brew install tesseract tesseract-lang` on macOS, `apt-get install tesseract-ocr tesseract-ocr-eng tesseract-ocr-fin` on Linux); DOCX/XLSX/PPTX via `python-docx` / `openpyxl` / `python-pptx`. Caps enforced before format libraries open: ZIP 50 MB uncompressed and 10,000 members; PDF timeout 60s; OCR timeout 60s. Total extracted text capped at 1,000,000 characters across all sections (excess truncated). Redaction order: after extraction, control characters stripped first (so a secret split by NUL byte is joined before matching), then each section redacted once with `rag_common.redact.redact_section`. Extraction is subprocess-isolated (PDF) with `Pipe`-based result passing to avoid buffer deadlock on large results.

Caches on `source_sha256` plus redaction-patterns fingerprint and `EXTRACTOR_VERSION` (3), so unchanged files and rules are not re-read. Outputs `_failed.jsonl` (id, reason type, no message) and `_manifest.json`. First run on real data: 92 attachments extracted, 0 failures, 100% cache hit on rerun. Two secrets found in OCR'd screenshots (SSH key with cropped header, GitHub token in URL with cropped `@host`); new redaction patterns added (base64-prefix key recognition with OCR tolerance; URL-credential fallback without `@host` using length and character heuristics).

Env: reads only `DATA_DIR` (default `data`).

Run (from repo root): `uv run --package rag-extract python -m extract`

Test: `cd services/extract && uv run pytest`

Metric/trace: log line `extract extracted=N failed=N skipped=N cached=N truncated=N removed=N`.

Known gaps: scanned PDFs (images of pages, no text) are out of scope by design (pypdf does not OCR). Truncated flag is in extracted_attachment.v2 but not yet propagated to chunk.v1 (so search results today don't show whether they came from truncated text). SVG, old .doc/.xls/.ppt formats are out of scope.
