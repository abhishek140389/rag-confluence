"""Per-format bytes -> [{heading_path, markdown}] sections, same shape as parse.storage.parse_storage
so chunk treats page and attachment sections identically.

Security caps enforced here (see plan.md / attachment-ingestion brief):
- ZIP_MAX_UNCOMPRESSED (50MB) and ZIP_MAX_MEMBERS (10,000) checked via zipfile member metadata
  *before* the format library (python-docx/openpyxl/python-pptx) ever opens the archive.
- PDF extraction runs under PDF_TIMEOUT_S (60s) wall-clock.
- OCR runs under OCR_TIMEOUT_S (60s), via pytesseract's own native timeout parameter.
Callers (extract.__main__) are responsible for the 1,000,000 char total cap and NUL/control-char
stripping, since those apply across all sections of one attachment, not per-format.
"""
from __future__ import annotations

import io
import logging
import multiprocessing
import zipfile

from pypdf import PdfReader

log = logging.getLogger("extract.formats")

ZIP_MAX_UNCOMPRESSED = 50 * 1024 * 1024  # 50 MB
ZIP_MAX_MEMBERS = 10_000
PDF_TIMEOUT_S = 60
OCR_TIMEOUT_S = 60


class ZipBombError(ValueError):
    """A DOCX/XLSX/PPTX (all zip containers) exceeded the size or member-count cap."""


def check_zip_bounds(data: bytes, filename: str) -> None:
    """Raise ZipBombError if the zip's member count or total uncompressed size is over cap.
    Must be called before python-docx/openpyxl/python-pptx open the same bytes."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        infos = zf.infolist()
        if len(infos) > ZIP_MAX_MEMBERS:
            raise ZipBombError(f"{filename}: {len(infos)} zip members exceeds cap {ZIP_MAX_MEMBERS}")
        total = sum(i.file_size for i in infos)
        if total > ZIP_MAX_UNCOMPRESSED:
            raise ZipBombError(f"{filename}: {total} bytes uncompressed exceeds cap {ZIP_MAX_UNCOMPRESSED}")


# --- PDF ---------------------------------------------------------------

def _extract_pdf(data: bytes, filename: str, conn: "multiprocessing.connection.Connection") -> None:
    """Runs in a subprocess so a hung/malicious PDF can be killed by the timeout wrapper. Sends the
    result over a Pipe, not a Queue: a Queue's OS pipe buffer is only ~64KB, and a real-sized PDF's
    extracted text easily exceeds that, so the child would block on the write and never reach exit
    (a Pipe's send()/recv() is not subject to that same small-buffer deadlock for our usage, since
    the parent is always waiting on poll()/recv() rather than join()-ing first)."""
    try:
        reader = PdfReader(io.BytesIO(data))
        sections = []
        for i, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            if not text:
                # decision 15: an empty page produces no section at all (extracted_attachment.v2
                # requires non-empty markdown per section); a "(no extractable text)" placeholder
                # would be junk that still gets embedded and can surface as a search result.
                log.warning("%s p.%d: no extractable text, page skipped", filename, i)
                continue
            if len(text) < 20:
                log.warning("%s p.%d: near-empty extracted text (%d chars); scanned-PDF OCR is out of scope", filename, i, len(text))
            sections.append({"heading_path": [filename, f"p. {i}"], "markdown": text})
        conn.send(("ok", sections))
    except Exception as e:  # pragma: no cover - defensive, surfaced as a failure record by the caller
        conn.send(("error", str(e)))
    finally:
        conn.close()


def extract_pdf(data: bytes, filename: str, timeout: int = PDF_TIMEOUT_S) -> list[dict]:
    """One section per page. A page with near-empty text is kept (with a warning), not dropped:
    this project has no OCR-for-scanned-PDFs, a documented gap not a bug. Runs under a wall-clock
    timeout so one hostile/malformed PDF cannot hang the whole extract run.

    Uses a Pipe, polled from the parent, instead of join(timeout)-then-Queue.get(): joining before
    reading the result deadlocks once the child's payload is bigger than the pipe's small OS buffer
    (the child blocks on the write, so it can never reach join()'s exit condition)."""
    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_extract_pdf, args=(data, filename, child_conn))
    p.start()
    child_conn.close()  # only the child writes; close the parent's copy of the write end
    try:
        if not parent_conn.poll(timeout):
            p.terminate()
            p.join(5)
            if p.is_alive():
                p.kill()
                p.join()
            raise TimeoutError(f"{filename}: PDF extraction exceeded {timeout}s")
        status, payload = parent_conn.recv()
    finally:
        parent_conn.close()
    p.join()
    if status == "error":
        raise RuntimeError(f"{filename}: {payload}")
    return payload


# --- Plain text (.txt/.md/.csv/.log) -----------------------------------

def extract_plain_text(data: bytes, filename: str) -> list[dict]:
    """Decode utf-8-sig first (handles BOM or not), fall back to latin-1 (never raises: every byte
    0-255 is valid latin-1), with a warning since the fallback can misrender characters."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        log.warning("%s: not valid UTF-8, falling back to latin-1 (characters may be wrong)", filename)
        text = data.decode("latin-1")
    return [{"heading_path": [filename], "markdown": text}]


# --- DOCX ----------------------------------------------------------------

def _table_to_markdown(table) -> str:
    """Same pipe-table shape as parse.storage._table: header row, a --- separator, then data rows."""
    rows = [[" ".join(cell.text.split()).replace("|", "\\|") for cell in row.cells] for row in table.rows]
    rows = [r for r in rows if any(c for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * width]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def _heading_level(style_name: str) -> int | None:
    """"Heading 1".."Heading 9" -> 1..9; a bare "Heading"/"Title" style -> level 1; else None."""
    if not style_name.startswith("Heading") and style_name != "Title":
        return None
    digits = "".join(c for c in style_name if c.isdigit())
    return int(digits) if digits else 1


def extract_docx(data: bytes, filename: str) -> list[dict]:
    """Heading-stack mirrors parse.storage.parse_storage: a "Heading N" style pops the stack down
    to level N-1 then pushes itself, everything else (paragraphs, tables) accumulates under the
    current path in document order."""
    check_zip_bounds(data, filename)
    import docx  # python-docx

    doc = docx.Document(io.BytesIO(data))
    path: list[tuple[int, str]] = []  # (level, text)
    sections: list[dict] = []
    buf: list[str] = []

    def flush():
        text = "\n\n".join(b for b in buf if b).strip()
        if text:
            sections.append({"heading_path": [filename] + [h for _, h in path], "markdown": text})
        buf.clear()

    para_by_elem = {p._p: p for p in doc.paragraphs}
    table_by_elem = {t._tbl: t for t in doc.tables}
    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p") and child in para_by_elem:
            para = para_by_elem[child]
            style = (para.style.name or "") if para.style else ""
            text = para.text.strip()
            level = _heading_level(style)
            if level is not None:
                flush()
                while path and path[-1][0] >= level:
                    path.pop()
                if text:
                    path.append((level, text))
            elif text:
                buf.append(text)
        elif child.tag.endswith("}tbl") and child in table_by_elem:
            md = _table_to_markdown(table_by_elem[child])
            if md:
                buf.append(md)
    flush()
    return sections


# --- XLSX ------------------------------------------------------------------

def extract_xlsx(data: bytes, filename: str) -> list[dict]:
    """One section per sheet. First row is treated as headers; each subsequent row becomes
    "Header1: value1; Header2: value2; ...", empty rows skipped. A headerless/empty sheet is
    logged and skipped, not fatal to the rest of the file."""
    check_zip_bounds(data, filename)
    import openpyxl

    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    sections = []
    for ws in wb.worksheets:
        rows = [r for r in ws.iter_rows(values_only=True) if any(c is not None and str(c).strip() != "" for c in r)]
        if not rows:
            log.warning("%s sheet %r: empty, skipped", filename, ws.title)
            continue
        headers = [str(h) if h is not None else "" for h in rows[0]]
        lines = []
        for row in rows[1:]:
            pairs = [f"{h}: {v}" for h, v in zip(headers, row) if h and v is not None and str(v).strip() != ""]
            if pairs:
                lines.append("; ".join(pairs))
        if lines:
            sections.append({"heading_path": [filename, ws.title], "markdown": "\n".join(lines)})
        else:
            log.warning("%s sheet %r: header row only, no data rows, skipped", filename, ws.title)
    return sections


# --- PPTX --------------------------------------------------------------

def extract_pptx(data: bytes, filename: str) -> list[dict]:
    """One section per slide. Body text and speaker notes both included, notes delimited under
    a "Notes:" sub-line. A shape with no text (chart, embedded object) is logged, not silently
    treated as blank-but-complete."""
    check_zip_bounds(data, filename)
    from pptx import Presentation

    prs = Presentation(io.BytesIO(data))
    sections = []
    for i, slide in enumerate(prs.slides, 1):
        title = None
        body_lines = []
        for shape in slide.shapes:
            if not shape.has_text_frame:
                log.warning("%s slide %d: shape %r has no text frame (chart/image/OLE?), skipped", filename, i, getattr(shape, "shape_id", "?"))
                continue
            text = shape.text_frame.text.strip()
            if not text:
                log.warning("%s slide %d: text frame present but empty", filename, i)
                continue
            if shape == slide.shapes.title:
                title = text
            else:
                body_lines.append(text)
        notes = ""
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()

        heading = [filename, title if title else f"Slide {i}"]
        md_parts = list(body_lines)
        if notes:
            md_parts.append(f"Notes:\n{notes}")
        markdown = "\n\n".join(md_parts).strip()
        if markdown:
            sections.append({"heading_path": heading, "markdown": markdown})
    return sections


# --- Images (PNG/JPEG only, via OCR) ------------------------------------

def extract_image(data: bytes, filename: str, lang: str = "eng+fin", timeout: int = OCR_TIMEOUT_S) -> list[dict]:
    """OCR via pytesseract, which shells out to the tesseract binary; pytesseract's own `timeout`
    kwarg enforces the 60s wall-clock cap (raises pytesseract.RunTimeoutError on expiry). An image
    with no readable text (a diagram) yields an empty section list, which is fine, not an error."""
    from PIL import Image
    import pytesseract

    image = Image.open(io.BytesIO(data))
    text = pytesseract.image_to_string(image, lang=lang, timeout=timeout).strip()
    if not text:
        return []
    return [{"heading_path": [filename], "markdown": text}]
