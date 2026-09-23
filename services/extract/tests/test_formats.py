import io
import shutil
import zipfile

import pytest
from extract.formats import (
    PDF_TIMEOUT_S,
    ZipBombError,
    ZIP_MAX_MEMBERS,
    ZIP_MAX_UNCOMPRESSED,
    check_zip_bounds,
    extract_docx,
    extract_image,
    extract_pdf,
    extract_plain_text,
    extract_pptx,
    extract_xlsx,
)
from pdf_helper import make_pdf


# --- PDF -----------------------------------------------------------------

def test_extract_pdf_one_section_per_page():
    pdf = make_pdf("Hello World", "Second Page")
    sections = extract_pdf(pdf, "doc.pdf")
    assert [s["heading_path"] for s in sections] == [["doc.pdf", "p. 1"], ["doc.pdf", "p. 2"]]
    assert "Hello World" in sections[0]["markdown"]
    assert "Second Page" in sections[1]["markdown"]


def test_extract_pdf_near_empty_page_kept_with_warning(capfd):
    # Extraction runs in a subprocess (see extract_pdf's timeout wrapper), so the warning is
    # logged there; check the process's stderr rather than caplog, which only sees this process.
    pdf = make_pdf("Hi", "")  # "Hi" is <20 chars (near-empty, kept); "" is empty (skipped, decision 15)
    sections = extract_pdf(pdf, "doc.pdf")
    assert len(sections) == 1  # the empty page produces no section at all
    assert sections[0]["markdown"] == "Hi"
    err = capfd.readouterr().err
    assert "near-empty" in err
    assert "no extractable text" in err


def test_extract_pdf_timeout(monkeypatch):
    """Deliberate-break style test: force the timeout wrapper to fire immediately (no real 60s
    sleep in the test suite) and confirm a hung/slow PDF is caught and raised, not left to hang."""
    import extract.formats as formats

    class FakeConn:
        def poll(self, timeout=None):
            return False  # never has anything ready within timeout

        def recv(self):
            raise AssertionError("recv() should not be called when poll() timed out")

        def close(self):
            pass

    class FakeProcess:
        def __init__(self, target, args):
            pass

        def start(self):
            pass

        def join(self, timeout=None):
            pass  # never finishes within timeout

        def is_alive(self):
            return True  # still "running" once the timeout elapses

        def terminate(self):
            pass

        def kill(self):
            pass

    class FakeCtx:
        def Pipe(self, duplex=True):
            return FakeConn(), FakeConn()

        def Process(self, target, args):
            return FakeProcess(target, args)

    monkeypatch.setattr(formats.multiprocessing, "get_context", lambda name: FakeCtx())
    with pytest.raises(TimeoutError):
        extract_pdf(make_pdf("Hello"), "slow.pdf", timeout=60)


def test_extract_pdf_large_real_pdf_does_not_deadlock_on_queue_buffer():
    """Reproduces the actual reported bug: a Queue-based parent that calls join(timeout) before
    reading the child's result deadlocks once the pickled payload exceeds the OS pipe's small
    (~64KB) buffer, because the child blocks on the write and can never reach process exit. This
    builds a real PDF with well over 64KB of extractable text and runs it through the real
    (non-mocked) extraction path with a normal timeout, in a spawned child process exactly as
    production does. If the deadlock wrapper regresses to join-before-read, this test hangs/times
    out instead of asserting a failure — pytest's own suite-level wall clock is enough to expose it
    as a failure in CI rather than silently passing."""
    long_paragraph = "Lorem ipsum dolor sit amet consectetur adipiscing elit. " * 1300  # ~74KB
    pdf = make_pdf(long_paragraph)
    sections = extract_pdf(pdf, "big.pdf", timeout=PDF_TIMEOUT_S)
    assert len(sections) == 1
    assert len(sections[0]["markdown"]) > 65536  # bigger than a Queue's OS pipe buffer
    assert "Lorem ipsum" in sections[0]["markdown"]


# --- Plain text ------------------------------------------------------------

def test_extract_plain_text_utf8():
    sections = extract_plain_text("hello café".encode("utf-8"), "notes.txt")
    assert sections == [{"heading_path": ["notes.txt"], "markdown": "hello café"}]


def test_extract_plain_text_utf8_bom():
    data = b"\xef\xbb\xbf" + "hello".encode("utf-8")
    sections = extract_plain_text(data, "notes.txt")
    assert sections[0]["markdown"] == "hello"


def test_extract_plain_text_latin1_fallback(caplog):
    data = "café".encode("latin-1")  # not valid utf-8 (0xe9 alone)
    with caplog.at_level("WARNING"):
        sections = extract_plain_text(data, "notes.txt")
    assert sections[0]["markdown"] == "café"
    assert any("latin-1" in r.message for r in caplog.records)


# --- DOCX ------------------------------------------------------------------

def test_extract_docx_headings_and_table():
    import docx

    doc = docx.Document()
    doc.add_paragraph("Intro text", style=None)
    doc.add_heading("Section One", level=1)
    doc.add_paragraph("Body under section one.")
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "A"
    table.rows[0].cells[1].text = "B"
    table.rows[1].cells[0].text = "1"
    table.rows[1].cells[1].text = "2"
    doc.add_heading("Sub Section", level=2)
    doc.add_paragraph("Body under sub section.")

    buf = io.BytesIO()
    doc.save(buf)
    sections = extract_docx(buf.getvalue(), "doc.docx")

    assert sections[0]["heading_path"] == ["doc.docx"]
    assert "Intro text" in sections[0]["markdown"]
    assert sections[1]["heading_path"] == ["doc.docx", "Section One"]
    assert "Body under section one." in sections[1]["markdown"]
    assert "| A | B |" in sections[1]["markdown"]
    assert sections[2]["heading_path"] == ["doc.docx", "Section One", "Sub Section"]
    assert "Body under sub section." in sections[2]["markdown"]


def test_extract_docx_zip_bomb_rejected(monkeypatch):
    import docx

    doc = docx.Document()
    doc.add_paragraph("hello")
    buf = io.BytesIO()
    doc.save(buf)
    data = buf.getvalue()

    monkeypatch.setattr("extract.formats.ZIP_MAX_UNCOMPRESSED", 10)  # tiny cap this docx will exceed
    with pytest.raises(ZipBombError):
        extract_docx(data, "doc.docx")


# --- XLSX ------------------------------------------------------------------

def test_extract_xlsx_rows_as_key_value_lines():
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.append(["Name", "Age"])
    ws.append(["Alice", 30])
    ws.append(["Bob", 25])
    buf = io.BytesIO()
    wb.save(buf)

    sections = extract_xlsx(buf.getvalue(), "book.xlsx")
    assert sections[0]["heading_path"] == ["book.xlsx", "Sheet1"]
    assert "Name: Alice; Age: 30" in sections[0]["markdown"]
    assert "Name: Bob; Age: 25" in sections[0]["markdown"]


def test_extract_xlsx_empty_sheet_skipped(caplog):
    import openpyxl

    wb = openpyxl.Workbook()
    wb.active.title = "Empty"
    buf = io.BytesIO()
    wb.save(buf)

    with caplog.at_level("WARNING"):
        sections = extract_xlsx(buf.getvalue(), "book.xlsx")
    assert sections == []
    assert any("Empty" in r.message for r in caplog.records)


# --- PPTX --------------------------------------------------------------

def test_extract_pptx_title_body_and_notes():
    from pptx import Presentation

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "My Title"
    body = slide.placeholders[1]
    body.text_frame.text = "Bullet point text"
    notes = slide.notes_slide.notes_text_frame
    notes.text = "Speaker notes here"

    buf = io.BytesIO()
    prs.save(buf)
    sections = extract_pptx(buf.getvalue(), "deck.pptx")

    assert sections[0]["heading_path"] == ["deck.pptx", "My Title"]
    assert "Bullet point text" in sections[0]["markdown"]
    assert "Notes:" in sections[0]["markdown"]
    assert "Speaker notes here" in sections[0]["markdown"]


def test_extract_pptx_untitled_slide_uses_index():
    from pptx import Presentation

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank layout, no title placeholder
    txbox = slide.shapes.add_textbox(0, 0, 100, 100)
    txbox.text_frame.text = "Just some text"
    buf = io.BytesIO()
    prs.save(buf)

    sections = extract_pptx(buf.getvalue(), "deck.pptx")
    assert sections[0]["heading_path"] == ["deck.pptx", "Slide 1"]


# --- Images / OCR ------------------------------------------------------------------

def test_extract_image_calls_pytesseract(monkeypatch):
    from PIL import Image

    calls = []

    def fake_image_to_string(image, lang=None, timeout=0):
        calls.append((lang, timeout))
        return "MOCKED TEXT\n"

    monkeypatch.setattr("pytesseract.image_to_string", fake_image_to_string)

    img = Image.new("RGB", (10, 10), color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    sections = extract_image(buf.getvalue(), "scan.png")
    assert sections == [{"heading_path": ["scan.png"], "markdown": "MOCKED TEXT"}]
    assert calls == [("eng+fin", 60)]


def test_extract_image_no_text_is_empty_not_error(monkeypatch):
    from PIL import Image

    monkeypatch.setattr("pytesseract.image_to_string", lambda image, lang=None, timeout=0: "   \n")
    img = Image.new("RGB", (10, 10), color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    assert extract_image(buf.getvalue(), "diagram.png") == []


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="real tesseract binary not on PATH")
def test_extract_image_real_ocr_end_to_end():
    """Only runs on a machine with the real tesseract binary. Renders known text onto a blank
    image and confirms OCR reads it back, proving the pytesseract wiring (not just the mock)."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (200, 60), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((10, 10), "HELLO", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    sections = extract_image(buf.getvalue(), "hello.png")
    assert sections and "HELLO" in sections[0]["markdown"].upper()


# --- Zip bounds (shared by docx/xlsx/pptx) ----------------------------------

def _make_zip(n_members: int, member_size: int) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(n_members):
            zf.writestr(f"f{i}.txt", "x" * member_size)
    return buf.getvalue()


def test_check_zip_bounds_rejects_too_many_members():
    data = _make_zip(5, 1)
    import extract.formats as formats
    old = formats.ZIP_MAX_MEMBERS
    formats.ZIP_MAX_MEMBERS = 3
    try:
        with pytest.raises(ZipBombError):
            check_zip_bounds(data, "bomb.docx")
    finally:
        formats.ZIP_MAX_MEMBERS = old


def test_check_zip_bounds_rejects_too_large():
    data = _make_zip(1, 1000)
    import extract.formats as formats
    old = formats.ZIP_MAX_UNCOMPRESSED
    formats.ZIP_MAX_UNCOMPRESSED = 100
    try:
        with pytest.raises(ZipBombError):
            check_zip_bounds(data, "bomb.docx")
    finally:
        formats.ZIP_MAX_UNCOMPRESSED = old


def test_check_zip_bounds_passes_normal_zip():
    data = _make_zip(3, 10)
    check_zip_bounds(data, "fine.docx")  # no raise
