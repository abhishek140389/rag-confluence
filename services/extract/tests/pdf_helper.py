"""Hand-built minimal single-page PDFs for tests. pypdf's own writer has no text-drawing API
(that needs reportlab, not a dependency here), so tests build the raw PDF objects directly:
a Catalog -> Pages -> Page with a content stream of `BT ... Tj ET` text-showing operators, which
pypdf's reader can extract text back out of."""


def make_pdf(*page_texts: str) -> bytes:
    """One page per string in page_texts. An empty string produces a page with no text operators
    (used to test the near-empty-page warning path)."""
    n = len(page_texts)
    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [" + b" ".join(f"{3 + i} 0 R".encode() for i in range(n)) + b"] /Count " + str(n).encode() + b" >>",
    ]
    content_obj_start = 3 + n
    for i in range(n):
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {content_obj_start + n} 0 R >> >> "
            f"/Contents {content_obj_start + i} 0 R >>".encode()
        )
    for text in page_texts:
        escaped = text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
        content = f"BT /F1 24 Tf 72 700 Td ({escaped}) Tj ET".encode() if text else b""
        objs.append(b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = b"%PDF-1.4\n"
    offsets = [0]
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref_off = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets[1:]:
        out += f"{off:010d} 00000 n \n".encode()
    out += b"trailer\n<< /Size " + str(len(objs) + 1).encode() + b" /Root 1 0 R >>\nstartxref\n" + str(xref_off).encode() + b"\n%%EOF"
    return out
