"""Confluence storage format (XHTML + ac:/ri: macros) -> heading-scoped markdown sections."""
from __future__ import annotations

from collections.abc import Sequence

from bs4 import BeautifulSoup, CData, Comment, NavigableString, Tag
from langchain_core.documents import BaseDocumentTransformer, Document

# macros with no retrievable content
DROP_MACROS = {"toc", "children", "pagetree", "recently-updated", "livesearch", "excerpt-include"}
HEADINGS = {f"h{i}": i for i in range(1, 7)}


def _inline(node) -> str:
    if isinstance(node, Comment):
        return ""
    if isinstance(node, (NavigableString, CData)):
        return str(node)
    name = node.name
    inner = "".join(_inline(c) for c in node.children)
    if name in ("strong", "b"):
        return f"**{inner.strip()}**" if inner.strip() else ""
    if name in ("em", "i"):
        return f"*{inner.strip()}*" if inner.strip() else ""
    if name == "code":
        return f"`{inner}`"
    if name == "br":
        return "\n"
    if name == "a":
        href = node.get("href", "")
        return f"[{inner.strip()}]({href})" if href and inner.strip() else inner
    if name == "ac:link":
        title = node.find("ac:plain-text-link-body")
        ref = node.find("ri:page")
        return (title.get_text() if title else ref.get("ri:content-title", "") if ref else inner).strip()
    if name == "ac:structured-macro" and node.get("ac:name") in DROP_MACROS:
        return ""
    if name in ("ac:parameter", "ac:image", "ri:attachment"):
        return ""
    return inner


def _table(tbl: Tag) -> str:
    rows = []
    for tr in tbl.find_all("tr"):
        cells = [" ".join(_inline(c).split()).replace("|", "\\|") for c in tr.find_all(["th", "td"], recursive=False)]
        if cells:
            rows.append(cells)
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * width]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def _list(lst: Tag, depth: int = 0) -> str:
    lines = []
    for i, li in enumerate(lst.find_all("li", recursive=False), 1):
        bullet = f"{i}." if lst.name == "ol" else "-"
        own = "".join(_inline(c) for c in li.children if not (isinstance(c, Tag) and c.name in ("ul", "ol")))
        lines.append("  " * depth + f"{bullet} {' '.join(own.split())}")
        for sub in li.find_all(["ul", "ol"], recursive=False):
            lines.append(_list(sub, depth + 1))
    return "\n".join(lines)


def _blocks(node: Tag):
    """Yield ('heading', level, text) or ('block', markdown) in document order."""
    for child in node.children:
        if isinstance(child, (Comment,)) or (isinstance(child, NavigableString) and not child.strip()):
            continue
        if isinstance(child, NavigableString):
            yield ("block", " ".join(str(child).split()))
            continue
        name = child.name
        if name in HEADINGS:
            yield ("heading", HEADINGS[name], " ".join(_inline(child).split()))
        elif name == "p":
            t = " ".join(_inline(child).split())
            if t:
                yield ("block", t)
        elif name in ("ul", "ol"):
            yield ("block", _list(child))
        elif name == "table":
            t = _table(child)
            if t:
                yield ("block", t)
        elif name == "pre":
            yield ("block", f"```\n{child.get_text()}\n```")
        elif name == "blockquote":
            t = " ".join(child.get_text(" ").split())
            if t:
                yield ("block", f"> {t}")
        elif name == "ac:structured-macro":
            macro = child.get("ac:name")
            if macro in DROP_MACROS:
                continue
            if macro == "code":
                body = child.find("ac:plain-text-body")
                lang = child.find("ac:parameter", {"ac:name": "language"})
                yield ("block", f"```{lang.get_text() if lang else ''}\n{body.get_text() if body else ''}\n```")
            else:  # info/note/panel/expand etc: keep the rich body, else a plain-text body (noformat)
                rich = child.find("ac:rich-text-body")
                plain = child.find("ac:plain-text-body")
                if rich is not None:
                    yield from _blocks(rich)
                elif plain is not None and plain.get_text().strip():
                    yield ("block", f"```\n{plain.get_text()}\n```")
        elif isinstance(child, Tag):
            if child.find(True):
                yield from _blocks(child)
            else:
                t = " ".join(_inline(child).split())
                if t:
                    yield ("block", t)


def parse_storage(html: str, title: str) -> list[dict]:
    """Return [{heading_path, markdown}], one per non-empty heading scope.
    heading_path always starts with the page title."""
    soup = BeautifulSoup(html, "html.parser")
    path: list[tuple[int, str]] = []  # (level, text)
    sections: list[dict] = []
    buf: list[str] = []

    def flush():
        text = "\n\n".join(b for b in buf if b).strip()
        if text:
            sections.append({"heading_path": [title] + [h for _, h in path], "markdown": text})
        buf.clear()

    for item in _blocks(soup):
        if item[0] == "heading":
            flush()
            _, level, text = item
            while path and path[-1][0] >= level:
                path.pop()
            if text:
                path.append((level, text))
        else:
            buf.append(item[1])
    flush()
    return sections


class StorageToSections(BaseDocumentTransformer):
    """Document(page_content=storage html, metadata has title) -> one Document per heading section.
    Metadata is inherited plus heading_path, so LangChain splitters can run on the output as-is."""

    def transform_documents(self, documents: Sequence[Document], **kwargs) -> Sequence[Document]:
        return [
            Document(page_content=s["markdown"], metadata={**d.metadata, "heading_path": s["heading_path"]})
            for d in documents
            for s in parse_storage(d.page_content, d.metadata["title"])
        ]
