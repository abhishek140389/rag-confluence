"""Deep-link fragment for a citation, computed from the retrieved hit's own heading_path (never from model text).

Measured on the live site (see README "Deep links"): Confluence Cloud heading id = page title and heading text, each
with spaces removed, joined by "-". Nested headings use only the most specific (last) heading. Other characters stay
as they are; the browser percent-decodes the fragment before matching the id, so we percent-encode everything but
letters, digits and "-._~:()".
"""
import re
from urllib.parse import quote

_SAFE = "-._~:()"
_MAX_ANCHOR = 512
# parse's _inline writes these into heading text: **bold**, *italic*, `code`, [text](href). Images are dropped by parse.
_LINK = re.compile(r"\[([^\[\]]*)\]\((?:[^()\s]|\([^()\s]*\))*\)")
_CODE = re.compile(r"`([^`]*)`")
_BOLD = re.compile(r"\*\*([^*]+)\*\*")
_ITALIC = re.compile(r"\*([^*]+)\*")


def _plain(heading: str) -> str | None:
    """Undo parse's inline markdown to get the text Confluence builds the id from. None if a marker is left over
    (a literal marker in the real heading, or something unexpected): safer to link to the page top."""
    if "![" in heading:  # markdown image: parse never emits one, so this is literal text
        return None
    for _ in range(3):  # links may wrap bold, so peel until stable
        heading = _CODE.sub(r"\1", _LINK.sub(r"\1", heading))
        heading = _ITALIC.sub(r"\1", _BOLD.sub(r"\1", heading))
    return None if re.search(r"[*`\[\]]|\]\(", heading) else heading


def _is_attachment(chunk_id: str) -> bool:
    parts = chunk_id.split(":")
    return len(parts) == 4 and parts[1].startswith("att")


def confluence_anchor(heading_path: list[str]) -> str | None:
    """-> percent-encoded id, or None when the hit should link to the page top."""
    if len(heading_path) < 2:
        return None
    if any("[REDACTED:" in s for s in (heading_path[0], heading_path[-1])):
        return None
    plain = _plain(heading_path[-1])
    if plain is None:
        return None
    title, heading = "".join(heading_path[0].split()), "".join(plain.split())  # title is plain text already
    if not title or not heading:
        return None
    anchor = quote(f"{title}-{heading}", safe=_SAFE)
    return anchor if len(anchor) <= _MAX_ANCHOR else None


def _ambiguous(hit: dict, others: list[dict]) -> bool:
    """Another used hit on the same page has the same last heading in a different section: the id could mean either."""
    sec = hit["chunk_id"].split(":")[1:2]
    return any(o["page_id"] == hit["page_id"] and o["heading_path"][-1:] == hit["heading_path"][-1:]
               and o["chunk_id"].split(":")[1:2] != sec for o in others)


def deep_link(hit: dict, used: list[dict] = ()) -> str:
    """The hit's url with a heading fragment when one is safe to add, else the url unchanged."""
    url = hit["url"]
    if "#" in url or _is_attachment(hit["chunk_id"]) or _ambiguous(hit, used):
        return url
    anchor = confluence_anchor(hit["heading_path"])
    return f"{url}#{anchor}" if anchor else url
