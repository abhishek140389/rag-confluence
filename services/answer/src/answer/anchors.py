"""Deep-link for a citation: Confluence's own heading id, computed from the retrieved hit's heading_path (never from
model text). Measured in a real browser: id = the heading's plain text with each space replaced by "-", nothing else
changed, no page-title prefix (see README "Deep links")."""
import re
from urllib.parse import quote

_MAX_ANCHOR = 512
# parse's _inline writes these into heading text: **bold**, *italic*, `code`, [text](href). Images are dropped by parse.
_LINK = re.compile(r"\[([^\[\]]*)\]\((?:[^()\s]|\([^()\s]*\))*\)")
_CODE = re.compile(r"`([^`]*)`")
_BOLD = re.compile(r"\*\*([^*]+)\*\*")
_ITALIC = re.compile(r"(?<![\w*])\*([^*\s][^*]*?)\*(?![\w*])")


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


def _ambiguous(hit: dict, others) -> bool:
    """Another used hit on the same page has the same last heading in a different section."""
    sec = hit["chunk_id"].split(":")[1:2]
    return any(o["page_id"] == hit["page_id"] and o["heading_path"][-1:] == hit["heading_path"][-1:]
               and o["chunk_id"].split(":")[1:2] != sec for o in others)


def heading_fragment(hit: dict, used=()) -> str | None:
    """-> percent-encoded id (no leading "#"), or None when the hit should link to the page top."""
    hp = hit["heading_path"]
    if len(hp) < 2 or "#" in hit["url"] or _is_attachment(hit["chunk_id"]) or _ambiguous(hit, used):
        return None
    if any("[REDACTED:" in x for x in (hp[0], hp[-1])):
        return None
    plain = _plain(hp[-1])
    # Unverified how Confluence encodes edge or repeated spaces, and other whitespace: link to the page instead.
    if not plain or plain != plain.strip() or re.search(r"[^\S ]|  ", plain):
        return None
    frag = quote(plain.replace(" ", "-"), safe="!-._~")
    return frag if len(frag) <= _MAX_ANCHOR else None


def deep_link(hit: dict, used=()) -> str:
    """The hit's url with a heading fragment when one is safe to add, else the url unchanged."""
    frag = heading_fragment(hit, used)
    return f"{hit['url']}#{frag}" if frag else hit["url"]
