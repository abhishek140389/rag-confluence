from urllib.parse import unquote

import pytest
from rag_common import check

from answer.__main__ import parse_reply
from answer.anchors import deep_link, heading_fragment

URL = "https://x/wiki/spaces/S/pages/1/T"


def h(hp, chunk_id="1:0:0", url=URL, page_id="1"):
    return {"chunk_id": chunk_id, "page_id": page_id, "title": "T", "url": url, "heading_path": hp}


# heading text -> id: public Atlassian template page headings measured from the DOM, plus one invented space-only heading
MEASURED = [
    ("Welcome to Confluence!", "Welcome-to-Confluence!"),
    ("Confluence 101", "Confluence-101"),
    ("\U0001f5c3️ Spaces", "\U0001f5c3️-Spaces"),
    ("\U0001f4c4 Content types", "\U0001f4c4-Content-types"),
    ("Creating purposeful content", "Creating-purposeful-content"),
    ("✏️ Real—time editing", "✏️-Real—time-editing"),
    ("\U0001f9f0 Elements", "\U0001f9f0-Elements"),
    ("\U0001f4cf Tables", "\U0001f4cf-Tables"),
    ("\U0001f4f8 Header images and emojis", "\U0001f4f8-Header-images-and-emojis"),
    ("\U0001f4acComments and mentions", "\U0001f4acComments-and-mentions"),
    ("What’s next?", "What’s-next?"),
    ("Jira ❤️ Confluence", "Jira-❤️-Confluence"),
    ("Acme Storefront Build Notes", "Acme-Storefront-Build-Notes"),
]


@pytest.mark.parametrize("text,want", MEASURED)
def test_measured_ids_round_trip(text, want):
    frag = heading_fragment(h(["Page Title", text]))
    assert frag.isascii() and unquote(frag) == want
    assert deep_link(h(["Page Title", text])) == f"{URL}#{frag}"


def test_no_title_prefix_and_last_heading_only():
    assert deep_link(h(["Ti tle", "Intro", "Deep Dive"])) == URL + "#Deep-Dive"


def test_reserved_characters_are_percent_encoded():
    frag = heading_fragment(h(["T", "Q&A? #1 100% ok"]))
    assert "?" not in frag and "#" not in frag and "%" in frag and " " not in frag
    assert unquote(frag) == "Q&A?-#1-100%-ok"
    assert "%3F" in frag and "%23" in frag and "%25" in frag


@pytest.mark.parametrize("hp,want", [
    (["T", "**Setup**"], "Setup"),
    (["T", "*Setup* now"], "Setup-now"),
    (["T", "Run `x`"], "Run-x"),
    (["T", "See [G](https://e.test/x)"], "See-G"),
    (["T", "[**G** guide](https://e.test/a_(b))"], "G-guide"),
])
def test_inline_markdown_is_stripped(hp, want):
    assert unquote(heading_fragment(h(hp))) == want


@pytest.mark.parametrize("bad", ["2 * 3", "a`b", "![alt](src)", "[x] done", "**open", "2*3*4"])
def test_leftover_marker_gets_no_fragment(bad):
    assert deep_link(h(["T", bad])) == URL


@pytest.mark.parametrize("bad", ['x" onclick=alert(1) y', "javascript:alert(1)", "a#b?c", "50%", "<script>x</script>",
                                 "a'b\\c d", "ab‮cd ef", "a⁦b"])
def test_hostile_heading_is_inert(bad):
    out = deep_link(h(["T", bad]))
    base, frag = out.split("#", 1)
    assert base == URL and "#" not in frag and "?" not in frag
    assert all(c.isascii() and (c.isalnum() or c in "!-._~%") for c in frag)


@pytest.mark.parametrize("bad", ["a\nb", "a\tb", "a b", " lead", "trail ", "two  spaces", "", " "])
def test_unverified_whitespace_gets_no_fragment(bad):
    assert deep_link(h(["T", bad])) == URL


def test_attachment_chunk_gets_no_fragment():
    assert deep_link(h(["T", "file.pdf", "Sec"], chunk_id="1:att99:0:0")) == URL


def test_page_title_only_and_existing_fragment_left_alone():
    assert deep_link(h(["T"])) == URL and deep_link(h([])) == URL
    assert deep_link(h(["T", "S"], url="https://x/p#old")) == "https://x/p#old"


@pytest.mark.parametrize("hp", [["T", "Key [REDACTED:api_token]"], ["Key [REDACTED:api_token]", "Sec"]])
def test_redaction_marker_gets_no_fragment(hp):
    assert deep_link(h(hp)) == URL


def test_length_cap():
    assert deep_link(h(["T", "a" * 100_000])) == URL
    assert deep_link(h(["T", "a" * 500])).endswith("#" + "a" * 500)


def test_ambiguous_duplicate_heading_across_used_hits_gets_no_fragment():
    a, b = h(["T", "Setup"], "1:0:0"), h(["T", "Setup"], "1:3:0")
    assert deep_link(a, [a, b]) == URL and deep_link(b, [a, b]) == URL
    assert deep_link(a, [a]).endswith("#Setup")
    same_section = h(["T", "Setup"], "1:0:1")
    other_page = h(["T", "Setup"], "2:1:0", page_id="2")
    assert deep_link(a, [a, same_section, other_page]).endswith("#Setup")


def test_citation_url_has_fragment_and_passes_contract():
    hit = h(["Ti tle", "Kysymys ä"])
    text, cites, _ = parse_reply("See [1].", [hit])
    assert cites[0]["url"] == URL + "#Kysymys-%C3%A4"
    check({"schema_version": 1, "request_id": "r", "answer": text, "refused": False, "citations": cites,
           "prompt_version": "answer.v2", "model_id": "m", "timings_ms": {"retrieve": 1, "llm": 1, "total": 2}}, "answer_response.v1")


def test_real_italic_still_works_and_math_stars_do_not():
    assert unquote(heading_fragment(h(["T", "*Setup* now"]))) == "Setup-now"
    assert unquote(heading_fragment(h(["T", "A *b* c"]))) == "A-b-c"
    assert deep_link(h(["T", "2*3*4"])) == URL
