import pytest
from rag_common import check

from answer.__main__ import parse_reply
from answer.anchors import confluence_anchor, deep_link


def h(hp, chunk_id="1:0:0", url="https://x/wiki/spaces/S/pages/1/T"):
    return {"chunk_id": chunk_id, "page_id": "1", "title": "T", "url": url, "heading_path": hp}


@pytest.mark.parametrize("hp,want", [
    (["Ab", "Cd Ef"], "Ab-CdEf"),                           # spaces removed in heading
    (["My Page (1)", "Sec"], "MyPage(1)-Sec"),              # spaces removed in title, parens kept
    (["A_B C", "x"], "A_BC-x"),                             # underscores kept
    (["T", "Intro", "Deep  Dive "], "T-DeepDive"),          # last heading only, trailing and double spaces
    (["T", "Note:"], "T-Note:"),                            # colon kept
    (["T", "Q&A/ok?"], "T-Q%26A%2Fok%3F"),                  # reserved characters encoded
    (["T", "Kysymys ä"], "T-Kysymys%C3%A4"),                # non-ascii percent-encoded UTF-8
    (["T", "1st Step"], "T-1stStep"),                       # leading digit
    (["T", "a b" * 60], "T-" + "ab" * 60),                  # long heading not truncated
    (["T", "Same"], "T-Same"),                              # repeated headings give the same id (first occurrence)
])
def test_algorithm(hp, want):
    assert confluence_anchor(hp) == want


@pytest.mark.parametrize("hp", [["T"], [], ["T", ""], ["T", "  "], ["T", "Key [REDACTED:api_token]"], ["", "Sec"]])
def test_no_anchor(hp):
    assert confluence_anchor(hp) is None


def test_deep_link_appends_fragment_from_last_heading_not_title():
    assert deep_link(h(["Ti tle", "A", "B C"])) == "https://x/wiki/spaces/S/pages/1/T#Title-BC"


def test_attachment_chunk_gets_no_fragment():
    hit = h(["T", "file.pdf", "Sec"], chunk_id="1:att99:0:0")
    assert deep_link(hit) == hit["url"]


def test_page_title_only_and_existing_fragment_left_alone():
    assert deep_link(h(["T"])) == "https://x/wiki/spaces/S/pages/1/T"
    assert deep_link(h(["T", "S"], url="https://x/p#old")) == "https://x/p#old"


def test_redaction_marker_gets_no_fragment():
    hit = h(["T", "Token [REDACTED:api_token]"])
    assert deep_link(hit) == hit["url"]


@pytest.mark.parametrize("bad", ['x" onclick=alert(1) y', "javascript:alert(1)", "a#b", "<script>", "a\nb\x00c", "a'b", "a\\b"])
def test_hostile_heading_is_inert(bad):
    out = deep_link(h(["T", bad]))
    base, frag = out.split("#", 1)
    assert base == "https://x/wiki/spaces/S/pages/1/T" and "#" not in frag
    assert not any(c in frag for c in ' "<>\'\\`\n\r\t\x00')
    assert all(c.isascii() and (c.isalnum() or c in "-._~:()%") for c in frag)


def test_citation_url_has_fragment_and_passes_contract():
    hit = h(["Ti tle", "Kysymys ä"])
    text, cites, _ = parse_reply("See [1].", [hit])
    assert cites[0]["url"].endswith("#Title-Kysymys%C3%A4")
    check({"schema_version": 1, "request_id": "r", "answer": text, "refused": False, "citations": cites,
           "prompt_version": "answer.v2", "model_id": "m", "timings_ms": {"retrieve": 1, "llm": 1, "total": 2}}, "answer_response.v1")


@pytest.mark.parametrize("hp,want", [
    (["T", "**Setup**"], "T-Setup"),
    (["T", "*Setup* now"], "T-Setupnow"),
    (["T", "Run `x`"], "T-Runx"),
    (["T", "See [G](https://e.test/x)"], "T-SeeG"),
    (["T", "[**G** guide](https://e.test/a_(b))"], "T-Gguide"),
    (["T", "Note: **a** and `b`"], "T-Note:aandb"),
])
def test_inline_markdown_from_parse_is_stripped(hp, want):
    assert confluence_anchor(hp) == want


@pytest.mark.parametrize("bad", ["2 * 3", "a`b", "![alt](src)", "[x] done", "**open"])
def test_unbalanced_or_leftover_marker_gets_no_fragment(bad):
    assert confluence_anchor(["T", bad]) is None


def test_real_parse_output_shape():
    # Replicates the strings services/parse/src/parse/storage.py emits for these invented headings (parse is not
    # importable from this venv): <h2><strong>Setup</strong></h2>, Run <code>sync</code>, <a href=..>See Guide</a>.
    heads = ["**Setup**", "Run `sync`", "[See Guide](https://e.test/x)", "*Very* **bold** [`c`](https://e.test)"]
    assert [confluence_anchor(["Demo Page", x]) for x in heads] == [
        "DemoPage-Setup", "DemoPage-Runsync", "DemoPage-SeeGuide", "DemoPage-Veryboldc"]


def test_redaction_in_title_gets_no_fragment():
    assert confluence_anchor(["Key [REDACTED:api_token]", "Sec"]) is None


def test_overlong_anchor_gets_no_fragment():
    assert confluence_anchor(["T", "a" * 100_000]) is None
    assert confluence_anchor(["T", "a" * 500]) is not None


def test_ambiguous_duplicate_heading_across_used_hits_gets_no_fragment():
    a, b = h(["T", "Setup"], "1:0:0"), h(["T", "Setup"], "1:3:0")
    assert deep_link(a, [a, b]) == a["url"]
    assert deep_link(a, [a]).endswith("#T-Setup")
    same_section = h(["T", "Setup"], "1:0:1")          # same section: not ambiguous
    other_page = {**h(["T", "Setup"], "2:1:0"), "page_id": "2"}
    assert deep_link(a, [a, same_section, other_page]).endswith("#T-Setup")
