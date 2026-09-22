import json

from parse.__main__ import run
from parse.storage import parse_storage


def test_heading_path_nests_and_resets():
    html = "<p>intro</p><h1>A</h1><p>a</p><h2>A1</h2><p>a1</p><h2>A2</h2><p>a2</p><h1>B</h1><p>b</p>"
    got = [(s["heading_path"], s["markdown"]) for s in parse_storage(html, "T")]
    assert got == [
        (["T"], "intro"),
        (["T", "A"], "a"),
        (["T", "A", "A1"], "a1"),
        (["T", "A", "A2"], "a2"),
        (["T", "B"], "b"),
    ]


def test_empty_heading_scopes_are_dropped():
    assert parse_storage("<h1>A</h1><h1>B</h1><p>x</p>", "T") == [
        {"heading_path": ["T", "B"], "markdown": "x"}
    ]


def test_code_macro_becomes_fenced_block_with_language():
    html = (
        '<ac:structured-macro ac:name="code"><ac:parameter ac:name="language">python</ac:parameter>'
        "<ac:plain-text-body><![CDATA[print(1 < 2)]]></ac:plain-text-body></ac:structured-macro>"
    )
    assert parse_storage(html, "T")[0]["markdown"] == "```python\nprint(1 < 2)\n```"


def test_toc_macro_dropped_but_info_panel_body_kept():
    html = (
        '<ac:structured-macro ac:name="toc"/>'
        '<ac:structured-macro ac:name="info"><ac:rich-text-body><p>Read <strong>this</strong></p>'
        "</ac:rich-text-body></ac:structured-macro>"
    )
    assert [s["markdown"] for s in parse_storage(html, "T")] == ["Read **this**"]


def test_table_to_markdown_and_pipe_escaped():
    html = "<table><tr><th>k</th><th>v</th></tr><tr><td>a|b</td><td>1</td></tr></table>"
    assert parse_storage(html, "T")[0]["markdown"] == "| k | v |\n| --- | --- |\n| a\\|b | 1 |"


def test_nested_lists_and_links():
    html = '<ul><li>one<ul><li>sub</li></ul></li><li><a href="http://x">two</a></li></ul>'
    assert parse_storage(html, "T")[0]["markdown"] == "- one\n  - sub\n- [two](http://x)"


def test_ac_link_uses_page_title():
    html = '<p>see <ac:link><ri:page ri:content-title="Runbook"/></ac:link></p>'
    assert parse_storage(html, "T")[0]["markdown"] == "see Runbook"


def test_run_writes_contract_valid_output_and_prunes_deleted(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rec = {"schema_version": 1, "id": "1", "title": "T", "space_id": "9", "version": 1,
           "url": "u", "body_storage": "<h1>A</h1><p>x</p>"}
    (raw / "1.json").write_text(json.dumps(rec))
    assert run(tmp_path) == (1, 0)
    out = json.loads((tmp_path / "parsed" / "1.json").read_text())
    assert out["sections"] == [{"heading_path": ["T", "A"], "markdown": "x"}]
    (raw / "1.json").unlink()
    assert run(tmp_path) == (0, 1)
    assert not (tmp_path / "parsed" / "1.json").exists()


def test_transformer_emits_section_documents_with_inherited_metadata():
    from langchain_core.documents import Document

    from parse.storage import StorageToSections

    doc = Document(page_content="<h1>A</h1><p>a</p><h1>B</h1><p>b</p>", metadata={"id": "7", "title": "T"})
    out = StorageToSections().transform_documents([doc])
    assert [(d.page_content, d.metadata["heading_path"], d.metadata["id"]) for d in out] == [
        ("a", ["T", "A"], "7"),
        ("b", ["T", "B"], "7"),
    ]


def test_noformat_macro_body_is_kept_as_a_fenced_block():
    html = (
        '<ac:structured-macro ac:name="noformat"><ac:plain-text-body><![CDATA[secret config]]>'
        "</ac:plain-text-body></ac:structured-macro>"
    )
    assert parse_storage(html, "T")[0]["markdown"] == "```\nsecret config\n```"


def test_parameter_only_macro_adds_no_content():
    html = '<p>a</p><ac:structured-macro ac:name="status"><ac:parameter ac:name="title">DONE</ac:parameter></ac:structured-macro>'
    assert [s["markdown"] for s in parse_storage(html, "T")] == ["a"]


def test_run_leaves_no_temp_files(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rec = {"schema_version": 1, "id": "1", "title": "T", "space_id": "9", "version": 1,
           "url": "u", "body_storage": "<p>x</p>"}
    (raw / "1.json").write_text(json.dumps(rec))
    run(tmp_path)
    assert [p.name for p in (tmp_path / "parsed").iterdir()] == ["1.json"]


def test_run_redacts_secrets_from_sections_and_logs_no_values(tmp_path, caplog):
    raw = tmp_path / "raw"
    raw.mkdir()
    html = "<h1>Setup</h1><p>run: git remote add x https://user:oxfgu4ask7ahyzlbxfaketoken@git.example.com/r</p>"
    rec = {"schema_version": 1, "id": "1", "title": "T", "space_id": "9", "version": 1, "url": "u", "body_storage": html}
    (raw / "1.json").write_text(json.dumps(rec))
    import logging
    caplog.set_level(logging.INFO)
    run(tmp_path)
    out = json.loads((tmp_path / "parsed" / "1.json").read_text())
    text = json.dumps(out)
    assert "oxfgu4ask7ahyzlbxfaketoken" not in text
    assert "[REDACTED:url-credentials]" in text
    assert "oxfgu4ask7ahyzlbxfaketoken" not in caplog.text  # the value itself is never logged
    assert "redacted=1" in caplog.text


def test_run_redacts_a_secret_in_the_page_title_itself(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rec = {"schema_version": 1, "id": "1", "title": "password=realsecret123 setup notes",
           "space_id": "9", "version": 1, "url": "u", "body_storage": "<p>x</p>"}
    (raw / "1.json").write_text(json.dumps(rec))
    run(tmp_path)
    out = json.loads((tmp_path / "parsed" / "1.json").read_text())
    assert "realsecret123" not in out["title"]
    assert "[REDACTED:labelled-secret]" in out["title"]
    assert out["sections"][0]["heading_path"][0] == out["title"]  # both copies stay consistent


def test_run_does_not_log_redacted_when_nothing_found(tmp_path, caplog):
    raw = tmp_path / "raw"
    raw.mkdir()
    rec = {"schema_version": 1, "id": "1", "title": "T", "space_id": "9", "version": 1,
           "url": "u", "body_storage": "<p>nothing secret here</p>"}
    (raw / "1.json").write_text(json.dumps(rec))
    import logging
    caplog.set_level(logging.INFO)
    run(tmp_path)
    assert "redacted=" not in caplog.text
