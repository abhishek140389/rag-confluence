import json
import logging
import re
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import httpx
import pytest
from rag_common import check, http as h

import fake_answer
from chat import web

SECRET_Q = "zebra-marmalade-question"
HDRS = {"content-security-policy", "x-content-type-options", "referrer-policy", "cache-control"}
JSON_H = {"Content-Type": "application/json"}


def ask_body(q="hello", **kw):
    return {"schema_version": 1, "user_ref": "web", "question": q, **kw}


def serve(srv):
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    return srv


@pytest.fixture
def ui(monkeypatch):
    """(client bound to the UI, what the fake answer received, ui port). Fake answer and UI both on port 0."""
    seen = []
    fa = serve(fake_answer.make(0, seen))
    srv = serve(web.make_server(0, f"http://127.0.0.1:{fa.server_address[1]}", "local-test", "https://wiki.example.test"))
    port = srv.server_port
    with httpx.Client(base_url=f"http://127.0.0.1:{port}") as c:
        c.port, c.seen = port, seen
        yield c
    for s in (srv, fa):
        s.shutdown(); s.server_close()


def test_index_has_csp_and_confluence_meta(ui):
    r = ui.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "default-src 'none'" in r.headers["content-security-policy"] and "frame-ancestors 'none'" in r.headers["content-security-policy"]
    assert '<meta name="confluence-host" content="wiki.example.test">' in r.text
    assert "{{" not in r.text
    assert ui.get("/app.js").status_code == 200 and ui.get("/app.css").status_code == 200
    assert ui.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("path", ["/../x", "/%2e%2e/x", "/app.js.map", "/static/app.js", "/..%2fapp.js", "/app.js/../../etc/passwd",
                                  "/index.html", "/../__init__.py", "/%2e%2e/__init__.py"])
def test_path_traversal_and_unlisted_paths_404(ui, path):
    r = ui.get(path)
    assert r.status_code == 404
    check(r.json(), "error.v1")


def test_answered_passes_through_unchanged(ui):
    r = ui.post("/api/ask", json=ask_body("hello", request_id="rid-1"), headers=JSON_H)
    assert r.status_code == 200
    out = r.json()
    check(out, "answer_response.v1")
    assert out["request_id"] == "rid-1" and len(out["citations"]) == 2 and out["model_id"] == "fake-model"
    assert out == fake_answer.answer_for({"question": "hello", "request_id": "rid-1"})


def test_refused_passes_through(ui):
    out = ui.post("/api/ask", json=ask_body("refuse"), headers=JSON_H).json()
    assert out["refused"] and out["refusal_reason"] == "weak_retrieval" and out["citations"] == []


def test_client_user_ref_replaced_and_question_stripped(ui):
    ui.post("/api/ask", json=ask_body("  hello  ", user_ref="attacker"), headers=JSON_H)
    assert ui.seen[-1]["user_ref"] == "local-test" and ui.seen[-1]["question"] == "hello"


def test_empty_question_400(ui):
    r = ui.post("/api/ask", json=ask_body("   "), headers=JSON_H)
    assert r.status_code == 400 and r.json()["code"] == "invalid_request" and not ui.seen


def test_wrong_host_403(ui):
    for host in ("evil.example.test", f"evil.example.test:{ui.port}", "127.0.0.1", f"127.0.0.1:{ui.port + 1}"):
        assert ui.get("/", headers={"Host": host}).status_code == 403
        assert ui.post("/api/ask", json=ask_body(), headers={**JSON_H, "Host": host}).status_code == 403
    assert ui.get("/", headers={"Host": f"localhost:{ui.port}"}).status_code == 200


def test_wrong_origin_403_and_own_origin_ok(ui):
    r = ui.post("/api/ask", json=ask_body(), headers={**JSON_H, "Origin": "http://evil.example.test"})
    assert r.status_code == 403
    r = ui.post("/api/ask", json=ask_body(), headers={**JSON_H, "Origin": "null"})
    assert r.status_code == 403
    r = ui.post("/api/ask", json=ask_body(), headers={**JSON_H, "Origin": f"http://127.0.0.1:{ui.port}"})
    assert r.status_code == 200


def test_content_type_415(ui):
    body = json.dumps(ask_body())
    assert ui.post("/api/ask", content=body).status_code == 415
    assert ui.post("/api/ask", content=body, headers={"Content-Type": "text/plain"}).status_code == 415
    assert ui.post("/api/ask", content=body, headers={"Content-Type": "application/json; charset=utf-8"}).status_code == 200


def test_body_over_64kb_413(ui):
    r = ui.post("/api/ask", content=b"x" * (h.MAX_BODY + 10), headers=JSON_H)
    assert r.status_code == 413 and r.json()["code"] == "invalid_request"


def test_answer_down_503_error_v1():
    srv = serve(web.make_server(0, "http://127.0.0.1:1", "local"))  # nothing listens on port 1
    try:
        r = httpx.post(f"http://127.0.0.1:{srv.server_port}/api/ask", json=ask_body(), headers=JSON_H)
        assert r.status_code == 503
        check(r.json(), "error.v1")
        assert "Traceback" not in r.text and "127.0.0.1" not in r.text
    finally:
        srv.shutdown(); srv.server_close()


def test_options_404_and_no_cors_or_cookies(ui):
    r = ui.options("/api/ask", headers={"Origin": "http://evil.example.test", "Access-Control-Request-Method": "POST"})
    assert r.status_code == 404
    for resp in (r, ui.get("/"), ui.post("/api/ask", json=ask_body(), headers=JSON_H)):
        assert not [k for k in resp.headers if k.lower().startswith("access-control")]
        assert "set-cookie" not in resp.headers


def test_every_response_has_security_headers(ui):
    rs = [ui.get("/"), ui.get("/app.js"), ui.get("/app.css"), ui.get("/health"), ui.get("/nope"),
          ui.get("/", headers={"Host": "evil.example.test"}), ui.options("/"),
          ui.post("/api/ask", json=ask_body(), headers=JSON_H), ui.post("/api/ask", content="{}"),
          ui.post("/api/ask", json=ask_body(), headers={**JSON_H, "Origin": "http://evil.example.test"}),
          ui.post("/api/ask", content=b"x" * (h.MAX_BODY + 1), headers=JSON_H), ui.post("/other", json={}, headers=JSON_H)]
    for r in rs:
        assert HDRS <= set(r.headers), r.status_code
        assert r.headers["cache-control"] == "no-store" and r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["referrer-policy"] == "no-referrer"
        assert "script-src 'self'" in r.headers["content-security-policy"]


def test_no_question_or_answer_text_logged(ui, caplog):
    caplog.set_level(logging.DEBUG)  # httpx logs its own client-side URLs in this process: check server loggers only
    ui.post("/api/ask", json=ask_body(SECRET_Q), headers=JSON_H)
    ui.post("/api/ask", json=ask_body("xss"), headers=JSON_H)
    ui.get(f"/{SECRET_Q}")
    ui.get(f"/?q={SECRET_Q}")
    logged = "\n".join(r.getMessage() for r in caplog.records if r.name.startswith(("rag", "chat")))
    assert "http service=chat" in logged  # something was logged, so the check is not vacuous
    for banned in (SECRET_Q, "onerror", "Deploy runbook", "javascript:", "wiki.example.test"):
        assert banned not in logged


def test_static_files_use_no_dangerous_dom_apis():
    js = (Path(web.__file__).parent / "static" / "app.js").read_text()
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\b|Function\(", js)
    page = (Path(web.__file__).parent / "static" / "index.html").read_text()
    assert not re.search(r"<script(?![^>]*\bsrc=)", page) and " style=" not in page and "<style" not in page
    assert not re.search(r"(?:src|href)=\"https?://", page)
    css = (Path(web.__file__).parent / "static" / "app.css").read_text()
    assert "@import" not in css and "url(" not in css


def test_confluence_host_parsing():
    assert web.confluence_host("https://Wiki.Example.test/wiki") == "wiki.example.test"
    assert web.confluence_host("") == "" and web.confluence_host("javascript:alert(1)") == ""
    assert web.confluence_host("not a url") == ""
    assert web.confluence_host("https://u:p@Wiki.example.test:443/x") == "wiki.example.test"
    assert web.confluence_host("http://wiki.example.test:80/") == "wiki.example.test"
    assert web.confluence_host("https://wiki.example.test:8443/") == "wiki.example.test:8443"
    assert web.confluence_host("https://wiki.example.test:443extra/") == ""
    assert web.confluence_host("https://[::1]:8443/") == "[::1]:8443"
    assert web.confluence_host("https://[::1]/") == "[::1]"


def raw(port, data: bytes) -> str:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(data)
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = s.recv(4096)
            if not chunk:
                break
            buf += chunk
    return buf.split(b"\r\n\r\n")[0].decode("latin-1")


def test_error_responses_from_http_server_have_security_headers_once(ui):
    host = f"Host: 127.0.0.1:{ui.port}\r\n"
    cases = {
        "unknown method": f"FOO / HTTP/1.1\r\n{host}\r\n",
        "many headers": f"GET / HTTP/1.1\r\n{host}" + "X: y\r\n" * 150 + "\r\n",
        "long line": f"GET /{'a' * 70000} HTTP/1.1\r\n{host}\r\n",
        "big header": f"GET / HTTP/1.1\r\n{host}X: {'a' * 70000}\r\n\r\n",
    }
    for name, req in cases.items():
        head = raw(ui.port, req.encode())
        names = [ln.split(":", 1)[0].lower() for ln in head.split("\r\n")[1:]]
        assert head.split(" ")[1] in ("400", "414", "431", "501"), (name, head[:40])
        for want in HDRS:
            assert names.count(want) == 1, (name, want, names)


def test_port_out_of_range_is_friendly(capsys):
    from chat.__main__ import main
    assert web.run(70000, "http://127.0.0.1:1", "local", "") == 2
    assert "Traceback" not in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        main(["serve", "--port", "70000"])
    assert e.value.code == 2


NODE_SCRIPT = """
globalThis.document = {
  querySelector: (sel) => ({ content: sel.includes("confluence-host") ? "wiki.example.test" : '{"refusal":"","reasons":{}}' }),
  getElementById: () => ({ addEventListener() {} }),
};
const { safeHref } = require(process.argv[2]);
console.log(JSON.stringify(process.argv.slice(3).map((u) => safeHref(u))));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_safe_href_behaviour_in_node(tmp_path):
    js = Path(web.__file__).parent / "static" / "app.js"
    bad = ["javascript:alert(1)", "JAVASCRIPT:alert(1)", "data:text/html,x", "//evil.test/x",
           "https://wiki.example.test@evil.test/", "https://evil.test/", "https://wiki.example.test.evil.test/x", "not a url"]
    good = "https://wiki.example.test/wiki/spaces/X/pages/1"
    script = tmp_path / "t.cjs"
    script.write_text(NODE_SCRIPT)
    out = subprocess.run(["node", str(script), str(js), good, *bad], capture_output=True, text=True, timeout=20)
    assert out.returncode == 0, out.stderr
    res = json.loads(out.stdout)
    assert res[0] == good and res[1:] == [None] * len(bad)


def test_meta_is_escaped():
    page = web.build_assets('x"><script>')["/"][0].decode()
    assert '"><script>' not in page and "&quot;&gt;&lt;script&gt;" in page


def test_two_concurrent_requests_finish_together(ui, monkeypatch):
    """A slow answer must not block a second request (ThreadingHTTPServer)."""
    slow = serve(h.make_server({"POST /answer": h.Route("answer_request.v1", "answer_response.v1",
                 lambda req: (time.sleep(0.6), fake_answer.answer_for(req))[1])}, port=0, threaded=True))
    srv = serve(web.make_server(0, f"http://127.0.0.1:{slow.server_address[1]}", "local"))
    try:
        url = f"http://127.0.0.1:{srv.server_port}/api/ask"
        codes = []
        ts = [threading.Thread(target=lambda: codes.append(httpx.post(url, json=ask_body(), headers=JSON_H).status_code)) for _ in range(2)]
        t0 = time.monotonic()
        [t.start() for t in ts]; [t.join() for t in ts]
        assert codes == [200, 200] and time.monotonic() - t0 < 1.1  # serial would be >= 1.2
    finally:
        for s in (srv, slow):
            s.shutdown(); s.server_close()


def test_binds_loopback_only():
    srv = web.make_server(0, "http://127.0.0.1:1", "local")
    try:
        assert srv.server_address[0] == "127.0.0.1"
    finally:
        srv.server_close()


def test_serve_rejects_email_user_ref(monkeypatch, capsys):
    from chat.__main__ import main
    monkeypatch.setenv("CHAT_USER_REF", "a@b.test")
    assert main(["serve", "--port", "0"]) == 2


def test_static_a11y_and_ime_rules():
    d = Path(web.__file__).parent / "static"
    js, page, css = (d / "app.js").read_text(), (d / "index.html").read_text(), (d / "app.css").read_text()
    assert "keyCode !== 229" in js and "Answer ready." in js and '$("result").focus()' in js
    assert 'id="result"' in page and 'tabindex="-1"' in page.split('id="result"')[1].split(">")[0]
    assert ".path" not in css


def test_source_list_has_no_double_numbering():
    css = (Path(web.__file__).parent / "static" / "app.css").read_text()
    assert re.search(r"#source-list\s*\{[^}]*list-style:\s*none", css)


def test_textarea_fills_column_without_overflow():
    css = (Path(web.__file__).parent / "static" / "app.css").read_text()
    rule = re.search(r"\ntextarea\s*\{([^}]*)\}", css).group(1)
    assert "width: 100%" in rule and "margin: 0" in rule and "box-sizing: border-box" in css


NODE_LIB = """
globalThis.document = {
  querySelector: (sel) => ({ content: sel.includes("confluence-host") ? "wiki.example.test" : '{"refusal":"","reasons":{}}' }),
  getElementById: () => ({ addEventListener() {} }),
};
const lib = require(process.argv[2]);
const input = JSON.parse(process.argv[3]);
"""
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def node_run(tmp_path, body: str, arg):
    """Runs `body` (JS using `lib` and `input`) against static/app.js; returns its JSON stdout."""
    js = Path(web.__file__).parent / "static" / "app.js"
    script = tmp_path / "n.cjs"
    script.write_text(NODE_LIB + body)
    out = subprocess.run(["node", str(script), str(js), json.dumps(arg)], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def cite(n, page_id, title="T", url=None):
    c = {"n": n, "chunk_id": f"c{n}", "title": title, "url": url or f"https://wiki.example.test/p/{page_id}"}
    if page_id is not None:
        c["page_id"] = page_id
    return c


GROUP = "console.log(JSON.stringify(lib.groupSources(input)));"
PARSE = "console.log(JSON.stringify(lib.parseAnswer(input)));"


@needs_node
def test_group_sources_by_page_in_first_appearance_order(tmp_path):
    cs = [cite(2, "22", "B"), cite(3, "11", "A"), cite(4, "22", "B"), cite(5, "11", "A"), cite(6, "33", "C")]
    got = node_run(tmp_path, GROUP, cs)
    assert [g["markers"] for g in got] == [[2, 4], [3, 5], [6]]
    assert [g["title"] for g in got] == ["B", "A", "C"]


@needs_node
def test_group_sources_edge_cases(tmp_path):
    assert node_run(tmp_path, GROUP, []) == []
    one = node_run(tmp_path, GROUP, [cite(1, "11")])
    assert len(one) == 1 and one[0]["markers"] == [1]
    # page_id missing: fall back to url, so same url groups and different urls do not
    got = node_run(tmp_path, GROUP, [cite(1, None, url="https://x/a"), cite(2, None, url="https://x/b"), cite(3, None, url="https://x/a")])
    assert [g["markers"] for g in got] == [[1, 3], [2]]


@needs_node
def test_web_and_cli_group_sources_identically(tmp_path):
    from chat.__main__ import render
    cs = [cite(2, "22", "B", url="https://wiki.example.test/p/22#B-One"), cite(3, "11", "A"),
          cite(4, "22", "B", url="https://wiki.example.test/p/22#B-Two"), cite(5, "33", "C"), cite(6, "11", "A")]
    web_lines = [f"{''.join(f'[{n}]' for n in g['markers'])} {g['title']} - {g['url']}"
                 for g in node_run(tmp_path, GROUP, cs)]
    resp = {"answer": "a", "refused": False, "citations": cs}
    assert render(resp).split("Sources:\n")[1].splitlines() == web_lines


def blocks(tmp_path, text):
    return node_run(tmp_path, PARSE, text)


def flat(parts):
    return "".join(f"[{p['n']}]" if p.get("t") == "cite" else p["text"] for p in parts)


@needs_node
def test_parse_paragraphs_and_line_breaks(tmp_path):
    b = blocks(tmp_path, "one\ntwo\n\nthree [1]")
    assert [x["type"] for x in b] == ["p", "p"]
    assert [flat(ln) for ln in b[0]["lines"]] == ["one", "two"]
    assert flat(b[1]["lines"][0]) == "three [1]"


@needs_node
def test_parse_bold_and_unmatched(tmp_path):
    parts = blocks(tmp_path, "a **b** c **d**")[0]["lines"][0]
    assert [(p["text"], p["bold"]) for p in parts] == [("a ", False), ("b", True), (" c ", False), ("d", True)]
    parts = blocks(tmp_path, "a **b and no close")[0]["lines"][0]
    assert parts == [{"text": "a **b and no close", "bold": False}]
    parts = blocks(tmp_path, "x **** y")[0]["lines"][0]
    assert all(not p["bold"] for p in parts) and flat(parts) == "x **** y"


@needs_node
def test_parse_bold_does_not_cross_paragraphs_or_lines(tmp_path):
    b = blocks(tmp_path, "start **open\n\nclose** end")
    assert all(not p["bold"] for blk in b for ln in blk["lines"] for p in ln)
    assert flat(b[0]["lines"][0]) == "start **open" and flat(b[1]["lines"][0]) == "close** end"


@needs_node
def test_parse_lists(tmp_path):
    b = blocks(tmp_path, "intro:\n1. one **x**\n2. two\n\n- a\n* b")
    assert [x["type"] for x in b] == ["p", "ol", "ul"]
    assert b[1]["start"] == 1 and [flat(i) for i in b[1]["items"]] == ["one x", "two"]
    assert any(p["bold"] for p in b[1]["items"][0])
    assert [flat(i) for i in b[2]["items"]] == ["a", "b"]


@needs_node
def test_parse_list_continues_across_blank_lines_and_keeps_start(tmp_path):
    b = blocks(tmp_path, "3. c\n\n4. d\n\n5. e")
    assert len(b) == 1 and b[0]["type"] == "ol" and b[0]["start"] == 3 and len(b[0]["items"]) == 3
    b = blocks(tmp_path, "1. a\n\nsome text\n\n2. b")
    assert [x["type"] for x in b] == ["ol", "p", "ol"] and b[2]["start"] == 2


@needs_node
def test_parse_html_and_unsupported_syntax_stay_literal(tmp_path):
    for text in ("<img src=x onerror=alert(1)> and <script>alert(1)</script>", "*italic*",
                 "[link](http://evil.test)", "![i](http://evil.test/x.png)", "-no space", "1.no space"):
        b = blocks(tmp_path, text)
        assert len(b) == 1 and b[0]["type"] == "p" and flat(b[0]["lines"][0]) == text and not b[0]["lines"][0][0]["bold"]


@needs_node
@pytest.mark.parametrize("unit", ["*", "**a", "** ", "- **x\n", "1. ", "**a\n\n", "[1]", "[", "**[1]"])
def test_parse_adversarial_input_is_linear(tmp_path, unit):
    # Input is built inside node so it can be large; a quadratic parser takes seconds at 800k characters.
    body = """
    const time = (n) => { const t = process.hrtime.bigint(); lib.parseAnswer(input.repeat(n)); return Number(process.hrtime.bigint() - t) / 1e6; };
    time(1000);
    const small = Math.max(time(200000 / input.length), 1), big = time(800000 / input.length);
    console.log(JSON.stringify({ small, big }));
    """
    t = node_run(tmp_path, body, unit)
    assert t["big"] < 1500 and t["big"] / t["small"] < 8, t


FAKE_DOM = """
const mk = (tagName) => ({ tagName, children: [], textContent: "", attrs: {},
  appendChild(c) { this.children.push(c); return c; },
  replaceChildren(...c) { this.children = c; },
  setAttribute(k, v) { this.attrs[k] = v; } });
document.createElement = mk;
document.createTextNode = (t) => ({ tagName: "#text", textContent: t, children: [] });
const dump = (n) => ({ tag: n.tagName, text: n.textContent, start: n.start, href: n.href, tabIndex: n.tabIndex, attrs: n.attrs, cls: n.className, kids: n.children.map(dump) });
"""


@needs_node
def test_render_answer_builds_expected_elements(tmp_path):
    body = FAKE_DOM + "const root = mk('div'); lib.renderAnswer(root, input); console.log(JSON.stringify(dump(root)));"
    root = node_run(tmp_path, body, "3. a\n**b**")
    ol, p = root["kids"]
    assert ol["tag"] == "ol" and ol["start"] == 3 and [k["tag"] for k in ol["kids"]] == ["li"]
    assert ol["kids"][0]["kids"][0]["text"] == "a"
    assert p["tag"] == "p" and [k["tag"] for k in p["kids"]] == ["strong"] and p["kids"][0]["text"] == "b"


@needs_node
def test_grouped_sources_render_one_entry_per_page(tmp_path):
    body = FAKE_DOM + """
    const ul = mk('ol');
    lib.groupSources(input).forEach((g) => ul.appendChild(lib.sourceItem(g)));
    console.log(JSON.stringify(dump(ul)));"""
    out = node_run(tmp_path, body, [cite(3, "33", "Author"), cite(4, "33", "Author"), cite(5, "55", "Other")])
    assert len(out["kids"]) == 2
    first = out["kids"][0]["kids"]
    assert [k["text"] for k in first if k["tag"] == "a"] == ["[3][4]", "Author"]  # same url: one link, one tab stop
    assert all(k["href"].endswith("/p/33") for k in first if k["tag"] == "a")


def test_status_line_does_not_repeat_the_refusal_reason():
    js = (Path(web.__file__).parent / "static" / "app.js").read_text()
    assert '? "No answer." : "Answer ready."' in js
    assert '"No answer. "' not in js


DEEP = "https://wiki.example.test/p/33"
UNSAFE = ["javascript:alert(1)", "https://evil.example.test/x", "not a url"]


@needs_node
def test_grouped_entry_with_different_urls_renders_one_link_per_marker(tmp_path):
    body = FAKE_DOM + """
    const li = lib.sourceItem(lib.groupSources(input)[0]);
    console.log(JSON.stringify(dump(li)));"""
    cs = [cite(3, "33", "Author", url=DEEP + "#Rollback"), cite(4, "33", "Author", url=DEEP + "#Preflight")]
    kids = node_run(tmp_path, body, cs)["kids"]
    links = [k for k in kids if k["tag"] == "a"]
    assert [(k["text"], k["href"]) for k in links] == [
        ("[3]", DEEP + "#Rollback"), ("[4]", DEEP + "#Preflight"), ("Author", DEEP + "#Rollback")]
    assert [k["attrs"]["aria-label"] for k in links[:2]] == ["Source 3: Author", "Source 4: Author"]
    assert "aria-label" not in links[2]["attrs"]
    assert [k["text"] for k in kids if k["tag"] == "#text"] == [" ", " "]  # separator between markers, then before the title


@needs_node
@pytest.mark.parametrize("bad", UNSAFE)
def test_marker_with_unsafe_url_is_plain_text(tmp_path, bad):
    body = FAKE_DOM + """
    const li = lib.sourceItem(lib.groupSources(input)[0]);
    console.log(JSON.stringify(dump(li)));"""
    kids = node_run(tmp_path, body, [cite(3, "33", "T", url=DEEP), cite(4, "33", "T", url=bad)])["kids"]
    assert [(k["tag"], k["text"]) for k in kids[:3]] == [("a", "[3]"), ("#text", " "), ("#text", "[4]")]
    assert bad not in json.dumps(kids)


@needs_node
def test_title_links_to_first_safe_url_and_prints_no_unsafe_url(tmp_path):
    body = FAKE_DOM + "console.log(JSON.stringify(dump(lib.sourceItem(lib.groupSources(input)[0]))));"
    kids = node_run(tmp_path, body, [cite(3, "33", "T", url="javascript:x"), cite(4, "33", "T", url=DEEP + "#Deep")])["kids"]
    assert [(k["tag"], k["text"]) for k in kids if k["tag"] != "#text"] == [("a", "[4]"), ("a", "T")]
    assert kids[-1]["href"] == DEEP + "#Deep" and "javascript" not in json.dumps(kids)
    all_bad = node_run(tmp_path, body, [cite(3, "33", "T", url="javascript:x")])["kids"]
    assert [k["tag"] for k in all_bad] == ["#text"] * 3 and "javascript" not in json.dumps(all_bad)


@needs_node
def test_inline_marker_keeps_model_text_and_has_aria_label(tmp_path):
    body = INLINE
    p = node_run(tmp_path, body, {"text": "see [01] now", "cites": [cite(1, "33", "Runbook", url=DEEP + "#H")]})
    a = [k for k in p["kids"] if k["tag"] == "a"][0]
    assert a["text"] == "[01]" and a["href"] == DEEP + "#H" and a["attrs"]["aria-label"] == "Source 1: Runbook"


@needs_node
def test_parse_cite_nodes_only_for_one_to_three_digits(tmp_path):
    def nodes(t):
        return blocks(tmp_path, t)[0]["lines"][0]
    assert nodes("a [1] b [23]") == [{"text": "a ", "bold": False}, {"t": "cite", "n": 1, "raw": "[1]"},
                                     {"text": " b ", "bold": False}, {"t": "cite", "n": 23, "raw": "[23]"}]
    for lit in ("[1000]", "[1,2]", "[a]", "[ 1 ]", "[]", "[1", "1]"):
        assert nodes("x " + lit) == [{"text": "x " + lit, "bold": False}], lit
    b = nodes("**bold [1]** [2]")
    assert b[0] == {"text": "bold [1]", "bold": True} and b[1]["text"] == " " and b[2] == {"t": "cite", "n": 2, "raw": "[2]"}


INLINE = FAKE_DOM + """
const root = mk('div'); lib.renderAnswer(root, input.text, lib.citeMap(input.cites));
console.log(JSON.stringify(dump(root.children[0])));"""


@needs_node
def test_inline_marker_links_to_its_own_citation(tmp_path):
    cites = [cite(1, "33", url=DEEP + "#A"), cite(2, "33", url=DEEP + "#B"), cite(3, "44", url=UNSAFE[0])]
    p = node_run(tmp_path, INLINE, {"text": "x [2] y [1] z [3] w [9] v [1000] u [1,2]", "cites": cites})
    links = [(k["text"], k["href"]) for k in p["kids"] if k["tag"] == "a"]
    assert links == [("[2]", DEEP + "#B"), ("[1]", DEEP + "#A")]
    assert "".join(k["text"] for k in p["kids"] if k["tag"] == "#text") == "x  y  z  w [9] v [1000] u [1,2]"
    assert [k["text"] for k in p["kids"] if k["tag"] == "span"] == ["[3]"]  # unsafe url: plain muted marker


@needs_node
def test_hostile_ns_and_page_ids_are_safe(tmp_path):
    cites = [cite("__proto__", "__proto__", url=DEEP + "#a"), cite("constructor", "constructor", url=DEEP + "#b"), cite(1, "__proto__", url=DEEP + "#c")]
    p = node_run(tmp_path, INLINE, {"text": "[1] [999] __proto__ [constructor]", "cites": cites})
    assert [k["text"] for k in p["kids"] if k["tag"] == "a"] == ["[1]"]
    g = node_run(tmp_path, GROUP, cites)
    assert [x["markers"] for x in g] == [["__proto__", 1], ["constructor"]]


@needs_node
def test_cite_parsing_is_linear(tmp_path):
    body = """
    const time = (n) => { const t = process.hrtime.bigint(); lib.parseAnswer("[1]".repeat(n) + "[".repeat(n) + "[1".repeat(n)); return Number(process.hrtime.bigint() - t) / 1e6; };
    time(1000);
    const small = Math.max(time(50000), 1), big = time(200000);
    console.log(JSON.stringify({ small, big }));"""
    t = node_run(tmp_path, body, None)
    assert t["big"] < 1500 and t["big"] / t["small"] < 8, t


@needs_node
@pytest.mark.parametrize("text", ["- ", "* ", "1. ", "*   ", "** **"])
def test_parse_empty_items_and_blank_bold_stay_literal(tmp_path, text):
    b = blocks(tmp_path, text)
    assert len(b) == 1 and b[0]["type"] == "p"
    assert flat(b[0]["lines"][0]) == text and not any(p["bold"] for p in b[0]["lines"][0])


@needs_node
def test_parse_list_number_limited_to_three_digits(tmp_path):
    assert blocks(tmp_path, "1000. x")[0]["type"] == "p"
    b = blocks(tmp_path, "999. x")
    assert b[0]["type"] == "ol" and b[0]["start"] == 999


def test_refusal_wording_is_friendly_and_served_to_the_page():
    from chat.__main__ import REASONS, REFUSAL
    assert REFUSAL == "I can't answer that from the indexed pages."
    assert REASONS == {
        "weak_retrieval": "I could not find a page that matches your question well.",
        "model_declined": "The pages I found do not contain the answer.",
        "no_citation": ("I could not base an answer on your pages. I only answer questions about your Confluence content, "
                        "so try asking about a specific page or topic."),
    }
    import html as _h
    page = web.build_assets("")["/"][0].decode()
    meta = _h.unescape(re.search(r'<meta name="texts" content="([^"]*)"', page).group(1))
    assert json.loads(meta) == {"refusal": REFUSAL, "reasons": REASONS}


def only_text(parts):
    return [p["text"] for p in parts]


@needs_node
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_parse_heading_levels(tmp_path, n):
    b = blocks(tmp_path, "#" * n + " Title **b** [2]")
    assert len(b) == 1 and b[0]["type"] == "h" and b[0]["level"] == n
    assert [p.get("t") or p["bold"] for p in b[0]["parts"]] == [False, True, False, "cite"] and b[0]["parts"][1]["text"] == "b"


@needs_node
@pytest.mark.parametrize("text", ["####### seven", "#nospace", "#", "# ", "#   ", " # indented", "#\ttab"])
def test_parse_heading_lookalikes_stay_literal(tmp_path, text):
    b = blocks(tmp_path, text)
    assert len(b) == 1 and b[0]["type"] == "p" and flat(b[0]["lines"][0]) == text


@needs_node
def test_heading_ends_paragraph_and_list(tmp_path):
    b = blocks(tmp_path, "para\n# H\nnext\n1. a\n## H2\n2. b")
    assert [x["type"] for x in b] == ["p", "h", "p", "ol", "h", "ol"]


@needs_node
def test_parse_fenced_code(tmp_path):
    b = blocks(tmp_path, "before\n```bash\nls <a> & [1]\n\n  **x** # not heading\n```\nafter")
    assert [x["type"] for x in b] == ["p", "code", "p"]
    assert b[1] == {"type": "code", "text": "ls <a> & [1]\n\n  **x** # not heading"}
    assert blocks(tmp_path, "```\n```") == [{"type": "code", "text": ""}]
    assert blocks(tmp_path, "```c++\na\n```")[0]["text"] == "a"
    assert blocks(tmp_path, "```\r\na\r\n```")[0]["text"] == "a"


@needs_node
def test_unclosed_fence_makes_the_rest_code(tmp_path):
    b = blocks(tmp_path, "intro\n```sh\nrm x\n# not a heading\n- not a list")
    assert [x["type"] for x in b] == ["p", "code"] and b[1]["text"] == "rm x\n# not a heading\n- not a list"


@needs_node
@pytest.mark.parametrize("text", ["```` x", "``` js", "```waytoolonglanguagename1", "```a b", " ```", "``", "`"])
def test_fence_lookalikes_stay_literal(tmp_path, text):
    b = blocks(tmp_path, text)
    assert len(b) == 1 and b[0]["type"] == "p" and flat(b[0]["lines"][0]) == text


@needs_node
def test_parse_inline_code(tmp_path):
    def parts(t):
        return blocks(tmp_path, t)[0]["lines"][0]
    p = parts("run `a **b** [1] <i>` then **bold** [2]")
    assert p[1] == {"text": "a **b** [1] <i>", "code": True}
    assert any(x.get("bold") and x["text"] == "bold" for x in p) and any(x.get("t") == "cite" and x["n"] == 2 for x in p)
    assert not any(x.get("t") == "cite" and x["n"] == 1 for x in p)
    for lit in ("`", "``", "a ` b", "`unmatched", "x `` y", "`a``b`", "``code``", "``z"):
        assert not any(x.get("code") for x in parts(lit)), lit
        assert flat(parts(lit)) == lit
    assert [x for x in parts("`a` `b`") if x.get("code")] == [{"text": "a", "code": True}, {"text": "b", "code": True}]


@needs_node
def test_render_heading_code_block_and_inline_code(tmp_path):
    body = FAKE_DOM + """
    const root = mk('div'); lib.renderAnswer(root, input.text, lib.citeMap(input.cites)); console.log(JSON.stringify(dump(root)));"""
    text = "## Head [1]\n\nuse `f()` now\n\n```sh\necho '<img src=x onerror=1>' & <b>\n```"
    root = node_run(tmp_path, body, {"text": text, "cites": [cite(1, "33", "Runbook", url=DEEP + "#H")]})
    h, p, pre = root["kids"]
    assert h["tag"] == "div" and h["attrs"] == {"role": "heading", "aria-level": "4"}
    assert [k["tag"] for k in h["kids"]] == ["#text", "a"] and h["kids"][1]["text"] == "[1]"
    assert [k["tag"] for k in p["kids"]] == ["#text", "code", "#text"] and p["kids"][1]["text"] == "f()"
    assert pre["tag"] == "pre" and pre["tabIndex"] == 0 and pre["attrs"] == {"aria-label": "Code"} and len(pre["kids"]) == 1
    code = pre["kids"][0]
    assert code["tag"] == "code" and code["attrs"] == {} and code["kids"] == []
    assert code["text"] == "echo '<img src=x onerror=1>' & <b>"
    assert "sh" not in json.dumps([pre["attrs"], code["attrs"]])


@needs_node
def test_heading_level_maps_to_aria_level_capped_at_six(tmp_path):
    body = FAKE_DOM + "const root = mk('div'); lib.renderAnswer(root, input); console.log(JSON.stringify(dump(root).kids.map((k) => k.attrs['aria-level'])));"
    assert node_run(tmp_path, body, "# a\n## b\n### c\n#### d\n##### e\n###### f") == ["3", "4", "5", "6", "6", "6"]


@needs_node
@pytest.mark.parametrize("unit", ["`", "`a", "`a``", "``a`", "```\n", "```\ntext\n", "# ", "#", "```\nx\n```\ny\n", "`[1]`**", "`" + "[1]"])
def test_code_and_heading_parsing_is_linear(tmp_path, unit):
    body = """
    const time = (n) => { const t = process.hrtime.bigint(); lib.parseAnswer(input.repeat(n)); return Number(process.hrtime.bigint() - t) / 1e6; };
    time(1000);
    const small = Math.max(time(200000 / input.length), 1), big = time(800000 / input.length);
    console.log(JSON.stringify({ small, big }));
    """
    t = node_run(tmp_path, body, unit)
    assert t["big"] < 1500 and t["big"] / t["small"] < 8, t


@needs_node
def test_huge_single_lines_do_not_overflow_the_stack(tmp_path):
    body = """lib.parseAnswer("`" + "[1]".repeat(200000) + "` " + "[1]".repeat(200000)); lib.parseAnswer("`".repeat(200000));
    console.log("[]");"""
    node_run(tmp_path, body, None)


def test_code_css_uses_tokens_and_scrolls_inside_the_block():
    css = (Path(web.__file__).parent / "static" / "app.css").read_text()
    pre = re.search(r"\.answer pre \{([^}]*)\}", css).group(1)
    assert "overflow-x: auto" in pre and "white-space: pre" in pre and "max-width: 100%" in pre and "var(--fg)" in pre and "var(--line)" in pre
    assert "pre" in css and ".ans-h" in css
    assert not re.search(r"\.answer[^{]*(pre|code)[^{]*\{[^}]*#[0-9a-f]{3,6}", css)  # no hard-coded colours: dark mode follows the tokens


def inline_kids(tmp_path, text, cites):
    return node_run(tmp_path, INLINE, {"text": text, "cites": cites})["kids"]


@needs_node
def test_markers_to_one_plain_page_url_are_muted_spans_not_links(tmp_path):
    cs = [cite(n, "33", "Runbook", url=DEEP) for n in (1, 2, 3)]
    kids = inline_kids(tmp_path, "a [1] b [2] c [3] d [1] e [2]", cs)
    marks = [k for k in kids if k["tag"] != "#text"]
    assert [(k["tag"], k["text"], k["cls"]) for k in marks] == [("span", t, "cite") for t in ("[1]", "[2]", "[3]", "[1]", "[2]")]
    assert all("href" not in k and k["attrs"] == {} and "tabIndex" not in k for k in marks)


@needs_node
def test_marker_with_fragment_url_stays_a_link_and_mixed_answers_split(tmp_path):
    cs = [cite(1, "33", "T", url=DEEP), cite(2, "33", "T", url=DEEP + "#Rollback"), cite(3, "44", "T", url=DEEP + "#")]
    kids = inline_kids(tmp_path, "[1] [2] [3]", cs)
    marks = [k for k in kids if k["tag"] != "#text"]
    assert [(k["tag"], k["text"]) for k in marks] == [("span", "[1]"), ("a", "[2]"), ("span", "[3]")]  # a bare # is not a section
    assert marks[1]["href"] == DEEP + "#Rollback" and marks[1]["attrs"]["aria-label"] == "Source 2: T"


@needs_node
@pytest.mark.parametrize("bad", UNSAFE)
def test_inline_marker_with_unsafe_url_is_plain_span_and_url_not_emitted(tmp_path, bad):
    kids = inline_kids(tmp_path, "x [1]", [cite(1, "33", "T", url=bad + "#frag")])
    assert (kids[1]["tag"], kids[1]["text"], kids[1]["cls"]) == ("span", "[1]", "cite")
    assert bad not in json.dumps(kids) and "T" not in [v for k in kids for v in k.get("attrs", {}).values()]


@needs_node
def test_inline_marker_text_never_reaches_an_attribute_and_unknown_marker_is_literal(tmp_path):
    kids = inline_kids(tmp_path, "[01] and [9]", [cite(1, "33", "Title", url=DEEP)])
    assert [(k["tag"], k["text"]) for k in kids] == [("span", "[01]"), ("#text", " and "), ("#text", "[9]")]
    assert kids[0]["attrs"] == {} and kids[0]["cls"] == "cite" and "cls" not in kids[2]


@needs_node
def test_plain_markers_work_inside_list_items_headings_and_beside_bold(tmp_path):
    body = FAKE_DOM + "const root = mk('div'); lib.renderAnswer(root, input.text, lib.citeMap(input.cites)); console.log(JSON.stringify(dump(root)));"
    root = node_run(tmp_path, body, {"text": "# H [1]\n\n- item [1]\n\n**b** [1]", "cites": [cite(1, "33", "T", url=DEEP)]})
    h, ul, p = root["kids"]
    assert [(k["tag"], k["text"]) for k in h["kids"]] == [("#text", "H "), ("span", "[1]")]
    assert [(k["tag"], k["text"]) for k in ul["kids"][0]["kids"]] == [("#text", "item "), ("span", "[1]")]
    assert [(k["tag"], k["text"]) for k in p["kids"]] == [("strong", "b"), ("#text", " "), ("span", "[1]")]


def test_cite_css_is_muted_and_not_underlined():
    css = (Path(web.__file__).parent / "static" / "app.css").read_text()
    rule = re.search(r"\.cite\s*\{([^}]*)\}", css).group(1)
    assert "font-size" in rule and "text-decoration: none" in rule
    assert "var(--muted)" in rule and "color-mix" not in rule  # color-mix at 55% measured 3.75:1 in light mode


def _lum(hex_):
    ch = [int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    ch = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in ch]
    return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]


def _contrast(a, b):
    hi, lo = sorted((_lum(a), _lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_muted_token_meets_wcag_aa_on_bg_in_light_and_dark():
    css = (Path(web.__file__).parent / "static" / "app.css").read_text()
    sets = re.findall(r"--bg:\s*(#[0-9a-fA-F]{6})\b[^}]*?--muted:\s*(#[0-9a-fA-F]{6})\b", css)
    assert len(sets) == 2, "expected a light and a dark token set with plain 6-digit hex --bg and --muted"
    for bg, muted in sets:
        assert _contrast(muted, bg) >= 4.5, (muted, bg)
