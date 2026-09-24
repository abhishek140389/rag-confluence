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
    assert re.search(r"\bol\s*\{[^}]*list-style:\s*none", css)


def test_textarea_fills_column_without_overflow():
    css = (Path(web.__file__).parent / "static" / "app.css").read_text()
    rule = re.search(r"\ntextarea\s*\{([^}]*)\}", css).group(1)
    assert "width: 100%" in rule and "margin: 0" in rule and "box-sizing: border-box" in css
