"""Local chat web UI: `chat serve --port N`. Single turn, no streaming, stores nothing.

Served from a FIXED allowlist of three static files (never a path joined from the request), bound to
127.0.0.1 only. POST /api/ask goes through rag_common.http.dispatch, so the 64 KB body cap, error.v1 replies
and the one-log-line-per-request come from the shared layer. Nothing here logs question, answer or citation text."""
import html
import json
import logging
import sys
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from rag_common.http import MAX_BODY, Route, UpstreamError, dispatch, post_json

from chat.__main__ import ANSWER_TIMEOUT_S, REASONS, REFUSAL, request_body

log = logging.getLogger("chat.web")
STATIC = Path(__file__).parent / "static"
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
SECURITY_HEADERS = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


def confluence_host(base_url: str) -> str:
    """Host (with port if any) of CONFLUENCE_BASE_URL, or "" when unset or not http(s). Only this host gets links."""
    try:
        u = urlsplit(base_url.strip())
        if u.scheme not in ("http", "https") or not u.hostname:
            return ""
        host = f"[{u.hostname}]" if ":" in u.hostname else u.hostname  # hostname is already lowercased
        port = u.port  # ValueError on a bad port
        return host if port is None or port == {"http": 80, "https": 443}[u.scheme] else f"{host}:{port}"
    except ValueError:
        return ""


def build_assets(conf_host: str) -> dict[str, tuple[bytes, str]]:
    """The whole set of servable paths. index.html gets its two page parameters escaped into meta tags."""
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    page = page.replace("{{CONFLUENCE_HOST}}", html.escape(conf_host, quote=True))
    page = page.replace("{{TEXTS}}", html.escape(json.dumps({"refusal": REFUSAL, "reasons": REASONS}), quote=True))
    return {
        "/": (page.encode(), "text/html; charset=utf-8"),
        "/app.js": ((STATIC / "app.js").read_bytes(), "text/javascript; charset=utf-8"),
        "/app.css": ((STATIC / "app.css").read_bytes(), "text/css; charset=utf-8"),
    }


def make_ask_handler(answer_url: str, user_ref: str):
    def handler(req: dict) -> dict:
        question = req["question"].strip()
        if not question:
            raise UpstreamError(400, "invalid_request", "question is empty")
        body = request_body(question, user_ref)  # any client-sent user_ref is dropped here
        body["request_id"] = req["request_id"]
        try:
            return post_json(answer_url.rstrip("/") + "/answer", body, "answer_request.v1", "answer_response.v1",
                             timeout=ANSWER_TIMEOUT_S)
        except UpstreamError as e:
            raise UpstreamError(503, "upstream_unavailable", "The answer service is not available right now. Try again in a moment.") from e
    return handler


def make_server(port: int, answer_url: str, user_ref: str, base_url: str = "") -> ThreadingHTTPServer:
    """Bound to 127.0.0.1 (there is deliberately no host parameter), not yet serving."""
    assets = build_assets(confluence_host(base_url))
    routes = {"POST /api/ask": Route("answer_request.v1", "answer_response.v1", make_ask_handler(answer_url, user_ref))}

    class Handler(BaseHTTPRequestHandler):
        timeout = 10  # bounds every socket read so a stalled client cannot hold a thread

        def end_headers(self) -> None:  # also runs for send_error replies (400/414/431/501)
            for k, v in SECURITY_HEADERS.items():
                self.send_header(k, v)
            super().end_headers()

        def _send(self, status: int, data: bytes, ctype: str, close: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(data)

        def _json(self, status: int, out: dict, close: bool = False) -> None:
            self._send(status, json.dumps(out).encode(), "application/json", close)

        def _reject(self, status: int, code: str, message: str) -> None:
            rid = uuid.uuid4().hex
            log.info("chat.web rejected request_id=%s status=%d", rid, status)
            self._json(status, {"schema_version": 1, "request_id": rid, "code": code, "message": message}, close=True)

        def _guard(self) -> bool:
            """DNS-rebinding defence: only our own loopback names and port are accepted as Host."""
            p = self.server.server_port
            if self.headers.get("Host") not in (f"127.0.0.1:{p}", f"localhost:{p}"):
                self._reject(403, "invalid_request", "bad Host header")
                return False
            return True

        def do_GET(self) -> None:
            if not self._guard():
                return
            path = self.path.split("?", 1)[0]
            if path in assets:
                data, ctype = assets[path]
                log.info("chat.web static path=%s status=200", path)
                self._send(200, data, ctype)
                return
            self._json(*dispatch(routes, "GET", "/health" if path == "/health" else "/none", b"", "chat"))  # 200 or 404

        def do_POST(self) -> None:
            if not self._guard():
                return
            if self.path.split("?", 1)[0] != "/api/ask":
                self._no_route()
                return
            if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                self._reject(415, "invalid_request", "Content-Type must be application/json")
                return
            origin = self.headers.get("Origin")
            if origin is not None and origin != f"http://{self.headers.get('Host')}":
                self._reject(403, "invalid_request", "bad Origin header")
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n < 0:
                    raise ValueError
            except ValueError:
                self._reject(400, "invalid_request", "bad Content-Length")
                return
            try:
                body = self.rfile.read(min(n, MAX_BODY + 1))
            except OSError:
                self.close_connection = True
                return
            status, out = dispatch(routes, "POST", "/api/ask", body, "chat")
            self._json(status, out, close=n > MAX_BODY)

        def _no_route(self) -> None:  # dispatch answers 404 error.v1 (and logs one line) for an unknown route
            self._json(*dispatch(routes, "POST", "/none", b"", "chat"), close=True)

        def _other(self) -> None:
            if self._guard():
                self._no_route()

        do_OPTIONS = do_PUT = do_DELETE = do_PATCH = do_HEAD = _other  # no CORS preflight, ever

        def log_message(self, *args) -> None:  # http.server's default line would carry the request path
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def run(port: int, answer_url: str, user_ref: str, base_url: str) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    try:
        srv = make_server(port, answer_url, user_ref, base_url)
    except (OSError, OverflowError) as e:
        print(f"chat: cannot listen on 127.0.0.1:{port}: {getattr(e, 'strerror', None) or e}", file=sys.stderr)
        return 2
    print(f"chat UI on http://127.0.0.1:{srv.server_port} (answer service: {answer_url})", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
