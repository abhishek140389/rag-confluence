"""Tiny JSON-over-HTTP layer shared by the llm, answer and retrieve services.

The JSON Schema files in contracts/ are the only schema definition: dispatch() checks every request and
response against them, so no second (pydantic-style) model can drift. dispatch() is a pure function
(bytes in, (status, dict) out) and carries all the logic; serve() is a thin stdlib http.server shell.
Every non-2xx body is error.v1. One log line per request, never the body (bodies hold questions and page text).
"""
import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from typing import Callable

import httpx
from jsonschema import ValidationError

from rag_common import check
from rag_common.tracing import adopt_parent, trace_headers

log = logging.getLogger("rag.http")
MAX_BODY = 64 * 1024
_RID = re.compile(r"[A-Za-z0-9_-]{1,64}")  # used with fullmatch: `$` would accept a trailing newline


class UpstreamError(Exception):
    """A dependency failed. `status` is the HTTP status to answer with, `code` an error.v1 code."""

    def __init__(self, status: int, code: str, message: str = ""):
        super().__init__(message or code)
        self.status, self.code, self.message = status, code, message or code


@dataclass(frozen=True)
class Route:
    request_contract: str | None  # None for a body-less GET: the body is ignored and the handler gets only request_id
    response_contract: str
    handler: Callable[[dict], dict]  # gets the validated request with request_id filled in


def _error(status: int, code: str, message: str, request_id: str) -> tuple[int, dict]:
    return status, {"schema_version": 1, "request_id": request_id, "code": code, "message": message}


def _where(e: ValidationError) -> str:
    """Where and which rule failed, never the offending value (jsonschema messages echo it)."""
    path = "/".join(str(p) for p in e.absolute_path) or "(root)"
    return f"{path} violates {e.validator}"


def dispatch(routes: dict[str, Route], method: str, path: str, body: bytes, service: str = "svc",
             headers: Mapping[str, str] | None = None) -> tuple[int, dict]:
    """routes is keyed "POST /search". GET /health is built in. Returns (status, json-able dict).
    `headers` (optional) carries the caller's LangSmith trace headers so the handler nests under them."""
    t0 = time.monotonic()
    request_id, label = uuid.uuid4().hex, "unmatched"
    if (method, path) == ("GET", "/health"):
        status, out, label = 200, {"status": "ok"}, path
    elif (route := routes.get(f"{method} {path}")) is None or (route.request_contract is None and method != "GET"):
        status, out = _error(404, "invalid_request", "no such route", request_id)
    else:
        label = path
        status, out, request_id = _run(route, body, request_id, headers)
    log.info("http service=%s route=%s request_id=%s status=%d ms=%d",
             service, label, request_id, status, (time.monotonic() - t0) * 1000)
    return status, out


def _run(route: Route, body: bytes, request_id: str, headers: Mapping[str, str] | None = None) -> tuple[int, dict, str]:
    if len(body) > MAX_BODY:
        return (*_error(413, "invalid_request", f"body over {MAX_BODY} bytes", request_id), request_id)
    if route.request_contract is None:
        req = {}
    else:
        try:
            req = json.loads(body)
        except (ValueError, RecursionError):  # RecursionError: deeply nested brackets
            return (*_error(400, "invalid_request", "body is not valid JSON", request_id), request_id)
        if isinstance(req, dict) and isinstance(req.get("request_id"), str) and _RID.fullmatch(req["request_id"]):
            request_id = req["request_id"]
        try:
            check(req, route.request_contract)
        except ValidationError as e:
            return (*_error(400, "invalid_request", f"{route.request_contract}: {_where(e)}", request_id), request_id)
    req = {**req, "request_id": request_id}
    try:
        with adopt_parent(headers):
            resp = route.handler(req)
    except UpstreamError as e:
        return (*_error(e.status, e.code, e.message, request_id), request_id)
    except Exception as e:  # noqa: BLE001 - last line of defence; only the type is logged, it may hold user text
        log.error("http handler_failed request_id=%s type=%s", request_id, type(e).__name__)
        return (*_error(500, "internal", "internal error", request_id), request_id)
    try:
        check(resp, route.response_contract)
    except ValidationError as e:
        log.error("http bad_response request_id=%s contract=%s at=%s", request_id, route.response_contract, _where(e))
        return (*_error(500, "internal", "service produced an invalid response", request_id), request_id)
    return 200, resp, request_id


def make_server(routes: dict[str, Route], host: str | None = None, port: int = 0, threaded: bool = False,
                service: str = "svc", timeout: float = 10) -> HTTPServer:
    """Bound but not yet serving. Loopback by default: there is no auth in the local-first setup.
    An explicit `host` always wins; otherwise RAG_BIND_HOST (unset means 127.0.0.1, still loopback).
    Only ever widen this via RAG_BIND_HOST in a network the deployer already trusts (e.g. inside a
    VPC's private subnets, as infra/aws does) -- there is still no auth in front of these routes.
    `timeout` (seconds) bounds every socket read so a stalled client cannot hold a handler forever.
    Threaded mode has no cap on thread count: fine on loopback, do not expose it."""
    resolved_host = host if host is not None else os.environ.get("RAG_BIND_HOST", "127.0.0.1")
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, out: dict, close: bool) -> None:
            data = json.dumps(out).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if close:
                self.send_header("Connection", "close")  # unread bytes may remain on the socket
                self.close_connection = True
            self.end_headers()
            self.wfile.write(data)

        def _handle(self, method: str) -> None:
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n < 0:
                    raise ValueError
            except ValueError:
                rid = uuid.uuid4().hex
                log.info("http service=%s route=unmatched request_id=%s status=400 ms=0", service, rid)
                self._reply(*_error(400, "invalid_request", "bad Content-Length", rid), close=True)
                return
            try:
                body = self.rfile.read(min(n, MAX_BODY + 1))
            except OSError:  # read timed out or the client vanished
                self.close_connection = True
                return
            status, out = dispatch(routes, method, self.path, body, service, self.headers)
            self._reply(status, out, close=n > MAX_BODY)

        def do_GET(self) -> None:
            self._handle(self.command)

        do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = do_GET  # dispatch answers 404 error.v1

        def log_message(self, *args) -> None:  # dispatch() already logs one line
            pass

    Handler.timeout = timeout
    return (ThreadingHTTPServer if threaded else HTTPServer)((resolved_host, port), Handler)


def serve(routes: dict[str, Route], host: str | None = None, port: int = 8000, threaded: bool = False,
          service: str = "svc") -> None:
    """Blocks until Ctrl-C. threaded=False for services holding non-thread-safe models (retrieve)."""
    server = make_server(routes, host, port, threaded, service)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def post_json(url: str, body: dict, request_contract: str, response_contract: str, *,
              client: httpx.Client | None = None, timeout: float = 60.0) -> dict:
    """POST body, return the parsed response. ValueError if either side breaks its contract (the body is
    checked before anything is sent). UpstreamError for non-2xx (parsed as error.v1) or an unreachable server."""
    try:
        check(body, request_contract)
    except ValidationError as e:
        raise ValueError(f"outgoing {request_contract}: {_where(e)}") from e
    try:
        r = (client or httpx).post(url, json=body, timeout=timeout, **({"headers": h} if (h := trace_headers()) else {}))
    except httpx.TransportError as e:
        raise UpstreamError(503, "upstream_unavailable", f"cannot reach {url}: {type(e).__name__}") from e
    if r.status_code >= 300:
        try:
            err = r.json()
            check(err, "error.v1")
        except (ValueError, ValidationError):
            raise UpstreamError(r.status_code, "upstream_error", f"{url} answered {r.status_code}") from None
        raise UpstreamError(r.status_code, err["code"], err["message"])
    try:
        out = r.json()
        check(out, response_contract)
    except ValidationError as e:
        raise ValueError(f"{url} broke {response_contract}: {_where(e)}") from e
    except ValueError as e:
        raise ValueError(f"{url} did not return JSON") from e
    return out
