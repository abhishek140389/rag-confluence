import json
import socket
import threading
import time
import uuid

import httpx
import pytest

from rag_common.http import MAX_BODY, Route, UpstreamError, dispatch, make_server, post_json

REQ = {"schema_version": 1, "user_ref": "local", "question": "SECRETQUESTION?"}
RESP = {"schema_version": 1, "request_id": "r", "text": "ok", "model_id": "m", "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1}, "latency_ms": 1}


def make_routes(handler):
    return {"POST /answer": Route("answer_request.v1", "answer_response.v1", handler)}


def llm_routes(handler):
    return {"POST /complete": Route("answer_request.v1", "llm_response.v1", handler)}


def call(routes, body, method="POST", path="/complete"):
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    return dispatch(routes, method, path, raw)


def test_health_and_404_and_wrong_method():
    routes = llm_routes(lambda r: RESP)
    assert dispatch(routes, "GET", "/health", b"") == (200, {"status": "ok"})
    status, err = dispatch(routes, "POST", "/nope", b"{}")
    assert status == 404 and err["code"] == "invalid_request"
    assert dispatch(routes, "GET", "/complete", b"")[0] == 404


def test_invalid_request_400_and_message_never_echoes_body():
    calls = []
    routes = llm_routes(lambda r: calls.append(r) or RESP)
    status, err = call(routes, {**REQ, "user_ref": "leak@example.com", "x": "SECRETQUESTION"})
    assert status == 400 and err["code"] == "invalid_request" and calls == []
    assert "leak@example.com" not in err["message"] and "SECRETQUESTION" not in err["message"]
    status, err = call(routes, {**REQ, "question": 5})
    assert status == 400 and "question" in err["message"]
    check_err = call(routes, b"{not json")
    assert check_err[0] == 400 and "{not json" not in check_err[1]["message"]


def test_oversize_body_413_before_handler():
    calls = []
    routes = llm_routes(lambda r: calls.append(r) or RESP)
    status, err = call(routes, b" " * (MAX_BODY + 1))
    assert status == 413 and err["code"] == "invalid_request" and calls == []
    assert call(routes, json.dumps(REQ).encode().ljust(MAX_BODY))[0] == 200  # exactly at the limit is allowed


def test_generated_request_id_is_32_hex_and_supplied_one_is_echoed():
    seen = []
    routes = llm_routes(lambda r: seen.append(r["request_id"]) or {**RESP, "request_id": r["request_id"]})
    _, out = call(routes, REQ)
    assert len(seen[0]) == 32 and int(seen[0], 16) >= 0 and out["request_id"] == seen[0]
    call(routes, {**REQ, "request_id": "mine-1"})
    assert seen[1] == "mine-1"
    assert uuid.UUID(hex=seen[0])
    _, err = call(routes, {**REQ, "request_id": "mine-2", "question": ""})
    assert err["request_id"] == "mine-2"


def test_handler_invalid_response_is_500_internal():
    routes = llm_routes(lambda r: {**RESP, "stop_reason": "bogus"})
    status, err = call(routes, REQ)
    assert status == 500 and err["code"] == "internal" and "bogus" not in err["message"]


@pytest.mark.parametrize("exc", [ValueError("secret text"), RuntimeError("secret text"), KeyError("secret text")])
def test_handler_crash_is_500_internal_without_message(exc):
    def boom(r):
        raise exc
    status, err = call(llm_routes(boom), REQ)
    assert status == 500 and err["code"] == "internal" and "secret" not in err["message"]


@pytest.mark.parametrize("status,code", [(429, "upstream_throttled"), (503, "upstream_unavailable"),
                                         (502, "upstream_denied"), (502, "upstream_error")])
def test_upstream_error_maps_to_same_status_and_code(status, code):
    def boom(r):
        raise UpstreamError(status, code, "llm said no")
    got, err = call(llm_routes(boom), REQ)
    assert got == status and err["code"] == code and err["message"] == "llm said no"
    assert err["schema_version"] == 1 and len(err["request_id"]) == 32


def test_one_log_line_per_request_without_body(caplog):
    caplog.set_level("INFO", logger="rag.http")
    call(llm_routes(lambda r: {**RESP, "request_id": r["request_id"]}), {**REQ, "request_id": "rid1"})
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 1 and lines[0].startswith("http service=svc route=/complete request_id=rid1 status=200 ms=")
    assert "SECRETQUESTION" not in lines[0]


# post_json ---------------------------------------------------------------

def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_post_json_rejects_bad_outgoing_body_before_sending():
    hits = []
    c = client(lambda req: hits.append(req) or httpx.Response(200, json=RESP))
    with pytest.raises(ValueError, match="outgoing answer_request.v1"):
        post_json("http://x/complete", {**REQ, "user_ref": "a@b.com"}, "answer_request.v1", "llm_response.v1", client=c)
    assert hits == []


def test_post_json_success_sends_body_and_returns_parsed():
    seen = []
    c = client(lambda req: seen.append(json.loads(req.content)) or httpx.Response(200, json=RESP))
    assert post_json("http://x/complete", REQ, "answer_request.v1", "llm_response.v1", client=c) == RESP
    assert seen == [REQ]


def test_post_json_error_v1_becomes_upstream_error():
    err = {"schema_version": 1, "code": "upstream_denied", "message": "enable model access"}
    c = client(lambda req: httpx.Response(502, json=err))
    with pytest.raises(UpstreamError) as e:
        post_json("http://x/complete", REQ, "answer_request.v1", "llm_response.v1", client=c)
    assert (e.value.status, e.value.code, e.value.message) == (502, "upstream_denied", "enable model access")


def test_post_json_4xx_is_also_an_upstream_error():
    err = {"schema_version": 1, "code": "invalid_request", "message": "bad"}
    c = client(lambda req: httpx.Response(400, json=err))
    with pytest.raises(UpstreamError) as e:
        post_json("http://x/complete", REQ, "answer_request.v1", "llm_response.v1", client=c)
    assert (e.value.status, e.value.code) == (400, "invalid_request")


def test_post_json_non_error_v1_failure_body_is_generic_upstream_error():
    c = client(lambda req: httpx.Response(500, text="<html>oops</html>"))
    with pytest.raises(UpstreamError) as e:
        post_json("http://x/complete", REQ, "answer_request.v1", "llm_response.v1", client=c)
    assert (e.value.status, e.value.code) == (500, "upstream_error") and "oops" not in e.value.message


def test_post_json_unreachable_is_503_unavailable():
    def refuse(req):
        raise httpx.ConnectError("nope")
    with pytest.raises(UpstreamError) as e:
        post_json("http://x/complete", REQ, "answer_request.v1", "llm_response.v1", client=client(refuse))
    assert (e.value.status, e.value.code) == (503, "upstream_unavailable")


def test_post_json_contract_invalid_200_is_value_error():
    c = client(lambda req: httpx.Response(200, json={**RESP, "stop_reason": "bogus"}))
    with pytest.raises(ValueError, match="broke llm_response.v1"):
        post_json("http://x/complete", REQ, "answer_request.v1", "llm_response.v1", client=c)
    c = client(lambda req: httpx.Response(200, text="not json"))
    with pytest.raises(ValueError, match="did not return JSON"):
        post_json("http://x/complete", REQ, "answer_request.v1", "llm_response.v1", client=c)


# loopback smoke ----------------------------------------------------------

def test_serve_loopback_round_trip():
    routes = llm_routes(lambda r: {**RESP, "request_id": r["request_id"]})
    server = make_server(routes, port=0)
    assert server.server_address[0] == "127.0.0.1"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        assert httpx.get(base + "/health").json() == {"status": "ok"}
        out = post_json(base + "/complete", {**REQ, "request_id": "smoke"}, "answer_request.v1", "llm_response.v1")
        assert out["request_id"] == "smoke"
        big = httpx.post(base + "/complete", content=b"x" * (MAX_BODY + 10))
        assert big.status_code == 413 and big.json()["code"] == "invalid_request"
        bad = httpx.post(base + "/complete", json={**REQ, "question": ""})
        assert bad.status_code == 400
    finally:
        server.shutdown()
        server.server_close()
        t.join(2)


def test_bind_host_defaults_to_loopback_when_env_unset(monkeypatch):
    monkeypatch.delenv("RAG_BIND_HOST", raising=False)
    server = make_server(llm_routes(lambda r: r), port=0)
    try:
        assert server.server_address[0] == "127.0.0.1"
    finally:
        server.server_close()


def test_bind_host_env_override_widens_the_bind_address(monkeypatch):
    monkeypatch.setenv("RAG_BIND_HOST", "0.0.0.0")
    server = make_server(llm_routes(lambda r: r), port=0)
    try:
        assert server.server_address[0] == "0.0.0.0"
    finally:
        server.server_close()


def test_bind_host_explicit_argument_wins_over_env(monkeypatch):
    monkeypatch.setenv("RAG_BIND_HOST", "0.0.0.0")
    server = make_server(llm_routes(lambda r: r), host="127.0.0.1", port=0)
    try:
        assert server.server_address[0] == "127.0.0.1"
    finally:
        server.server_close()


# hardening ---------------------------------------------------------------

def raw_exchange(port, payload: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=3) as s:
        s.sendall(payload)
        chunks = []
        while (c := s.recv(4096)):
            chunks.append(c)
        return b"".join(chunks)


class Running:
    def __init__(self, routes, **kw):
        self.server = make_server(routes, port=0, **kw)
        self.port = self.server.server_address[1]
        self.t = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *a):
        self.server.shutdown()
        self.server.server_close()
        self.t.join(2)


@pytest.mark.parametrize("cl", ["-1", "abc"])
def test_bad_content_length_is_400_and_closes(cl):
    with Running(llm_routes(lambda r: RESP)) as srv:
        out = raw_exchange(srv.port, f"POST /complete HTTP/1.1\r\nHost: x\r\nContent-Length: {cl}\r\n\r\n".encode())
    assert out.startswith(b"HTTP/1.0 400") or out.startswith(b"HTTP/1.1 400")
    head, _, body = out.partition(b"\r\n\r\n")
    assert b"Connection: close" in head and json.loads(body)["code"] == "invalid_request"


def test_deeply_nested_json_is_400_not_crash():
    status, err = call(llm_routes(lambda r: RESP), b"[" * 60000)
    assert status == 400 and err["code"] == "invalid_request"


def test_request_id_with_trailing_newline_not_echoed():
    _, err = call(llm_routes(lambda r: RESP), {**REQ, "request_id": "abc\n", "question": ""})
    assert err["request_id"] != "abc\n" and len(err["request_id"]) == 32


def test_stalled_client_does_not_block_health_past_timeout():
    with Running(llm_routes(lambda r: RESP), timeout=0.3) as srv:
        stall = socket.create_connection(("127.0.0.1", srv.port))
        stall.sendall(b"POST /complete HTTP/1.1\r\nHost: x\r\nContent-Length: 10\r\n\r\n")
        t0 = time.monotonic()
        try:
            r = httpx.get(f"http://127.0.0.1:{srv.port}/health", timeout=3)
        finally:
            stall.close()  # also unblocks the handler if the timeout regressed, so the test fails instead of hanging
    assert r.status_code == 200 and time.monotonic() - t0 < 2


@pytest.mark.parametrize("method", ["PUT", "DELETE", "PATCH", "OPTIONS"])
def test_other_methods_get_error_v1_404(method):
    with Running(llm_routes(lambda r: RESP)) as srv:
        r = httpx.request(method, f"http://127.0.0.1:{srv.port}/complete")
    assert r.status_code == 404 and r.json()["code"] == "invalid_request"


def test_get_route_without_request_contract_serves_validated_body_and_rejects_post():
    seen = []
    routes = {"GET /status": Route(None, "error.v1", lambda r: seen.append(r) or {"schema_version": 1, "code": "internal", "message": "m"})}
    status, out = dispatch(routes, "GET", "/status", b"")
    assert status == 200 and out["code"] == "internal" and set(seen[0]) == {"request_id"}
    assert dispatch(routes, "GET", "/status", b"not json")[0] == 200  # a GET body is ignored, not parsed
    assert dispatch(routes, "POST", "/status", b"{}")[0] == 404
    # a body-less route registered under a non-GET key must never skip request validation
    assert dispatch({"POST /x": Route(None, "error.v1", lambda r: {})}, "POST", "/x", b"{}")[0] == 404


def test_get_route_response_is_still_validated():
    routes = {"GET /status": Route(None, "error.v1", lambda r: {"bad": 1})}
    status, out = dispatch(routes, "GET", "/status", b"")
    assert status == 500 and out["code"] == "internal"


def test_get_route_over_a_real_socket():
    routes = {"GET /status": Route(None, "error.v1", lambda r: {"schema_version": 1, "code": "internal", "message": "m"})}
    server = make_server(routes)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        r = httpx.get(f"http://127.0.0.1:{server.server_address[1]}/status", timeout=5)
        assert r.status_code == 200 and r.json()["message"] == "m"
        assert httpx.post(f"http://127.0.0.1:{server.server_address[1]}/status", json={}, timeout=5).status_code == 404
    finally:
        server.shutdown()
        server.server_close()


# --- trace propagation (T1)

def test_post_json_adds_trace_headers_only_when_tracing_supplies_them(monkeypatch):
    seen = []
    c = client(lambda req: seen.append(dict(req.headers)) or httpx.Response(200, json=RESP))
    post_json("http://x/complete", REQ, "answer_request.v1", "llm_response.v1", client=c)
    assert "langsmith-trace" not in seen[0] and "baggage" not in seen[0]  # off: no header
    monkeypatch.setattr("rag_common.http.trace_headers", lambda: {"langsmith-trace": "t1", "baggage": "b1"})
    post_json("http://x/complete", REQ, "answer_request.v1", "llm_response.v1", client=c)
    assert seen[1]["langsmith-trace"] == "t1" and seen[1]["baggage"] == "b1"


def test_dispatch_passes_the_caller_headers_to_adopt_parent(monkeypatch):
    got = []
    import contextlib
    monkeypatch.setattr("rag_common.http.adopt_parent", lambda h: got.append(h) or contextlib.nullcontext())
    hdrs = {"langsmith-trace": "t1"}
    status, _ = dispatch(llm_routes(lambda r: RESP), "POST", "/complete", json.dumps(REQ).encode(), "svc", hdrs)
    assert status == 200 and got == [hdrs]
    assert dispatch(llm_routes(lambda r: RESP), "POST", "/complete", json.dumps(REQ).encode())[0] == 200  # no headers


def test_real_server_reads_trace_headers_off_the_wire(monkeypatch):
    got = []
    import contextlib
    monkeypatch.setattr("rag_common.http.adopt_parent", lambda h: got.append(h.get("langsmith-trace")) or contextlib.nullcontext())
    with Running(llm_routes(lambda r: RESP)) as srv:
        httpx.post(f"http://127.0.0.1:{srv.port}/complete", json=REQ, headers={"langsmith-trace": "t9"}, timeout=5)
    assert got == ["t9"]
