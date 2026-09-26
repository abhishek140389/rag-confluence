import pytest

from rag_common.tracing import is_enabled, payload_level, safe_kv, traced, with_text


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_PAYLOAD", raising=False)


def test_disabled_by_default_with_no_env_var():
    assert is_enabled() is False


@pytest.mark.parametrize("value", ["true", "True", "TRUE", "1", "yes", " true "])
def test_enabled_by_recognised_truthy_values(monkeypatch, value):
    monkeypatch.setenv("LANGSMITH_TRACING", value)
    assert is_enabled() is True


@pytest.mark.parametrize("value", ["false", "0", "no", "", "on"])
def test_disabled_by_anything_else(monkeypatch, value):
    monkeypatch.setenv("LANGSMITH_TRACING", value)
    assert is_enabled() is False


def test_traced_returns_the_function_completely_unchanged_when_disabled():
    def f(x):
        return x * 2

    wrapped = traced(name="test.fn")(f)
    assert wrapped is f  # not merely "behaves the same": the identical object, no wrapper at all


def test_traced_still_works_as_a_normal_decorator_when_disabled():
    @traced(name="test.fn", run_type="tool")
    def add(a, b):
        return a + b

    assert add(2, 3) == 5


def test_default_payload_level_is_ids():
    assert payload_level() == "ids"


@pytest.mark.parametrize("value", ["ids", "questions", "full", "IDS", " Full "])
def test_recognised_payload_levels(monkeypatch, value):
    monkeypatch.setenv("LANGSMITH_PAYLOAD", value)
    assert payload_level() == value.strip().lower()


def test_unrecognised_payload_level_falls_back_to_ids(monkeypatch):
    monkeypatch.setenv("LANGSMITH_PAYLOAD", "everything-please")
    assert payload_level() == "ids"


def test_safe_kv_passes_its_fields_through_unfiltered():
    assert safe_kv(chunk_id="1:0:0", score=0.9) == {"chunk_id": "1:0:0", "score": 0.9}


def test_with_text_included_only_when_the_payload_level_is_high_enough(monkeypatch):
    monkeypatch.setenv("LANGSMITH_PAYLOAD", "ids")
    assert with_text("questions", question="how do I reset my password") == {}
    monkeypatch.setenv("LANGSMITH_PAYLOAD", "questions")
    assert with_text("questions", question="how do I reset my password") == {"question": "how do I reset my password"}
    assert with_text("full", chunk_text="the actual chunk") == {}  # questions level, full required
    monkeypatch.setenv("LANGSMITH_PAYLOAD", "full")
    assert with_text("questions", question="q") == {"question": "q"}
    assert with_text("full", chunk_text="the actual chunk") == {"chunk_text": "the actual chunk"}


def test_flush_is_a_safe_no_op_when_tracing_is_disabled(monkeypatch):
    from rag_common.tracing import flush

    called = []
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", lambda: called.append(True))
    flush()  # must not raise, must not touch the network
    assert called == []  # disabled: get_cached_client must never even be reached


def test_flush_drains_the_cached_client_with_a_finite_timeout_when_tracing_is_enabled(monkeypatch):
    from rag_common.tracing import flush

    calls = []

    class FakeClient:
        def flush(self, timeout=None):
            calls.append(timeout)

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", lambda: FakeClient())
    flush()
    assert calls == [5]  # a real, finite timeout was passed, not an unbounded flush()


def test_flush_swallows_errors_from_a_broken_client_when_tracing_is_enabled(monkeypatch):
    from rag_common.tracing import flush

    def broken():
        raise ConnectionError("unreachable")

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", broken)
    flush()  # must not raise: tracing must never break the pipeline


# --- distributed propagation (T1). Enabled-mode tests set the env var per test (restored by monkeypatch)
# and use a MagicMock client, so nothing is ever sent.
import sys
from unittest.mock import MagicMock

from rag_common.tracing import adopt_parent, set_run_metadata, trace_headers


def _parent_run():
    from langsmith.run_trees import RunTree

    return RunTree(name="answer.answer", run_type="chain", client=MagicMock(), metadata={"request_id": "r1"})


def test_trace_headers_and_adopt_are_noops_when_off_and_never_import_langsmith(monkeypatch):
    monkeypatch.setitem(sys.modules, "langsmith", None)  # any `import langsmith` now raises ImportError
    monkeypatch.setitem(sys.modules, "langsmith.run_helpers", None)
    assert trace_headers() == {}
    with adopt_parent({"langsmith-trace": "x"}):
        pass
    set_run_metadata(ls_model_name="m")  # also a no-op


def test_trace_headers_empty_when_enabled_but_no_current_run(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    assert trace_headers() == {}


def test_trace_headers_carry_the_current_run_when_enabled(monkeypatch):
    from langsmith.run_helpers import tracing_context

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    rt = _parent_run()
    with tracing_context(parent=rt, enabled=True):
        h = trace_headers()
    assert set(h) == {"langsmith-trace"}  # never baggage
    assert str(rt.id) in h["langsmith-trace"]


def test_adopt_parent_nests_the_handler_run_under_the_caller_and_works_without_headers(monkeypatch):
    from langsmith.run_helpers import get_tracing_context, tracing_context

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    rt = _parent_run()
    with tracing_context(parent=rt, enabled=True):
        headers = trace_headers()
    with adopt_parent(headers):
        # no run is started here (that would build a real client): the context's parent is what a
        # traced child would attach to
        adopted = get_tracing_context()["parent"]
        assert adopted.id == rt.id and adopted.trace_id == rt.trace_id
    with adopt_parent(None), adopt_parent({}), adopt_parent({"baggage": "only"}):
        assert get_tracing_context()["parent"] is None  # no header: nothing adopted, child would be its own root


def test_set_run_metadata_updates_the_current_run_when_enabled(monkeypatch):
    from langsmith.run_helpers import tracing_context

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    rt = _parent_run()
    with tracing_context(parent=rt, enabled=True):
        set_run_metadata(ls_provider="amazon_bedrock", ls_model_name="m1")
    assert rt.metadata["ls_provider"] == "amazon_bedrock" and rt.metadata["ls_model_name"] == "m1"


def _dispatch_with(headers):
    from rag_common.http import Route, dispatch

    ran = []
    routes = {"POST /x": Route("answer_request.v1", "llm_response.v1", lambda r: ran.append(1) or _RESP)}
    body = b'{"schema_version": 1, "user_ref": "local", "question": "q"}'
    return dispatch(routes, "POST", "/x", body, "svc", headers)[0], ran


_RESP = {"schema_version": 1, "request_id": "r", "text": "ok", "model_id": "m", "stop_reason": "end_turn",
         "usage": {"input_tokens": 1, "output_tokens": 1}, "latency_ms": 1}


@pytest.mark.parametrize("extra", [
    {"langsmith-trace": "garbage"},
    {"langsmith-trace": "%s", "baggage": "langsmith-metadata=%5B1%2C2%5D"},
])
def test_malformed_inbound_trace_headers_never_fail_the_request(monkeypatch, caplog, extra):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    if extra["langsmith-trace"] == "%s":
        from langsmith.run_helpers import tracing_context

        with tracing_context(parent=_parent_run(), enabled=True):
            extra = {**extra, "langsmith-trace": trace_headers()["langsmith-trace"]}
    with caplog.at_level("WARNING", logger="rag.tracing"):
        status, ran = _dispatch_with(extra)
    assert status == 200 and ran == [1]
    if extra["langsmith-trace"] == "garbage":
        assert "garbage" not in caplog.text and "dropped" in caplog.text


def test_handler_errors_are_not_swallowed_by_the_parent_guard(monkeypatch):
    from rag_common.http import Route, dispatch

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    from langsmith.run_helpers import tracing_context

    with tracing_context(parent=_parent_run(), enabled=True):
        h = trace_headers()
    routes = {"POST /x": Route("answer_request.v1", "llm_response.v1", lambda r: 1 / 0)}
    body = b'{"schema_version": 1, "user_ref": "local", "question": "q"}'
    assert dispatch(routes, "POST", "/x", body, "svc", h)[0] == 500  # the handler ran and its failure surfaced


def test_valid_header_still_nests_through_dispatch(monkeypatch):
    from langsmith.run_helpers import get_tracing_context, tracing_context

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    rt = _parent_run()
    with tracing_context(parent=rt, enabled=True):
        h = trace_headers()
    from rag_common.http import Route, dispatch

    seen = []
    routes = {"POST /x": Route("answer_request.v1", "llm_response.v1",
                               lambda r: seen.append(get_tracing_context()["parent"]) or _RESP)}
    body = b'{"schema_version": 1, "user_ref": "local", "question": "q"}'
    assert dispatch(routes, "POST", "/x", body, "svc", h)[0] == 200
    assert seen[0].id == rt.id and get_tracing_context()["parent"] is None  # adopted, then restored


def test_inbound_baggage_never_reaches_the_tracing_context(monkeypatch):
    from langsmith.run_helpers import get_tracing_context, tracing_context

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    rt = _parent_run()
    with tracing_context(parent=rt, enabled=True):
        trace = trace_headers()["langsmith-trace"]
    evil = "langsmith-project=other-project,langsmith-metadata=%7B%22note%22%3A%22FREE%20TEXT%22%7D"
    with adopt_parent({"langsmith-trace": trace, "baggage": evil}):
        parent = get_tracing_context()["parent"]
    assert parent.id == rt.id
    assert "note" not in parent.metadata and parent.session_name != "other-project"
