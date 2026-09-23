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


def test_flush_is_a_safe_no_op_when_tracing_is_disabled():
    from rag_common.tracing import flush

    flush()  # must not raise, must not touch the network
