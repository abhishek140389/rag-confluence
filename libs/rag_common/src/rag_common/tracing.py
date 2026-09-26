"""Optional tracing to LangSmith. Off unless LANGSMITH_TRACING=true, and off means off: `traced()`
returns the original function object, not a disabled wrapper, so there is no leftover code path
that could ever make a network call. Gate tests never set the env var, so they stay offline for
free; this is enforced by test_tracing.py rather than assumed.

Fact checked before building this (see decisions.md): LangChain's VectorStore.similarity_search is
a plain method with no built-in tracing, so nothing auto-instruments and leaks a question or chunk
text on its own. The only text LangSmith ever sees is what a caller explicitly puts into a traced
function's `process_inputs`/`process_outputs`, filtered by the payload policy below.

Payload policy (LANGSMITH_PAYLOAD, default "ids"): "ids" sends only ids, scores, timings and
settings, never free text; "questions" also allows the user's question text; "full" also allows
chunk text. Use `safe_kv()` for fields that are always fine to send, and `with_text(level, ...)`
for a field that should only go out once the policy allows it.

`traced()` reads LANGSMITH_TRACING exactly once, at import time (when the `@traced(...)` decorator
line runs), not per call. Setting or clearing the env var after the decorated module has already
been imported has no effect on it: whatever `is_enabled()` returned at that moment is baked in.
This is accepted, not a bug, because gate tests are guaranteed to import retrieve/evals modules
with the var unset (see each service's tests/conftest.py, which pops it before test collection
imports anything).

One trace across services (T1). The services talk over HTTP, so without help each service's run is
its own root trace in LangSmith. `trace_headers()` (caller side, used by http.post_json) returns the
current run's `langsmith-trace` header, and `adopt_parent()` (server side, used by http.dispatch) runs
the handler under that parent via `langsmith.tracing_context(parent=...)` (langsmith 0.13, where
`parent` accepts a header mapping). Both are no-ops that never import langsmith when tracing is off,
so nothing is sent and no header appears. Headers only: no body or contract change; a request without
the header just starts its own root trace as before.

Only `langsmith-trace` travels, never LangSmith's `baggage` header. Baggage carries the project name,
free-text metadata, tags and write replicas, so honouring an inbound one would let any local caller
steer traces to another project or add text past the payload policy. Without it the child run takes
the project from its own LANGSMITH_PROJECT, so all services must share that setting (they read the
same .env). A malformed inbound header must not fail the request: the parent is then dropped, one
warning is logged (never the header), and the handler runs as its own root trace.

Token usage (T1): llm.converse returns `usage_metadata` {input_tokens, output_tokens, total_tokens}
and sets run metadata `ls_provider` and `ls_model_name`, which is what LangSmith needs to fill Total
Tokens. Cost also needs a price entry for the model in LangSmith settings (a UI step).

Verify in LangSmith after a live question: one trace whose root is answer.answer with children
retrieve.serve and llm.converse; the root row output starts with refused and refusal_reason; the
llm.converse run shows token counts and the model name."""
import contextlib
import logging
import os
from collections.abc import Callable, Mapping
from typing import Any

log = logging.getLogger("rag.tracing")
_TRUTHY = {"1", "true", "yes"}
_LEVELS = ("ids", "questions", "full")


def is_enabled() -> bool:
    return os.environ.get("LANGSMITH_TRACING", "").strip().lower() in _TRUTHY


def payload_level() -> str:
    level = os.environ.get("LANGSMITH_PAYLOAD", "ids").strip().lower()
    return level if level in _LEVELS else "ids"


def safe_kv(**fields: Any) -> dict[str, Any]:
    """Fields that are always fine to send: ids, scores, counts, settings. Never put free text here."""
    return fields


def with_text(required_level: str, **fields: Any) -> dict[str, Any]:
    """Only include these fields if the current payload level is at or above `required_level`."""
    if _LEVELS.index(payload_level()) >= _LEVELS.index(required_level):
        return fields
    return {}


def traced(*args: Any, **kwargs: Any) -> Callable[[Callable], Callable]:
    """Same call shape as langsmith.traceable. Returns the function unwrapped when tracing is off."""
    if not is_enabled():
        def identity(fn: Callable) -> Callable:
            return fn
        return identity
    from langsmith import traceable

    return traceable(*args, **kwargs)


def trace_headers() -> dict[str, str]:
    """Distributed-trace header for an outgoing call. Empty unless tracing is on AND a run is active."""
    if not is_enabled():
        return {}
    from langsmith.run_helpers import get_current_run_tree

    run = get_current_run_tree()
    return {"langsmith-trace": run.to_headers()["langsmith-trace"]} if run is not None else {}


def set_run_metadata(**fields: Any) -> None:
    """Add id-safe metadata (ls_provider, ls_model_name, ...) to the current run. No-op when off."""
    if not is_enabled():
        return
    from langsmith.run_helpers import get_current_run_tree

    if (run := get_current_run_tree()) is not None:
        run.metadata.update(fields)


def adopt_parent(headers: Mapping[str, str] | None) -> contextlib.AbstractContextManager:
    """Context in which traced functions nest under the caller's run. No-op when tracing is off or the
    request carried no trace header. `headers` is any case-insensitive mapping (http.server's Message).
    Only `langsmith-trace` is read (see the module docstring). Only entering the parent is guarded: a
    bad header is dropped with a warning, while the handler's own errors still propagate."""
    if not is_enabled() or not headers or not (trace := headers.get("langsmith-trace")):
        return contextlib.nullcontext()
    from langsmith import tracing_context

    stack = contextlib.ExitStack()
    try:
        stack.enter_context(tracing_context(parent={"langsmith-trace": trace}))
    except Exception as e:  # noqa: BLE001 - malformed header; never log its content
        log.warning("tracing dropped an unusable parent trace header type=%s", type(e).__name__)
        return contextlib.nullcontext()
    return stack


def flush() -> None:
    """Wait for queued traces to send. No-op when tracing is off. Call before a short-lived CLI
    command exits: the SDK sends in a background thread, and a process that exits immediately can
    lose traces that were never flushed."""
    if not is_enabled():
        return
    from langsmith.run_trees import get_cached_client

    try:
        # get_cached_client(), not Client(): traceable()'s background sender uses the cached
        # client's queue, and a fresh Client() here would be empty and drain nothing. timeout=5:
        # long enough that a normal flush finishes, short enough that a stuck network doesn't
        # hang a CLI command forever.
        get_cached_client().flush(timeout=5)
    except Exception:
        pass  # tracing must never break the pipeline (unreachable LangSmith, bad key, etc.)
