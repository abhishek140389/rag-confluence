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
imports anything)."""
import os
from collections.abc import Callable
from typing import Any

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
