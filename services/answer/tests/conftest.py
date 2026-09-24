"""Force tracing off before pytest imports anything. This must run at module level, not inside a
fixture: fixtures run once the test module (and whatever it imports) is already loaded, but
rag_common.tracing.traced() decides on/off at import time. A developer with LANGSMITH_TRACING=true
set in their shell would otherwise get real langsmith.traceable wrapping and real network calls
from gate tests (see the finding this closes: 29 "passing" tests hitting a real LangSmith endpoint)."""
import os

os.environ.pop("LANGSMITH_TRACING", None)
os.environ.pop("LANGCHAIN_TRACING_V2", None)
