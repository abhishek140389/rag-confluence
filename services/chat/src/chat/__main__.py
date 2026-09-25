"""chat: CLI over services/answer. `chat ask "q"` asks once; `chat` alone is a loop (blank line or Ctrl-D exits);
`chat serve --port N` is the local web UI (chat.web).
Question and answer text are printed only, never logged or written to disk."""
import argparse
import os
import re
import sys

import httpx
from jsonschema import ValidationError
from rag_common import check
from rag_common.http import UpstreamError, post_json

# answer's worst case is 60 s retrieve + 120 s llm; both the CLI and the web UI wait a little longer than that
ANSWER_TIMEOUT_S = 190
REFUSAL = "I can't answer that from the indexed pages."
REASONS = {
    "weak_retrieval": "I could not find a page that matches your question well.",
    "model_declined": "The pages I found do not contain the answer.",
    "no_citation": ("I could not base an answer on your pages. I only answer questions about your Confluence content, "
                    "so try asking about a specific page or topic."),
}


_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def clean(s) -> str:
    """Strip C0/C1 control characters (ESC, CSI, OSC...) except newline and tab: page titles and model output are untrusted."""
    return _CTRL.sub("", str(s))


def request_body(question: str, user_ref: str) -> dict:
    return {"schema_version": 1, "user_ref": user_ref, "question": question}


def user_ref_ok(user_ref: str) -> bool:
    """user_ref is opaque and never an email: checked against the contract before any request."""
    try:
        check(request_body("x", user_ref), "answer_request.v1")
    except ValidationError:
        return False
    return True


def render(resp: dict) -> str:
    if resp["refused"]:
        return clean(f"{REFUSAL} {REASONS.get(resp['refusal_reason'], resp['refusal_reason'])}")
    pages: dict[str, list] = {}  # one Sources line per page, carrying every marker that points at it
    for c in resp["citations"]:
        pages.setdefault(c["page_id"], []).append(c)
    lines = ["".join(f"[{c['n']}]" for c in cs) + f" {cs[0]['title']} - {cs[0]['url']}" for cs in pages.values()]
    return clean(resp["answer"] + "\n\nSources:\n" + "\n".join(lines))


def ask(question: str, url: str, user_ref: str, client=None) -> str:
    """Returns the text to print. Raises UpstreamError / ValueError (caller maps to a friendly message)."""
    resp = post_json(url.rstrip("/") + "/answer", request_body(question, user_ref),
                     "answer_request.v1", "answer_response.v1", client=client, timeout=ANSWER_TIMEOUT_S)
    return render(resp)


def _run_one(question: str, url: str, user_ref: str, client=None) -> int:
    try:
        print(ask(question, url, user_ref, client))
        return 0
    except UpstreamError as e:
        print(f"answer service unavailable at {url} ({clean(e.code)}, HTTP {e.status})", file=sys.stderr)
    except httpx.InvalidURL:
        print(f"chat: ANSWER_URL is not a valid URL: {clean(url)}", file=sys.stderr)
    except ValueError as e:
        print(f"chat: bad request or response: {e}", file=sys.stderr)
    return 2


def port_number(v: str) -> int:
    n = int(v)
    if not 0 <= n <= 65535:
        raise argparse.ArgumentTypeError("must be 0-65535")
    return n


def main(argv: list[str] | None = None, client=None) -> int:
    try:
        return _main(argv, client)
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130


def _main(argv: list[str] | None, client) -> int:
    ap = argparse.ArgumentParser(prog="chat")
    ap.add_argument("command", nargs="?", choices=("ask", "serve"))
    ap.add_argument("question", nargs="?")
    ap.add_argument("--port", type=port_number, default=8004, help="serve: port on 127.0.0.1 (never another host)")
    a = ap.parse_args(argv)
    url = os.environ.get("ANSWER_URL", "http://127.0.0.1:8003")
    user_ref = os.environ.get("CHAT_USER_REF") or "local"
    if not user_ref_ok(user_ref):
        print("chat: CHAT_USER_REF must be an opaque id (letters, digits, . _ -, max 64), not an email", file=sys.stderr)
        return 2
    if a.command == "serve":
        if a.question:
            ap.error("serve takes no question")
        from chat.web import run  # lazy: the CLI paths do not need the web module
        return run(a.port, url, user_ref, os.environ.get("CONFLUENCE_BASE_URL", ""))
    if a.command == "ask":
        if not a.question or not a.question.strip():
            ap.error("ask needs a question")
        return _run_one(a.question, url, user_ref, client)
    if a.question:
        ap.error("use: chat ask \"question\"")
    rc = 0
    while True:
        try:
            q = input("? ").strip()
        except EOFError:
            return rc
        if not q:
            return rc
        rc = _run_one(q, url, user_ref, client)
        if rc:
            return rc


if __name__ == "__main__":
    sys.exit(main())
