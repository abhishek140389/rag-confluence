"""Question -> grounded answer with [n] citations, or a refusal. All deterministic except the model call.

Flow: search (retrieve serve) -> retrieval gate -> numbered context -> llm (services/llm) -> parse_reply.
Refusal has three layers, none needing a second model call: (a) weak retrieval (no hits, or the
cross-encoder score of the best hit is below ANSWER_MIN_SCORE), (b) the model says NO_ANSWER,
(c) the reply carries no valid [n] citation. Only HTTP to other services: no LLM SDK is imported here.
Logs and traces carry ids and timings only; question, answer and chunk text stay out unless the
LANGSMITH_PAYLOAD level allows it (see rag_common.tracing)."""
import argparse
import json
import logging
import math
import os
import re
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from answer.anchors import deep_link
from rag_common import ValidationError, check, load_jsonl, write_atomic
from rag_common.http import Route, UpstreamError, post_json, serve
from rag_common.redact import has_unsafe_marker
from rag_common.tracing import flush, safe_kv, traced, with_text

log = logging.getLogger("rag.answer")
PROMPT_VERSION = "answer.v2"  # the prompt file name, surfaced in every response
SENTINEL = "NO_ANSWER"
_DECLINE = re.compile(r"""[\s*`"'>#]*NO_ANSWER(?![A-Za-z0-9_])""")  # a reply that STARTS with the sentinel (optionally wrapped in markdown/quotes) is a decline, even with trailing text
_MARKER = re.compile(r"\[(\d+)\]")
_FAKE_HEADER = re.compile(r"(?m)^[ \t]*\[(\d+)\]")  # a page line must not look like one of our numbered block headers
_CONTEXT_TAG = re.compile(r"</?\s*context", re.I)  # a page must not be able to close our data wrapper


def load_prompt(version: str = PROMPT_VERSION) -> str:
    return (resources.files("answer") / "prompts" / f"{version}.txt").read_text(encoding="utf-8").strip()


@dataclass(frozen=True)
class Config:
    min_score: float | None = None  # rerank-score gate; None = off
    top: int = 8
    budget_chars: int = 12000  # context size cap, whole blocks only
    max_tokens: int = 1024
    retrieve_timeout_s: float = 60.0  # the reranker can swap on a small machine
    llm_timeout_s: float = 120.0  # must stay above llm's own worst case (2 x 40 s Bedrock reads + backoff ~ 81 s)


def load_config(env: dict[str, str] | os._Environ = os.environ) -> Config:
    def seconds(name: str, default: float) -> float:
        v = float(env.get(name) or default)
        if not math.isfinite(v) or v <= 0:
            raise ValueError(f"{name} must be a positive number of seconds")
        return v

    raw = env.get("ANSWER_MIN_SCORE", "").strip()
    cfg = Config(min_score=float(raw) if raw else None,
                 top=int(env.get("ANSWER_TOP") or 8),
                 budget_chars=int(env.get("ANSWER_CONTEXT_CHARS") or 12000),
                 max_tokens=int(env.get("ANSWER_MAX_TOKENS") or 1024),
                 retrieve_timeout_s=seconds("ANSWER_RETRIEVE_TIMEOUT_S", 60.0),
                 llm_timeout_s=seconds("ANSWER_LLM_TIMEOUT_S", 120.0))
    if not 1 <= cfg.top <= 20 or cfg.budget_chars < 1 or not 1 <= cfg.max_tokens <= 4096:
        raise ValueError("ANSWER_TOP must be 1..20, ANSWER_CONTEXT_CHARS >= 1, ANSWER_MAX_TOKENS 1..4096")
    return cfg


@dataclass
class Deps:
    search: Callable[[dict], dict]  # search_request.v1 -> search_response.v1
    complete: Callable[[dict], dict]  # llm_request.v1 -> llm_response.v1


def real_deps(retrieve_url: str, llm_url: str, cfg: Config = Config()) -> Deps:
    return Deps(
        search=lambda r: post_json(f"{retrieve_url.rstrip('/')}/search", r, "search_request.v1", "search_response.v1",
                             timeout=cfg.retrieve_timeout_s),
        complete=lambda r: post_json(f"{llm_url.rstrip('/')}/complete", r, "llm_request.v1", "llm_response.v1", timeout=cfg.llm_timeout_s))


def _block(n: int, hit: dict) -> str:
    head = " > ".join([hit["title"], *hit["heading_path"]])
    body = _FAKE_HEADER.sub(r"(\1)", hit["text"])
    return _CONTEXT_TAG.sub("[tag removed]", f"[{n}] {head} ({hit['url']})\n{body}")


def _without_unsafe_hits(hits: list[dict]) -> tuple[list[dict], int]:
    """Never send an unsafe-marked hit to the model or cite it. An unsafe marker (anything but the strict
    `[REDACTED:url-credentials]@host` shape, see rag_common.redact) means ingest found sensitive
    content in this chunk; retrieve should already have dropped it, but answer deploys
    independently and must not assume that happened. A clean sibling hit from the same page is
    kept: retrieve already enforces the ACL on it, so hiding the whole page protects nothing
    extra (see chunk/README.md)."""
    kept = [h for h in hits if not has_unsafe_marker(h["text"], h["title"], h["url"], *h["heading_path"])]
    return kept, len(hits) - len(kept)


def build_prompt(question: str, hits: list[dict], budget_chars: int) -> tuple[str, str, list[dict]]:
    """-> (system, user, used_hits). Blocks are numbered 1.. in hit order. Lowest-ranked blocks are
    dropped whole until the context fits; the top block is always kept, even if it alone is over budget."""
    used, size = [], 0
    for hit in hits:
        block = _block(len(used) + 1, hit)
        if used and size + len(block) > budget_chars:
            break
        used.append(hit)
        size += len(block)
    blocks = "\n\n".join(_block(i, h) for i, h in enumerate(used, 1))
    user = f"<context>\n{blocks}\n</context>\n\nQuestion: {question}"
    return load_prompt(), user, used


def parse_reply(text: str, hits: list[dict], request_id: str = "-") -> tuple[str, list[dict], str | None]:
    """-> (answer, citations, refusal_reason). hits are the blocks the model saw, in numbered order.
    Markers pointing at a block that does not exist are removed from the text and counted."""
    text = text.strip()
    if _DECLINE.match(text):
        return "", [], "model_declined"
    bad = [m for m in _MARKER.findall(text) if not 1 <= int(m) <= len(hits)]
    if bad:
        log.warning("answer.bad_citation request_id=%s dropped=%d", request_id, len(bad))
    text = _MARKER.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= len(hits) else "", text).strip()
    order: list[int] = []
    for m in _MARKER.findall(text):
        if int(m) not in order:
            order.append(int(m))
    if not order:
        return "", [], "no_citation"
    cites = [{"n": n, "chunk_id": hits[n - 1]["chunk_id"], "page_id": hits[n - 1]["page_id"],
              "url": deep_link(hits[n - 1], hits), "title": hits[n - 1]["title"]} for n in order]
    return text, cites, None


def _upstream(name: str, fn: Callable[[dict], dict], req: dict) -> dict:
    try:
        return fn(req)
    except UpstreamError as e:  # name the upstream; a 4xx from it is our bug or theirs, not the caller's
        keep = e.status in (429, 503)  # any other status becomes 502 with a neutral code, so a client never blames the user
        raise UpstreamError(e.status if keep else 502, e.code if keep else "upstream_error", f"{name}: {e.message}") from e
    except ValueError as e:
        raise UpstreamError(502, "upstream_error", f"{name}: bad exchange ({type(e).__name__})") from e


def _ms(t0: float) -> int:
    return int((time.monotonic() - t0) * 1000)


def _refusal(reason: str, rid: str, timings: dict) -> dict:
    return {"schema_version": 1, "request_id": rid, "answer": "", "refused": True, "refusal_reason": reason,
            "citations": [], "prompt_version": PROMPT_VERSION, "timings_ms": timings}


def _answer_inputs(inputs: dict) -> dict:
    req = inputs["req"]
    return {**safe_kv(request_id=req.get("request_id"), user_ref=req["user_ref"]),
            **with_text("questions", question=req["question"])}


def _answer_outputs(outputs: tuple[dict, dict] | None) -> dict:
    if outputs is None:  # the traced call raised
        return {}
    resp, meta = outputs
    # leads with what a reader of the LangSmith row wants first; meta holds mode and top_score
    return {**safe_kv(refused=resp["refused"], refusal_reason=resp.get("refusal_reason"),
                      cited_page_ids=[c["page_id"] for c in resp["citations"]], top_score=meta["top_score"],
                      prompt_version=resp["prompt_version"], timings=resp["timings_ms"],
                      **{k: v for k, v in meta.items() if k != "top_score"}),
            **with_text("full", answer=resp["answer"])}


@traced(name="answer.answer", run_type="chain", process_inputs=_answer_inputs, process_outputs=_answer_outputs)
def _answer(req: dict, deps: Deps, cfg: Config) -> tuple[dict, dict]:
    t0 = time.monotonic()
    rid = req.get("request_id") or uuid.uuid4().hex
    try:
        return _answer_body(req, deps, cfg, rid, t0)
    except Exception:
        log.info("answer.done request_id=%s user_ref=%s status=error ms_total=%d", rid, req["user_ref"], _ms(t0))
        raise


def _answer_body(req: dict, deps: Deps, cfg: Config, rid: str, t0: float) -> tuple[dict, dict]:
    found = _upstream("retrieve", deps.search, {"schema_version": 1, "request_id": rid, "user_ref": req["user_ref"],
                                                "question": req["question"], "top": cfg.top})
    ms_retrieve = _ms(t0)
    hits, mode = found["hits"], found["mode"]
    if cfg.min_score is not None and mode != "hybrid+rerank":
        # RRF scores are rank-only (the top hit scores ~the same for every question), so a threshold on them is noise.
        msg = f"ANSWER_MIN_SCORE is set but retrieve runs mode {mode!r}; use hybrid+rerank or unset it"
        log.error("answer.misconfigured request_id=%s %s", rid, msg)  # the http layer logs only the exception type
        raise ValueError(msg)
    hits, redacted_hits_dropped = _without_unsafe_hits(hits)
    meta = {"mode": mode, "hit_chunk_ids": [h["chunk_id"] for h in hits], "top_score": hits[0]["score"] if hits else None}
    meta["redacted_hits_dropped"] = redacted_hits_dropped
    if not hits or (cfg.min_score is not None and hits[0]["score"] < cfg.min_score):
        resp = _refusal("weak_retrieval", rid, {"retrieve": ms_retrieve, "llm": 0, "total": _ms(t0)})
    else:
        system, user, used = build_prompt(req["question"], hits, cfg.budget_chars)
        t1 = time.monotonic()
        out = _upstream("llm", deps.complete, {
            "schema_version": 1, "request_id": rid, "user_ref": req["user_ref"], "purpose": "answer", "system": system,
            "messages": [{"role": "user", "content": user}], "max_tokens": cfg.max_tokens, "temperature": 0})
        ms_llm = _ms(t1)
        meta["stop_reason"] = out["stop_reason"]
        if out["stop_reason"] == "max_tokens":
            log.warning("answer.truncated request_id=%s", rid)
        text, cites, reason = parse_reply(out["text"], used, rid)
        timings = {"retrieve": ms_retrieve, "llm": ms_llm, "total": _ms(t0)}
        if reason:
            resp = {**_refusal(reason, rid, timings), "model_id": out["model_id"]}
        else:
            resp = {"schema_version": 1, "request_id": rid, "answer": text, "refused": False, "citations": cites,
                    "prompt_version": PROMPT_VERSION, "model_id": out["model_id"], "timings_ms": timings}
    log.info("answer.done request_id=%s user_ref=%s refused=%s reason=%s top_score=%s redacted_hits_dropped=%d cited_page_ids=%s ms_retrieve=%d ms_llm=%d ms_total=%d",
             rid, req["user_ref"], resp["refused"], resp.get("refusal_reason"),
             f"{meta['top_score']:.4f}" if meta["top_score"] is not None else "-",
             meta["redacted_hits_dropped"],
             ",".join(c["page_id"] for c in resp["citations"]), *(resp["timings_ms"][k] for k in ("retrieve", "llm", "total")))
    return resp, meta


def answer(req: dict, deps: Deps, cfg: Config) -> dict:
    """req is a validated answer_request.v1 -> answer_response.v1. UpstreamError names retrieve or llm."""
    return _answer(req, deps, cfg)[0]


def run(data_dir: Path, deps: Deps, cfg: Config) -> int:
    """Answer every line of answer_golden.jsonl in order. Successes go to answers/results.jsonl, upstream
    failures to answers/errors.jsonl (id, code, upstream name; never the question). Exit 1 if any failed:
    `evals answer-score` then exits 2 on the missing ids, so a partial run cannot be scored by accident."""
    golden = load_jsonl(data_dir / "answer_golden.jsonl", "answer_golden.v1")
    lines, errors = [], []
    for g in golden:
        try:
            resp = answer({"request_id": g["id"], "user_ref": "eval", "question": g["question"]}, deps, cfg)
        except UpstreamError as e:
            errors.append(json.dumps({"id": g["id"], "code": e.code, "upstream": e.message.split(":", 1)[0]}))
            continue
        check(resp, "answer_response.v1")
        lines.append(json.dumps(resp, ensure_ascii=False))
    write_atomic(data_dir / "answers" / "results.jsonl", "\n".join(lines) + ("\n" if lines else ""))
    errs = data_dir / "answers" / "errors.jsonl"
    if errors:
        write_atomic(errs, "\n".join(errors) + "\n")
    else:
        errs.unlink(missing_ok=True)  # never leave a previous run's failures next to a clean result
    print(f"answered {len(lines)} of {len(golden)} questions, {len(errors)} failed"
          + (f" (see {errs})" if errors else ""))
    return 1 if errors else 0


def main(argv: list[str] | None = None, make_deps: Callable[[], Deps] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="answer")
    ap.add_argument("command", choices=("serve", "run"))
    ap.add_argument("--port", type=int, default=8003)
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("DATA_DIR", "data")))
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    try:
        cfg = load_config()
        deps = (make_deps or (lambda: real_deps(os.environ.get("RETRIEVE_URL", "http://127.0.0.1:8001"),
                                                os.environ.get("LLM_URL", "http://127.0.0.1:8002"), cfg)))()
        if a.command == "run":
            return run(a.data_dir, deps, cfg)
        serve({"POST /answer": Route("answer_request.v1", "answer_response.v1", lambda r: answer(r, deps, cfg))},
              port=a.port, threaded=True, service="answer")
        return 0
    except (OSError, ValueError, UpstreamError, ValidationError) as e:
        print(f"error: {type(e).__name__}: {getattr(e, 'message', None) or e}", file=sys.stderr)
        return 2
    finally:
        flush()


if __name__ == "__main__":
    raise SystemExit(main())
