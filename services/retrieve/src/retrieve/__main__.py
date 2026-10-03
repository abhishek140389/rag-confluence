"""Question -> ranked chunks. Vector search (LangChain store) and keyword search (SQL) are merged
with reciprocal rank fusion, then an optional cross-encoder reranks the best candidates.

Modes exist so each part can be measured on and off (see plan.md Results):
  vector           meaning search only
  keyword          keyword search only
  hybrid           both, merged with RRF
  hybrid+rerank    hybrid, then a cross-encoder reorders the top candidates

Why not the library's own hybrid search: it keeps the first question in a shared config object and
reuses it for every later question, and it ANDs all words of the question, which finds nothing for
natural-language questions. Here the keyword side ORs the words and is stateless.

Access control (see README "Access control"): every request loads the ACL snapshot (data/acl/acl.json), turns
it into the set of page ids the principal may read, and passes that set to both branches so restricted chunks
are never ranked. After ranking, a second check drops any hit whose page is no longer allowed or whose indexed
version differs from the snapshot's. A missing, stale or invalid snapshot fails closed (AclUnavailable)."""
import argparse
import json
import logging
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

from langchain_core.documents import Document
from rag_common import ValidationError, check, load_jsonl, write_atomic
from rag_common.acl import (MAX_FUTURE_S, AclUnavailable, Principal, Snapshot, allowed_pages, load_snapshot,
                            page_version, parse_principal, principal_ref)
from rag_common.http import Route, UpstreamError, serve
from rag_common.tracing import flush, safe_kv, traced, with_text
from rag_store import (CONTENT_COLUMN, DEFAULT_DSN, ID_COLUMN, METADATA_JSON_COLUMN, TABLE,
                       TSV_COLUMN)

MODES = ("vector", "keyword", "hybrid", "hybrid+rerank")
FETCH = 30  # candidates asked from each branch, and how many the reranker sees
TOP = 20  # chunks written per question; evals collapses them to pages
RRF_K = 60  # the usual constant: dampens how much rank 1 beats rank 2
RERANK_MODEL = "BAAI/bge-reranker-base"
MAX_WORD = 64  # longer "words" are hashes or junk, and Postgres refuses words over 2047 characters
log = logging.getLogger("retrieve")
_REDACTED = re.compile(r"\[REDACTED:", re.I)
SERVE_TOP = 5  # /search default when the request has no `top`
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge's recommended query instruction


DEFAULT_ACL_MAX_AGE_S = 3600.0


class AclView(NamedTuple):
    snapshot: Snapshot
    allowed: frozenset[str]  # page ids the principal may read
    age_s: float


@dataclass
class AclGuard:
    """Loads the snapshot for one principal. The parsed snapshot and allowed set are cached by the file's
    (mtime, inode, size), which is only the reload key: freshness is judged from the snapshot's own synced_at
    on every call, so an unchanged old file still goes stale. Failures are never cached and always raise
    AclUnavailable (logged with a reason), so callers cannot fall back to unfiltered results."""
    path: Path
    max_age_s: float
    principal: Principal
    ref: str  # principal_ref(): safe to log
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    _key: tuple | None = field(default=None, init=False, repr=False)
    _view: AclView | None = field(default=None, init=False, repr=False)

    def _fail(self, reason: str, age_s: float | None = None) -> AclUnavailable:
        self._key = self._view = None
        log.warning("retrieve.acl_unavailable reason=%s age_s=%s", reason, "na" if age_s is None else f"{age_s:.0f}")
        return AclUnavailable(reason)

    def current(self) -> AclView:
        try:
            st = self.path.stat()
        except FileNotFoundError:
            raise self._fail("missing") from None
        except OSError:
            raise self._fail("invalid") from None
        key = (st.st_mtime_ns, st.st_ino, st.st_size)
        now = self.clock()
        if key != self._key or self._view is None:
            try:
                snap = load_snapshot(self.path, self.max_age_s, now)
            except AclUnavailable as e:
                raise self._fail(e.reason) from None
            allowed = allowed_pages(self.principal, snap)
            self._key, self._view = key, AclView(snap, allowed, 0.0)
            log.info("retrieve.acl principal_ref=%s allowed_pages=%d", self.ref, len(allowed))
        snap = self._view.snapshot
        age = (now - snap.synced_at).total_seconds()
        if age > self.max_age_s:
            raise self._fail("stale", age)
        if age < -MAX_FUTURE_S:
            raise self._fail("future", age)
        return AclView(snap, self._view.allowed, age)


@dataclass
class Backends:
    """Each search returns Documents best first; metadata has chunk_id, page_id and version. Both searches
    take the allowed page ids and must return only chunks of those pages (never called with an empty set).
    `acl` is required: there is no way to build an unfiltered Backends."""
    vector: Callable[[str, int, frozenset[str]], list[Document]]
    keyword: Callable[[str, int, frozenset[str]], list[Document]]
    acl: AclGuard
    rerank: Callable[[str, list[Document]], list[float]] | None = None


def keyword_query(question: str) -> str:
    """OR of the question's words, for to_tsquery. Only letters and digits of any language (plus
    underscore) survive, so nothing in the question can act as query syntax. Postgres drops stop
    words ("how", "the") itself. Words over MAX_WORD characters, or with no letter or digit, are dropped."""
    words = (w.lower() for w in re.findall(r"\w{3,}", question)
             if len(w) <= MAX_WORD and any(c.isalnum() for c in w))
    return " | ".join(dict.fromkeys(words))


def _has_redaction(doc: Document) -> bool:
    m = doc.metadata
    return bool(_REDACTED.search(doc.page_content) or any(
        _REDACTED.search(value) for value in [m.get("title", ""), m.get("url", ""), *(m.get("heading_path") or [])]
    ))


def _without_redacted_pages(docs: list[Document]) -> list[Document]:
    redacted_pages = {str(d.metadata["page_id"]) for d in docs if _has_redaction(d)}
    return [d for d in docs if str(d.metadata["page_id"]) not in redacted_pages]


@traced(
    name="retrieve.rrf", run_type="chain",
    process_inputs=lambda i: safe_kv(list_sizes=[len(r) for r in i["rankings"]], k=i.get("k", RRF_K)),
    process_outputs=lambda o: safe_kv(fused_chunk_ids=[i for i, _ in o]) if o is not None else {},
)
def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score(item) = sum over the lists of 1 / (k + rank), rank from 1.
    Best first. Ties keep first-appearance order (the sort is stable). Chunk ids are plain
    identifiers, not free text, so they are safe to trace even under the default "ids" policy."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


# Tracing payload processors (see rag_common.tracing): named functions, not inline lambdas, so
# the actual redaction logic has its own tests independent of whether tracing is on. Each strips
# the input/output down to what LANGSMITH_PAYLOAD allows before it is ever handed to langsmith;
# `backends` (closures, a live store connection) and chunk_id-to-Document is dropped, never sent.

def _search_inputs(inputs: dict) -> dict:
    return {**safe_kv(mode=inputs["mode"], fetch=inputs.get("fetch", FETCH), top=inputs.get("top", TOP)),
            **with_text("questions", question=inputs["question"])}


def _search_outputs(outputs: list[tuple[Document, float]] | None) -> dict:
    if outputs is None:  # the traced call raised: langsmith calls process_outputs with None
        return {}
    visible_docs = _without_redacted_pages([d for d, _ in outputs])
    visible_ids = {d.metadata["chunk_id"] for d in visible_docs}
    visible = [(d, s) for d, s in outputs if d.metadata["chunk_id"] in visible_ids]
    return {**safe_kv(chunk_ids=[d.metadata["chunk_id"] for d, _ in visible], scores=[s for _, s in visible]),
            **with_text("full", chunk_text=[d.page_content for d, _ in visible])}


def _vector_or_keyword_inputs(inputs: dict) -> dict:
    n = {"allowed_pages": len(inputs["allowed"])} if "allowed" in inputs else {}  # a count, not the ids
    return {**safe_kv(k=inputs["k"], **n), **with_text("questions", question=inputs["question"])}


def _vector_or_keyword_outputs(outputs: list[Document] | None) -> dict:
    if outputs is None:  # the traced call raised
        return {}
    visible = _without_redacted_pages(outputs)
    # Branch traces happen before hybrid results are combined, so a clean sibling can be
    # traced before another branch reveals a redaction marker for the same page. Keep these
    # traces to identifiers only; the combined search trace applies page suppression.
    return safe_kv(count=len(visible), chunk_ids=[d.metadata["chunk_id"] for d in visible])


def _rerank_inputs(inputs: dict) -> dict:
    return {**safe_kv(candidate_count=len(inputs["docs"])), **with_text("questions", question=inputs["question"])}


def _rerank_outputs(outputs: list[float] | None) -> dict:
    if outputs is None:  # the traced call raised
        return {}
    return safe_kv(scores=[round(s, 4) for s in outputs])


@traced(name="retrieve.search", run_type="chain", process_inputs=_search_inputs, process_outputs=_search_outputs)
def search(question: str, backends: Backends, mode: str, *, fetch: int = FETCH, top: int = TOP,
           request_id: str = "-"):
    """-> [(Document, score)] best first, at most `top`, all readable by the principal (see AclGuard).
    Raises AclUnavailable when the snapshot cannot be trusted."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")
    if fetch < 1 or top < 1:
        raise ValueError(f"fetch and top must be at least 1 (got fetch={fetch}, top={top})")
    if mode == "hybrid+rerank" and backends.rerank is None:
        raise ValueError("hybrid+rerank needs a reranker")
    acl = backends.acl
    view = acl.current()
    if not view.allowed:  # nothing readable: run no query at all
        _log_check(acl, request_id, view, 0, 0, 0)
        return []
    docs: dict[str, Document] = {}

    def branch(find: Callable[[str, int, frozenset[str]], list[Document]]) -> list[str]:
        found = find(question, fetch, view.allowed)
        for d in found:
            docs.setdefault(d.metadata["chunk_id"], d)
        return [d.metadata["chunk_id"] for d in found]

    rankings = []
    if mode != "keyword":
        rankings.append(branch(backends.vector))
    if mode != "vector":
        rankings.append(branch(backends.keyword))
    redacted_pages = {str(d.metadata["page_id"]) for d in docs.values() if _has_redaction(d)}
    redacted_ids = {cid for cid, d in docs.items() if str(d.metadata["page_id"]) in redacted_pages}
    if redacted_ids:
        # Remove every retrieved chunk for an affected page before fusion or reranking. A clean
        # sibling must not cite the page even when its redacted chunk has a different rank.
        rankings = [[cid for cid in ranking if cid not in redacted_ids] for ranking in rankings]
        docs = {cid: d for cid, d in docs.items() if cid not in redacted_ids}
    ranked = rrf(rankings)
    if mode == "hybrid+rerank" and ranked:
        ranked = ranked[:fetch]
        scores = backends.rerank(question, [docs[i] for i, _ in ranked])
        if len(scores) != len(ranked):
            raise ValueError(f"reranker returned {len(scores)} scores for {len(ranked)} candidates")
        ranked = sorted(zip((i for i, _ in ranked), scores), key=lambda kv: -kv[1])  # stable: ties keep fused order
    # Post-rank check, before the [:top] cut so the cut cannot re-admit a dropped hit. The snapshot is
    # reloaded if it changed since the request began, and a hit whose page is no longer readable or whose
    # indexed version differs from the snapshot's is dropped (a missing version counts as different).
    view = acl.current()
    kept, dropped_acl, dropped_stale = [], 0, 0
    for i, s in ranked:
        d = docs[i]
        pid = str(d.metadata["page_id"])
        if pid not in view.allowed:
            dropped_acl += 1
        elif d.metadata.get("version") != page_version(view.snapshot, pid):
            dropped_stale += 1
        else:
            kept.append((d, float(s)))
    _log_check(acl, request_id, view, dropped_acl, dropped_stale, len(redacted_ids))
    return kept[:top]


def _log_check(acl: AclGuard, request_id: str, view: AclView, dropped_acl: int, dropped_stale: int,
               dropped_redacted: int) -> None:
    log.info("retrieve.check request_id=%s principal_ref=%s snapshot_age_s=%.0f dropped_acl=%d dropped_stale=%d dropped_redacted=%d",
             request_id, acl.ref, view.age_s, dropped_acl, dropped_stale, dropped_redacted)


def retrieve(question: str, backends: Backends, mode: str, *, fetch: int = FETCH, top: int = TOP,
             request_id: str = "-") -> list[dict]:
    """search(), shaped as retrieval_result.v2 `ranked` items."""
    return [{"page_id": d.metadata["page_id"], "chunk_id": d.metadata["chunk_id"], "score": s}
            for d, s in search(question, backends, mode, fetch=fetch, top=top, request_id=request_id)]


def _clean(v) -> str:
    return v.strip() if isinstance(v, str) else ""


def hit_from(doc: Document, score: float) -> dict | None:
    """Shape one (Document, score) as a search_response hit, or None if it cannot be cited or shown.
    chunk.v1 allows empty title/url, search_response.v1 does not, so one such chunk must not fail the whole
    response. Empty title falls back to heading_path[0] only when that is itself non-empty (chunking puts the
    page title first, attachments included); a blank first entry means the title is unknown, and falling back
    to a later heading would show a section name as the page title. Any redaction marker also drops the hit so
    the source page's title and URL cannot escape through the retrieval API. Empty title with no such fallback,
    empty url, or no text left after stripping the embedded heading prefix, drops the hit."""
    m = doc.metadata
    if _REDACTED.search(doc.page_content) or any(
        _REDACTED.search(value) for value in [m.get("title", ""), m.get("url", ""), *(m.get("heading_path") or [])]
    ):
        return None
    heading = [h for h in (m.get("heading_path") or []) if _clean(h)]
    first = (m.get("heading_path") or [""])[0]
    title = _clean(m.get("title")) or _clean(first)
    url = _clean(m.get("url"))
    prefix = " > ".join(m.get("heading_path") or []) + "\n\n"
    text = doc.page_content.removeprefix(prefix)  # once: the embedded form is prefix + text
    if not (title and url and text.strip()):
        return None
    return {"chunk_id": m["chunk_id"], "page_id": str(m["page_id"]), "score": float(score), "title": title,
            "url": url, "heading_path": heading or [title], "text": text}


def search_hits(question: str, backends: Backends, mode: str, top: int, *, fetch: int = FETCH,
                request_id: str = "-") -> list[dict]:
    """search(), shaped as search_response hits. The only ranking path is search(); hits that cannot be
    shown (see hit_from) are skipped and logged by chunk id, never sent with a blank field."""
    hits = []
    for d, s in search(question, backends, mode, fetch=fetch, top=top, request_id=request_id):
        h = hit_from(d, s)
        if h is None:
            log.warning("retrieve.skip_hit chunk_id=%s reason=missing_title_url_or_text", d.metadata["chunk_id"])
        else:
            hits.append(h)
    return hits


def _serve_inputs(inputs: dict) -> dict:
    req = inputs["req"]
    return {**safe_kv(request_id=req.get("request_id"), user_ref=req.get("user_ref"), mode=inputs["mode"],
                      top=req.get("top", SERVE_TOP)),
            **with_text("questions", question=req["question"])}


def _serve_outputs(outputs: dict | None) -> dict:
    if outputs is None:  # the handler raised
        return {}
    hits = outputs["hits"]
    return {**safe_kv(hit_count=len(hits), top_chunk_id=hits[0]["chunk_id"] if hits else None,
                      chunk_ids=[h["chunk_id"] for h in hits]),
            **with_text("full", chunk_text=[h["text"] for h in outputs["hits"]])}


@traced(name="retrieve.serve", run_type="chain", process_inputs=_serve_inputs, process_outputs=_serve_outputs)
def handle_search(req: dict, backends: Backends, mode: str, fetch: int = FETCH) -> dict:
    try:
        hits = search_hits(req["question"], backends, mode, req.get("top", SERVE_TOP), fetch=fetch,
                           request_id=req["request_id"])
    except AclUnavailable as e:  # already logged with its reason; the reason is safe to show
        raise UpstreamError(503, "upstream_unavailable", f"access snapshot unavailable ({e.reason})") from None
    return {"schema_version": 1, "request_id": req["request_id"], "mode": mode, "hits": hits}


def routes(backends: Backends, mode: str, fetch: int = FETCH) -> dict[str, Route]:
    return {"POST /search": Route("search_request.v1", "search_response.v1",
                                  lambda req: handle_search(req, backends, mode, fetch))}


def run(data_dir: Path, backends: Backends, mode: str, *, fetch: int = FETCH, top: int = TOP) -> int:
    """Answer every golden question and write data/retrieval/results.jsonl for evals. The principal_ref and
    snapshot_synced_at stamp is captured once at run start, before any question is answered; if the underlying
    ACL snapshot changes mid-run, later questions are filtered against the new snapshot but the file is still
    stamped with the original one, so access-check will correctly reject the file for a snapshot mismatch
    rather than silently mixing two snapshots' worth of filtering under one stamp (retrieval_result.v2)."""
    golden = load_jsonl(data_dir / "golden.jsonl", "golden.v1")
    view = backends.acl.current()
    ref = backends.acl.ref
    synced_at = view.snapshot.data["synced_at"]
    lines = []
    for q in golden:
        record = {"schema_version": 2, "question_id": q["id"], "principal_ref": ref, "snapshot_synced_at": synced_at,
                  "ranked": retrieve(q["question"], backends, mode, fetch=fetch, top=top, request_id=q["id"])}
        try:
            check(record, "retrieval_result.v2")
        except ValidationError as e:
            raise ValueError(f"question {q['id']}: invalid retrieval result ({e.message})") from e
        lines.append(json.dumps(record) + "\n")
    write_atomic(data_dir / "retrieval" / "results.jsonl", "".join(lines))
    return len(golden)


KEYWORD_SQL = (
    f'SELECT "{ID_COLUMN}", "{CONTENT_COLUMN}", page_id, url, title, "{METADATA_JSON_COLUMN}", version FROM "{TABLE}" '
    f'WHERE "{TSV_COLUMN}" @@ to_tsquery(\'english\', :q) AND page_id = ANY(:allowed) '
    f'ORDER BY ts_rank_cd("{TSV_COLUMN}", to_tsquery(\'english\', :q), 1) DESC LIMIT :k'
)


def keyword_row_to_doc(r) -> Document:
    """Row of KEYWORD_SQL -> Document. url and title live in their own columns (not the JSON metadata), so
    they must be selected, or keyword hits cannot be cited (the vector store returns them already)."""
    meta = json.loads(r[5]) if isinstance(r[5], str) else (r[5] or {})
    return Document(page_content=r[1], metadata={**meta, "chunk_id": r[0], "page_id": r[2], "url": r[3], "title": r[4],
                                                      "version": r[6]})


def build_backends(dsn: str, mode: str, *, acl: AclGuard, prefix: bool = False) -> Backends:
    """Real wiring. Loads only what the mode needs: the reranker is a ~1 GB model."""
    from rag_store import make_embeddings, open_store
    from sqlalchemy import create_engine, text

    store = open_store(dsn, make_embeddings())[0] if mode != "keyword" else None
    # hide_parameters=True: on a SQL error, SQLAlchemy's exception text otherwise includes the bound
    # :q value, which is the question's words (see keyword_query below) -- that leaks question text
    # into stderr and, once traced, into LangSmith's error field even under the default "ids" policy.
    engine = create_engine(dsn.replace("+asyncpg", "+psycopg"), hide_parameters=True)
    sql = text(KEYWORD_SQL)

    @traced(name="retrieve.vector", run_type="retriever",
            process_inputs=_vector_or_keyword_inputs, process_outputs=_vector_or_keyword_outputs)
    def vector(question: str, k: int, allowed: frozenset[str]) -> list[Document]:
        if not allowed:
            return []
        return store.similarity_search((QUERY_PREFIX if prefix else "") + question, k=k,
                                       filter={"page_id": {"$in": sorted(allowed)}})

    @traced(name="retrieve.keyword", run_type="retriever",
            process_inputs=_vector_or_keyword_inputs, process_outputs=_vector_or_keyword_outputs)
    def keyword(question: str, k: int, allowed: frozenset[str]) -> list[Document]:
        tsquery = keyword_query(question)
        if not tsquery or not allowed:
            return []
        with engine.connect() as conn:
            rows = conn.execute(sql, {"q": tsquery, "k": k, "allowed": sorted(allowed)}).all()
        return [keyword_row_to_doc(r) for r in rows]

    rerank = None
    if mode == "hybrid+rerank":
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(RERANK_MODEL, max_length=512)

        @traced(name="retrieve.rerank", run_type="chain",
                process_inputs=_rerank_inputs, process_outputs=_rerank_outputs)
        def rerank(question: str, docs: list[Document]) -> list[float]:
            return [float(s) for s in model.predict([(question, d.page_content) for d in docs])]

    return Backends(vector, keyword, acl, rerank)


def make_acl(data_dir: Path, principal_arg: str | None) -> AclGuard:
    """Principal: --principal, else RETRIEVE_PRINCIPAL, else `open`. A non-open principal needs ACL_PSEUDONYM_KEY
    (principal_ref refuses an empty one). ValueError on any bad value, which main reports as exit 2."""
    principal = parse_principal(principal_arg or os.environ.get("RETRIEVE_PRINCIPAL") or "open")
    try:
        max_age = float(os.environ.get("RETRIEVE_ACL_MAX_AGE_S") or DEFAULT_ACL_MAX_AGE_S)
    except ValueError:
        raise ValueError("RETRIEVE_ACL_MAX_AGE_S must be a number of seconds") from None
    if not max_age > 0 or max_age == float("inf"):
        raise ValueError("RETRIEVE_ACL_MAX_AGE_S must be a finite number > 0")
    return AclGuard(data_dir / "acl" / "acl.json", max_age, principal,
                    principal_ref(principal, os.environ.get("ACL_PSEUDONYM_KEY", "")))


def main(argv: list[str] | None = None, make_backends: Callable[..., Backends] = build_backends,
         serve_fn: Callable[..., None] = serve) -> int:
    """run: answer the golden questions into data/retrieval/results.jsonl (then `python -m evals score`).
    ask: print the top hits for one question. serve: POST /search on 127.0.0.1 (single-threaded). Exit codes: 0 ok, 2 unusable input."""
    ap = argparse.ArgumentParser(prog="retrieve")
    ap.add_argument("command", choices=("run", "ask", "serve"))
    ap.add_argument("question", nargs="?")
    ap.add_argument("--mode", choices=MODES, default="hybrid", help="hybrid scored best on the 41 golden questions; see plan.md Results")
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("DATA_DIR", "data")))
    ap.add_argument("--fetch", type=int, default=FETCH)
    ap.add_argument("--top", type=int, default=TOP)
    ap.add_argument("--prefix", action="store_true", help="prepend the bge query instruction to vector queries")
    ap.add_argument("--port", type=int, default=8001, help="serve only")
    ap.add_argument("--principal", help="'open' or 'account:<accountId>'; overrides RETRIEVE_PRINCIPAL (default open)")
    a = ap.parse_args(argv)
    if a.command == "ask" and not a.question:
        ap.error("ask needs a question")
    try:
        acl = make_acl(a.data_dir, a.principal)  # a bad principal, key or max age is a startup error, before any model load
        backends = make_backends(os.environ.get("DATABASE_URL", DEFAULT_DSN), a.mode, prefix=a.prefix, acl=acl)
        if a.command == "ask":
            for i, h in enumerate(search_hits(a.question, backends, a.mode, min(a.top, 5), fetch=a.fetch), 1):
                snippet = " ".join(h["text"].split())[:110]
                print(f"{i}. {h['chunk_id']}  score={h['score']:.4f}  {' > '.join(h['heading_path'])}\n"
                      f"   {h['title']}  {h['url']}\n   {snippet}")
        elif a.command == "serve":
            logging.basicConfig(level=logging.INFO)
            print(f"retrieve serve mode={a.mode} principal_ref={acl.ref} on 127.0.0.1:{a.port}", file=sys.stderr)
            serve_fn(routes(backends, a.mode, a.fetch), port=a.port, threaded=False, service="retrieve")
        else:
            n = run(a.data_dir, backends, a.mode, fetch=a.fetch, top=a.top)
            print(f"retrieve mode={a.mode} prefix={a.prefix} questions={n} top={a.top} -> {a.data_dir / 'retrieval' / 'results.jsonl'}")
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    finally:
        flush()  # a CLI process exits right after this; the SDK sends in a background thread
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
