"""Question -> ranked chunks. Vector search (LangChain store) and keyword search (SQL) are merged
with reciprocal rank fusion, then an optional cross-encoder reranks the best candidates.

Modes exist so each part can be measured on and off (see plan.md Results):
  vector           meaning search only
  keyword          keyword search only
  hybrid           both, merged with RRF
  hybrid+rerank    hybrid, then a cross-encoder reorders the top candidates

Why not the library's own hybrid search: it keeps the first question in a shared config object and
reuses it for every later question, and it ANDs all words of the question, which finds nothing for
natural-language questions. Here the keyword side ORs the words and is stateless."""
import argparse
import json
import logging
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from rag_common import ValidationError, check, load_jsonl, write_atomic
from rag_common.http import Route, serve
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
SERVE_TOP = 5  # /search default when the request has no `top`
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge's recommended query instruction


@dataclass
class Backends:
    """Each search returns Documents best first; metadata has chunk_id and page_id."""
    vector: Callable[[str, int], list[Document]]
    keyword: Callable[[str, int], list[Document]]
    rerank: Callable[[str, list[Document]], list[float]] | None = None


def keyword_query(question: str) -> str:
    """OR of the question's words, for to_tsquery. Only letters and digits of any language (plus
    underscore) survive, so nothing in the question can act as query syntax. Postgres drops stop
    words ("how", "the") itself. Words over MAX_WORD characters, or with no letter or digit, are dropped."""
    words = (w.lower() for w in re.findall(r"\w{3,}", question)
             if len(w) <= MAX_WORD and any(c.isalnum() for c in w))
    return " | ".join(dict.fromkeys(words))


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
    return {**safe_kv(chunk_ids=[d.metadata["chunk_id"] for d, _ in outputs], scores=[s for _, s in outputs]),
            **with_text("full", chunk_text=[d.page_content for d, _ in outputs])}


def _vector_or_keyword_inputs(inputs: dict) -> dict:
    return {**safe_kv(k=inputs["k"]), **with_text("questions", question=inputs["question"])}


def _vector_or_keyword_outputs(outputs: list[Document] | None) -> dict:
    if outputs is None:  # the traced call raised
        return {}
    return {**safe_kv(count=len(outputs), chunk_ids=[d.metadata["chunk_id"] for d in outputs]),
            **with_text("full", chunk_text=[d.page_content for d in outputs])}


def _rerank_inputs(inputs: dict) -> dict:
    return {**safe_kv(candidate_count=len(inputs["docs"])), **with_text("questions", question=inputs["question"])}


def _rerank_outputs(outputs: list[float] | None) -> dict:
    if outputs is None:  # the traced call raised
        return {}
    return safe_kv(scores=[round(s, 4) for s in outputs])


@traced(name="retrieve.search", run_type="chain", process_inputs=_search_inputs, process_outputs=_search_outputs)
def search(question: str, backends: Backends, mode: str, *, fetch: int = FETCH, top: int = TOP):
    """-> [(Document, score)] best first, at most `top`."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")
    if fetch < 1 or top < 1:
        raise ValueError(f"fetch and top must be at least 1 (got fetch={fetch}, top={top})")
    if mode == "hybrid+rerank" and backends.rerank is None:
        raise ValueError("hybrid+rerank needs a reranker")
    docs: dict[str, Document] = {}

    def branch(find: Callable[[str, int], list[Document]]) -> list[str]:
        found = find(question, fetch)
        for d in found:
            docs.setdefault(d.metadata["chunk_id"], d)
        return [d.metadata["chunk_id"] for d in found]

    rankings = []
    if mode != "keyword":
        rankings.append(branch(backends.vector))
    if mode != "vector":
        rankings.append(branch(backends.keyword))
    ranked = rrf(rankings)
    if mode == "hybrid+rerank":
        ranked = ranked[:fetch]
        scores = backends.rerank(question, [docs[i] for i, _ in ranked])
        if len(scores) != len(ranked):
            raise ValueError(f"reranker returned {len(scores)} scores for {len(ranked)} candidates")
        ranked = sorted(zip((i for i, _ in ranked), scores), key=lambda kv: -kv[1])  # stable: ties keep fused order
    return [(docs[i], float(s)) for i, s in ranked[:top]]


def retrieve(question: str, backends: Backends, mode: str, *, fetch: int = FETCH, top: int = TOP) -> list[dict]:
    """search(), shaped as retrieval_result.v1 `ranked` items."""
    return [{"page_id": d.metadata["page_id"], "chunk_id": d.metadata["chunk_id"], "score": s}
            for d, s in search(question, backends, mode, fetch=fetch, top=top)]


def _clean(v) -> str:
    return v.strip() if isinstance(v, str) else ""


def hit_from(doc: Document, score: float) -> dict | None:
    """Shape one (Document, score) as a search_response hit, or None if it cannot be cited or shown.
    chunk.v1 allows empty title/url, search_response.v1 does not, so one such chunk must not fail the whole
    response. Empty title falls back to heading_path[0] only when that is itself non-empty (chunking puts the
    page title first, attachments included); a blank first entry means the title is unknown, and falling back
    to a later heading would show a section name as the page title. Empty title with no such fallback, empty
    url, or no text left after stripping the embedded heading prefix, drops the hit."""
    m = doc.metadata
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


def search_hits(question: str, backends: Backends, mode: str, top: int, *, fetch: int = FETCH) -> list[dict]:
    """search(), shaped as search_response hits. The only ranking path is search(); hits that cannot be
    shown (see hit_from) are skipped and logged by chunk id, never sent with a blank field."""
    hits = []
    for d, s in search(question, backends, mode, fetch=fetch, top=top):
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
    hits = search_hits(req["question"], backends, mode, req.get("top", SERVE_TOP), fetch=fetch)
    return {"schema_version": 1, "request_id": req["request_id"], "mode": mode, "hits": hits}


def routes(backends: Backends, mode: str, fetch: int = FETCH) -> dict[str, Route]:
    return {"POST /search": Route("search_request.v1", "search_response.v1",
                                  lambda req: handle_search(req, backends, mode, fetch))}


def run(data_dir: Path, backends: Backends, mode: str, *, fetch: int = FETCH, top: int = TOP) -> int:
    """Answer every golden question and write data/retrieval/results.jsonl for evals."""
    golden = load_jsonl(data_dir / "golden.jsonl", "golden.v1")
    lines = []
    for q in golden:
        record = {"schema_version": 1, "question_id": q["id"],
                  "ranked": retrieve(q["question"], backends, mode, fetch=fetch, top=top)}
        try:
            check(record, "retrieval_result.v1")
        except ValidationError as e:
            raise ValueError(f"question {q['id']}: invalid retrieval result ({e.message})") from e
        lines.append(json.dumps(record) + "\n")
    write_atomic(data_dir / "retrieval" / "results.jsonl", "".join(lines))
    return len(golden)


KEYWORD_SQL = (
    f'SELECT "{ID_COLUMN}", "{CONTENT_COLUMN}", page_id, url, title, "{METADATA_JSON_COLUMN}" FROM "{TABLE}" '
    f'WHERE "{TSV_COLUMN}" @@ to_tsquery(\'english\', :q) '
    f'ORDER BY ts_rank_cd("{TSV_COLUMN}", to_tsquery(\'english\', :q), 1) DESC LIMIT :k'
)


def keyword_row_to_doc(r) -> Document:
    """Row of KEYWORD_SQL -> Document. url and title live in their own columns (not the JSON metadata), so
    they must be selected, or keyword hits cannot be cited (the vector store returns them already)."""
    meta = json.loads(r[5]) if isinstance(r[5], str) else (r[5] or {})
    return Document(page_content=r[1], metadata={**meta, "chunk_id": r[0], "page_id": r[2], "url": r[3], "title": r[4]})


def build_backends(dsn: str, mode: str, *, prefix: bool = False) -> Backends:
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
    def vector(question: str, k: int) -> list[Document]:
        return store.similarity_search((QUERY_PREFIX if prefix else "") + question, k=k)

    @traced(name="retrieve.keyword", run_type="retriever",
            process_inputs=_vector_or_keyword_inputs, process_outputs=_vector_or_keyword_outputs)
    def keyword(question: str, k: int) -> list[Document]:
        tsquery = keyword_query(question)
        if not tsquery:
            return []
        with engine.connect() as conn:
            rows = conn.execute(sql, {"q": tsquery, "k": k}).all()
        return [keyword_row_to_doc(r) for r in rows]

    rerank = None
    if mode == "hybrid+rerank":
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(RERANK_MODEL, max_length=512)

        @traced(name="retrieve.rerank", run_type="chain",
                process_inputs=_rerank_inputs, process_outputs=_rerank_outputs)
        def rerank(question: str, docs: list[Document]) -> list[float]:
            return [float(s) for s in model.predict([(question, d.page_content) for d in docs])]

    return Backends(vector, keyword, rerank)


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
    a = ap.parse_args(argv)
    if a.command == "ask" and not a.question:
        ap.error("ask needs a question")
    try:
        backends = make_backends(os.environ.get("DATABASE_URL", DEFAULT_DSN), a.mode, prefix=a.prefix)
        if a.command == "ask":
            for i, h in enumerate(search_hits(a.question, backends, a.mode, min(a.top, 5), fetch=a.fetch), 1):
                snippet = " ".join(h["text"].split())[:110]
                print(f"{i}. {h['chunk_id']}  score={h['score']:.4f}  {' > '.join(h['heading_path'])}\n"
                      f"   {h['title']}  {h['url']}\n   {snippet}")
        elif a.command == "serve":
            logging.basicConfig(level=logging.INFO)
            print(f"retrieve serve mode={a.mode} on 127.0.0.1:{a.port}", file=sys.stderr)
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
