"""Retrieval evals: golden questions + retrieval results -> recall@k, MRR, pass/fail.

Pure and deterministic. It reads two files defined by contracts (golden.v1, retrieval_result.v1)
and never calls retrieval code, so any retriever that writes results.jsonl can be scored.

  recall@k  share of questions where at least one expected page is in the top k pages
  MRR       mean of 1/rank of the first expected page (0 if never found)
Ranks are per page: several chunks of one page use up a single rank.

answer-score does the same for the answer stage: answer_golden.v1 + answer_response.v1 lines in,
three pass-mark metrics out. Also deterministic. Faithfulness (an LLM judge) is not scored here."""
import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

from rag_common import load_jsonl, write_atomic
from rag_common.tracing import flush, safe_kv, traced

K = 5
MIN_RECALL = 0.85  # plan.md target for retrieval, before the LLM is added
MIN_ANSWERED = 0.85  # answer stage pass marks: set before any measurement, flags not constants
MIN_CITATION = 0.85
MIN_REFUSED = 0.80


def _score_inputs(inputs: dict) -> dict:
    return safe_kv(k=inputs.get("k", K))


def _score_outputs(outputs: dict | None) -> dict:
    """Numbers and miss ids only, never the miss question text: this run is a summary that keeps
    scores over time, not a place to send the private golden set."""
    if outputs is None:  # the traced call raised: langsmith calls process_outputs with None
        return {}
    return safe_kv(questions=outputs["questions"], recall_at_k=round(outputs["recall_at_k"], 4),
                   mrr=round(outputs["mrr"], 4), miss_ids=[m["id"] for m in outputs["misses"]])


def rank_pages(ranked: list[dict]) -> list[str]:
    """Chunk-level ranking -> page ids, best first, each page at its first appearance."""
    return list(dict.fromkeys(item["page_id"] for item in ranked))


def _reject_duplicate_golden(golden: list[dict]) -> None:
    if dups := sorted(i for i, n in Counter(q["id"] for q in golden).items() if n > 1):
        raise ValueError(f"duplicate ids in the golden set: {dups}")


@traced(name="evals.score", run_type="chain", process_inputs=_score_inputs, process_outputs=_score_outputs)
def score(golden: list[dict], results: list[dict], k: int = K) -> dict:
    _reject_duplicate_golden(golden)
    by_question: dict[str, dict] = {}
    for res in results:
        if res["question_id"] in by_question:
            raise ValueError(f"duplicate result for question {res['question_id']}")
        by_question[res["question_id"]] = res
    if extra := sorted(set(by_question) - {q["id"] for q in golden}):
        raise ValueError(f"results for questions not in the golden set: {extra}")
    if missing := [q["id"] for q in golden if q["id"] not in by_question]:
        raise ValueError(f"no retrieval result for questions: {missing}")

    hits, reciprocal, misses = 0, 0.0, []
    for q in golden:
        pages = rank_pages(by_question[q["id"]]["ranked"])
        expected = set(q["expected_page_ids"])
        rank = next((i for i, p in enumerate(pages, 1) if p in expected), None)
        if rank is not None:
            reciprocal += 1 / rank
        if rank is not None and rank <= k:
            hits += 1
        else:
            misses.append({"id": q["id"], "question": q["question"],
                           "expected": q["expected_page_ids"], "got": pages[:k]})
    n = len(golden)
    return {"k": k, "questions": n, "recall_at_k": hits / n, "mrr": reciprocal / n, "misses": misses}


def _answer_inputs(inputs: dict) -> dict:
    return {}


def _answer_outputs(outputs: dict | None) -> dict:
    """Numbers, refusal reason counts and miss ids only. Never question or answer text."""
    if outputs is None:
        return {}
    return safe_kv(questions=outputs["questions"], answerable_answered=round(outputs["answerable_answered"], 4),
                   citation_hit=round(outputs["citation_hit"], 4),
                   citation_precision=round(outputs["citation_precision"], 4),
                   unanswerable_refused=round(outputs["unanswerable_refused"], 4),
                   refusal_reasons=outputs["refusal_reasons"], miss_ids=[m["id"] for m in outputs["misses"]])


@traced(name="evals.answer_score", run_type="chain", process_inputs=_answer_inputs, process_outputs=_answer_outputs)
def answer_score(golden: list[dict], results: list[dict]) -> dict:
    """Join on id = request_id (duplicate, extra and missing are errors, as in score()).
      answerable_answered   answerable questions not refused / answerable questions
      citation_hit          answered answerable with a cited page in expected_page_ids / answered answerable
      citation_precision    distinct cited pages in expected / distinct cited pages (pooled, answered answerable)
      unanswerable_refused  unanswerable questions refused / unanswerable questions"""
    _reject_duplicate_golden(golden)
    by_id: dict[str, dict] = {}
    for res in results:
        if res["request_id"] in by_id:
            raise ValueError(f"duplicate result for question {res['request_id']}")
        by_id[res["request_id"]] = res
    if extra := sorted(set(by_id) - {q["id"] for q in golden}):
        raise ValueError(f"results for questions not in the golden set: {extra}")
    if missing := [q["id"] for q in golden if q["id"] not in by_id]:
        raise ValueError(f"no answer result for questions: {missing}")
    if not any(q["answerable"] for q in golden) or all(q["answerable"] for q in golden):
        raise ValueError("answer_golden needs at least one answerable and one unanswerable question")

    answerable = answered = hit = cited_total = cited_ok = unanswerable = refused_ok = 0
    reasons: dict[str, int] = {}
    misses = []
    for q in golden:
        res = by_id[q["id"]]
        if res["refused"]:
            reasons[res["refusal_reason"]] = reasons.get(res["refusal_reason"], 0) + 1
        if not q["answerable"]:
            unanswerable += 1
            if res["refused"]:
                refused_ok += 1
            else:
                misses.append({"id": q["id"], "why": "answered_unanswerable"})
            continue
        answerable += 1
        if res["refused"]:
            misses.append({"id": q["id"], "why": "refused_answerable"})
            continue
        answered += 1
        expected = set(q["expected_page_ids"])
        cited = {c["page_id"] for c in res["citations"]}
        cited_total += len(cited)
        cited_ok += len(cited & expected)
        if cited & expected:
            hit += 1
        else:
            misses.append({"id": q["id"], "why": "wrong_citation"})
    return {"questions": len(golden), "answerable": answerable, "unanswerable": unanswerable,
            "answerable_answered": answered / answerable,
            "citation_hit": hit / answered if answered else 0.0,
            "citation_precision": cited_ok / cited_total if cited_total else 0.0,
            "unanswerable_refused": refused_ok / unanswerable,
            "refusal_reasons": dict(sorted(reasons.items())), "misses": misses}


def _has_chunks(f: Path) -> bool:
    """True if the file has at least one non-blank line (a file of only whitespace has no chunks)."""
    with f.open() as lines:
        return any(line.strip() for line in lines)


def problems(golden: list[dict], chunks_dir: Path) -> list[str]:
    """Golden-set mistakes that would silently drag the score down: duplicate question ids and
    expected pages that are not in the corpus (typo, deleted) or produced no chunks."""
    files = list(chunks_dir.glob("[0-9]*.jsonl"))
    corpus = {f.stem for f in files if _has_chunks(f)}
    empty = {f.stem for f in files} - corpus
    found, seen = [], set()
    for q in golden:
        if q["id"] in seen:
            found.append(f"{q['id']}: duplicate question id")
        seen.add(q["id"])
        for pid in q["expected_page_ids"]:
            if pid not in corpus:
                why = "page has no chunks, so it can never be retrieved" if pid in empty else "page not found in data/chunks"
                found.append(f"{q['id']}: expected page {pid}: {why}")
    return found


def _answer_score_command(d: Path, a: argparse.Namespace) -> int:
    try:
        golden = load_jsonl(d / "answer_golden.jsonl", "answer_golden.v1")
        if not golden:
            raise ValueError("answer_golden.jsonl has no questions")
        m = answer_score(golden, load_jsonl(d / "answers" / "results.jsonl", "answer_response.v1"))
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    finally:
        flush()
    marks = {"answerable_answered": a.min_answered, "citation_hit": a.min_citation,
             "unanswerable_refused": a.min_refused}
    failed = [k for k, v in marks.items() if m[k] < v]
    report = {**m, **{k: round(m[k], 4) for k in (*marks, "citation_precision")},
              "thresholds": marks, "failed": failed, "passed": not failed}
    write_atomic(d / "evals" / "answer_report.json", json.dumps(report, indent=2))
    for miss in m["misses"][:10]:
        print(f"MISS {miss['id']}: {miss['why']}")
    print(f"answer-eval questions={m['questions']} answered={m['answerable_answered']:.3f} "
          f"citation_hit={m['citation_hit']:.3f} precision={m['citation_precision']:.3f} "
          f"refused={m['unanswerable_refused']:.3f} {'PASS' if not failed else 'FAIL ' + ','.join(failed)}")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    """check: validate the golden set against the corpus. score: compute metrics, gate on --min-recall.
    Exit codes: 0 ok, 1 problems found or below threshold, 2 unusable input."""
    ap = argparse.ArgumentParser(prog="evals")
    ap.add_argument("command", choices=("check", "score", "answer-score"))
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("DATA_DIR", "data")))
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--min-recall", type=float, default=MIN_RECALL)
    ap.add_argument("--min-answered", type=float, default=MIN_ANSWERED)
    ap.add_argument("--min-citation", type=float, default=MIN_CITATION)
    ap.add_argument("--min-refused", type=float, default=MIN_REFUSED)
    a = ap.parse_args(argv)
    if a.k < 1:
        ap.error("--k must be at least 1")
    for flag in ("min_recall", "min_answered", "min_citation", "min_refused"):
        if not (math.isfinite(v := getattr(a, flag)) and 0 <= v <= 1):  # nan would make every gate pass
            ap.error(f"--{flag.replace('_', '-')} must be a number between 0 and 1")
    d = a.data_dir
    if a.command == "answer-score":
        return _answer_score_command(d, a)
    try:
        golden = load_jsonl(d / "golden.jsonl", "golden.v1")
        if not golden:
            raise ValueError("golden.jsonl has no questions")
        if a.command == "check":
            found = problems(golden, d / "chunks")
            if (d / "answer_golden.jsonl").exists():  # optional: only the answer stage needs it
                answer_golden = load_jsonl(d / "answer_golden.jsonl", "answer_golden.v1")
                found += [f"answer_golden: {x}" for x in problems(answer_golden, d / "chunks")]
            print("\n".join(found) if found else f"golden ok: {len(golden)} questions")
            return 1 if found else 0
        m = score(golden, load_jsonl(d / "retrieval" / "results.jsonl", "retrieval_result.v1"), a.k)
    except (OSError, ValueError) as e:  # missing file, bad line, questions and results that do not match
        print(f"error: {e}", file=sys.stderr)
        return 2
    finally:
        flush()  # a CLI process exits right after this; the SDK sends in a background thread

    passed = m["recall_at_k"] >= a.min_recall
    report = {**m, "recall_at_k": round(m["recall_at_k"], 4), "mrr": round(m["mrr"], 4),
              "min_recall": a.min_recall, "passed": passed}
    write_atomic(d / "evals" / "report.json", json.dumps(report, indent=2))
    for miss in m["misses"][:10]:
        print(f"MISS {miss['id']}: expected {miss['expected']} got {miss['got']}")
    print(f"eval questions={m['questions']} recall@{a.k}={m['recall_at_k']:.3f} mrr={m['mrr']:.3f} "
          f"min_recall={a.min_recall} {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
