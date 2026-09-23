"""Retrieval evals: golden questions + retrieval results -> recall@k, MRR, pass/fail.

Pure and deterministic. It reads two files defined by contracts (golden.v1, retrieval_result.v1)
and never calls retrieval code, so any retriever that writes results.jsonl can be scored.

  recall@k  share of questions where at least one expected page is in the top k pages
  MRR       mean of 1/rank of the first expected page (0 if never found)
Ranks are per page: several chunks of one page use up a single rank."""
import argparse
import json
import os
import sys
from pathlib import Path

from rag_common import load_jsonl, write_atomic
from rag_common.tracing import flush, safe_kv, traced

K = 5
MIN_RECALL = 0.85  # plan.md target for retrieval, before the LLM is added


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


@traced(name="evals.score", run_type="chain", process_inputs=_score_inputs, process_outputs=_score_outputs)
def score(golden: list[dict], results: list[dict], k: int = K) -> dict:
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


def main(argv: list[str] | None = None) -> int:
    """check: validate the golden set against the corpus. score: compute metrics, gate on --min-recall.
    Exit codes: 0 ok, 1 problems found or below threshold, 2 unusable input."""
    ap = argparse.ArgumentParser(prog="evals")
    ap.add_argument("command", choices=("check", "score"))
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("DATA_DIR", "data")))
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--min-recall", type=float, default=MIN_RECALL)
    a = ap.parse_args(argv)
    if a.k < 1:
        ap.error("--k must be at least 1")
    d = a.data_dir
    try:
        golden = load_jsonl(d / "golden.jsonl", "golden.v1")
        if not golden:
            raise ValueError("golden.jsonl has no questions")
        if a.command == "check":
            found = problems(golden, d / "chunks")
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
