"""Retrieval evals: golden questions + retrieval results -> recall@k, MRR, pass/fail.

Pure and deterministic. It reads two files defined by contracts (golden.v1, retrieval_result.v2)
and never calls retrieval code, so any retriever that writes results.jsonl can be scored.

  recall@k  share of questions where at least one expected page is in the top k pages
  MRR       mean of 1/rank of the first expected page (0 if never found)
Ranks are per page: several chunks of one page use up a single rank.

answer-score does the same for the answer stage: answer_golden.v1 + answer_response.v1 lines in,
three pass-mark metrics out. Also deterministic.

access-check is the permissions leak eval: for one principal, reads retrieval_result.v2 lines and
data/acl/acl.json, and reports any ranked page that principal must not read. It also checks the
results file against the current run: every line must share one principal_ref and one
snapshot_synced_at (one retrieve run, one principal, one snapshot), that principal_ref must match
--principal, and that snapshot_synced_at must match the snapshot on disk right now -- otherwise the
file was produced for a different principal or against a different snapshot, and grading it would
be meaningless. Also file-only, no retrieve call and no DB: it reuses rag_common.acl so the read
rule exists in one place.

judge is the faithfulness judge: the only command here with a network dependency (purpose=judge
calls to services/llm), isolated in evals.judge so this module's other commands stay pure and
deterministic. See evals.judge's module docstring for the faithfulness definition and the drift gap.

correctness is the second judge, same module and same purpose=judge path: it compares each answer to
the golden reference_answer (fact coverage plus a contradiction flag; the script decides correct /
partial / incorrect). It never sees the sources, so it needs no chunk loading and has no drift gap."""
import argparse
import json
import math
import os
import sys
from collections.abc import Callable
from pathlib import Path

from rag_common import load_jsonl, write_atomic
from rag_common.acl import OPEN, allowed_pages, load_snapshot, parse_principal, principal_ref
from rag_common.http import UpstreamError, post_json
from rag_common.tracing import flush, safe_kv, traced

from evals.judge import _join_answers, _reject_duplicate_golden, agreement, correctness_agreement, judge_answers, judge_correctness

DEFAULT_ACL_MAX_AGE_S = 3600.0

K = 5
MIN_RECALL = 0.85  # plan.md target for retrieval, before the LLM is added
MIN_ANSWERED = 0.85  # answer stage pass marks: set before any measurement, flags not constants
MIN_CITATION = 0.85
MIN_REFUSED = 0.80
MIN_FAITHFUL = 0.85  # set before any measurement, flags not constants
MIN_AGREEMENT = 0.80
MIN_CORRECT = 0.70  # set before any measurement; per-question stricter than 0.85 faithful (all facts, no contradiction)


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
    """
      answerable_answered   answerable questions not refused / answerable questions
      citation_hit          answered answerable with a cited page in expected_page_ids / answered answerable
      citation_precision    distinct cited pages in expected / distinct cited pages (pooled, answered answerable)
      unanswerable_refused  unanswerable questions refused / unanswerable questions"""
    _reject_duplicate_golden(golden)
    by_id = _join_answers(golden, results)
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
    report_path = d / "evals" / "answer_report.json"
    try:
        golden = load_jsonl(d / "answer_golden.jsonl", "answer_golden.v1")
        if not golden:
            raise ValueError("answer_golden.jsonl has no questions")
        m = answer_score(golden, load_jsonl(d / "answers" / "results.jsonl", "answer_response.v1"))
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        report_path.unlink(missing_ok=True)
        return 2
    finally:
        flush()
    marks = {"answerable_answered": a.min_answered, "citation_hit": a.min_citation,
             "unanswerable_refused": a.min_refused}
    failed = [k for k, v in marks.items() if m[k] < v]
    report = {**m, **{k: round(m[k], 4) for k in (*marks, "citation_precision")},
              "thresholds": marks, "failed": failed, "passed": not failed}
    write_atomic(report_path, json.dumps(report, indent=2))
    for miss in m["misses"][:10]:
        print(f"MISS {miss['id']}: {miss['why']}")
    print(f"answer-eval questions={m['questions']} answered={m['answerable_answered']:.3f} "
          f"citation_hit={m['citation_hit']:.3f} precision={m['citation_precision']:.3f} "
          f"refused={m['unanswerable_refused']:.3f} {'PASS' if not failed else 'FAIL ' + ','.join(failed)}")
    return 1 if failed else 0


def _access_inputs(inputs: dict) -> dict:
    return {}  # never let the tracer capture the principal


def _access_outputs(outputs: dict | None) -> dict:
    """Counts and page ids only, never leak_items (question ids paired with page ids)."""
    if outputs is None:
        return {}
    return safe_kv(questions=outputs["questions"], ranked_pages=outputs["ranked_pages"],
                   restricted_served=outputs["restricted_served"], leaks=outputs["leaks"],
                   leak_page_ids=outputs["leak_page_ids"])


@traced(name="evals.access_check", run_type="chain", process_inputs=_access_inputs, process_outputs=_access_outputs)
def access_check(results: list[dict], principal, snap) -> dict:
    by_question: dict[str, dict] = {}
    for res in results:
        if res["question_id"] in by_question:
            raise ValueError(f"duplicate result for question {res['question_id']}")
        by_question[res["question_id"]] = res

    allowed = allowed_pages(principal, snap)
    open_allowed = allowed_pages(OPEN, snap)
    ranked_pages = restricted_served = 0
    leak_items = []
    for qid, res in by_question.items():
        for pid in rank_pages(res["ranked"]):
            ranked_pages += 1
            if pid not in allowed:
                leak_items.append({"question_id": qid, "page_id": pid})
            elif pid not in open_allowed:
                restricted_served += 1
    leak_page_ids = sorted({item["page_id"] for item in leak_items})
    return {"questions": len(by_question), "ranked_pages": ranked_pages, "restricted_served": restricted_served,
            "leaks": len(leak_items), "leak_page_ids": leak_page_ids, "leak_items": leak_items}


def _access_check_command(d: Path, a: argparse.Namespace) -> int:
    report_path = d / "evals" / "access_report.json"
    try:
        principal = a.principal
        ref = principal_ref(principal, os.environ.get("ACL_PSEUDONYM_KEY", ""))
        snap = load_snapshot(d / "acl" / "acl.json", a.acl_max_age_s)
        results = load_jsonl(a.results, "retrieval_result.v2")
        if not results:
            raise ValueError(f"{a.results.name} has no results")
        result_refs = {res["principal_ref"] for res in results}
        result_synced_ats = {res["snapshot_synced_at"] for res in results}
        if len(result_refs) > 1 or len(result_synced_ats) > 1:
            raise ValueError(f"{a.results.name} mixes more than one principal or snapshot")
        results_ref, results_synced_at = result_refs.pop(), result_synced_ats.pop()
        if results_ref != ref:
            raise ValueError("results were produced for a different principal than --principal names")
        if results_synced_at != snap.data["synced_at"]:
            raise ValueError("results were produced against a different ACL snapshot than the one on disk now")
        m = access_check(results, principal, snap)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        report_path.unlink(missing_ok=True)
        return 2
    finally:
        flush()
    report = {"principal_ref": ref, "snapshot_synced_at": snap.data["synced_at"],
              "results_snapshot_synced_at": results_synced_at, "acl_max_age_s": a.acl_max_age_s,
              "questions": m["questions"], "ranked_pages": m["ranked_pages"], "restricted_served": m["restricted_served"],
              "leaks": m["leaks"], "leak_page_ids": m["leak_page_ids"], "leak_items": m["leak_items"],
              "passed": m["leaks"] == 0}
    write_atomic(report_path, json.dumps(report, indent=2))
    for item in m["leak_items"][:10]:
        print(f"LEAK {item['question_id']}: page {item['page_id']}")
    print(f"eval access principal_ref={ref} questions={m['questions']} ranked_pages={m['ranked_pages']} "
          f"restricted_served={m['restricted_served']} leaks={m['leaks']} {'PASS' if report['passed'] else 'FAIL'}")
    return 1 if m["leaks"] else 0


def real_complete(llm_url: str) -> Callable[[dict], dict]:
    return lambda r: post_json(f"{llm_url.rstrip('/')}/complete", r, "llm_request.v1", "llm_response.v1", timeout=120.0)


def _load_chunks(chunks_dir: Path, page_ids: set[str]) -> dict[str, dict]:
    """chunk_id -> chunk.v1 record, for every chunk in every page file referenced by page_ids. A
    missing page file is not an error here: a citation whose chunk_id then can't be found gets
    judge.judge_answers' own drift-guard message, the same as a citation missing from an existing file."""
    by_id: dict[str, dict] = {}
    for pid in page_ids:
        f = chunks_dir / f"{pid}.jsonl"
        if f.exists():
            for c in load_jsonl(f, "chunk.v1"):
                by_id[c["chunk_id"]] = c
    return by_id


def _judge_command(d: Path, a: argparse.Namespace, complete: Callable[[dict], dict]) -> int:
    report_path = d / "evals" / "judge_report.json"
    agreement_block = None
    try:
        golden = load_jsonl(d / "answer_golden.jsonl", "answer_golden.v1")
        if not golden:
            raise ValueError("answer_golden.jsonl has no questions")
        results = load_jsonl(a.results, "answer_response.v1")
        chunks_by_id = _load_chunks(d / "chunks", {c["page_id"] for res in results for c in res["citations"]})
        m = judge_answers(golden, results, chunks_by_id, complete, a.limit)
        if a.labels is not None:
            agreement_block = agreement(m["per_question"], load_jsonl(a.labels, "judge_label.v1"))
    except (OSError, ValueError, UpstreamError) as e:
        print(f"error: {e}", file=sys.stderr)
        report_path.unlink(missing_ok=True)
        return 2
    finally:
        flush()

    limited = a.limit is not None
    thresholds = {"min_faithful": a.min_faithful}
    failed = [] if limited else ["faithful_rate"] if m["faithful_rate"] < a.min_faithful else []
    if agreement_block is not None:
        thresholds["min_agreement"] = a.min_agreement
        if not limited and (agreement_block["labelled"] == 0 or agreement_block["agreement"] < a.min_agreement
                             or agreement_block["judge_yes_human_no"] > 0):
            failed.append("agreement")

    report = {"prompt_version": m["prompt_version"], "judge_model_ids": m["judge_model_ids"],
              "answer_model_ids": m["answer_model_ids"], "judge_is_answer_model": m["judge_is_answer_model"],
              "questions_judged": m["questions_judged"], "faithful_rate": round(m["faithful_rate"], 4),
              "claim_support": round(m["claim_support"], 4), "unparsed": m["unparsed"], "unparsed_ids": m["unparsed_ids"],
              "per_question": m["per_question"], "agreement": agreement_block, "thresholds": thresholds,
              "failed": failed, "passed": None if limited else not failed, "limit": a.limit, "usage": m["usage"]}
    write_atomic(report_path, json.dumps(report, indent=2))

    shown = 0
    for p in m["per_question"]:
        if shown >= 10:
            break
        if not p["parsed"]:
            print(f"UNPARSED {p['id']}")
            shown += 1
        elif not p["faithful"]:
            print(f"UNFAITHFUL {p['id']}: {p['claims'] - p['supported']} of {p['claims']} claims unsupported")
            shown += 1

    agr_str = f"{agreement_block['agreement']:.3f}" if agreement_block is not None else "-"
    judge_model = ",".join(m["judge_model_ids"]) or "-"
    tail = f"DEV (limit {a.limit}, no gate)" if limited else ("PASS" if not failed else "FAIL " + ",".join(failed))
    print(f"judge-eval judged={m['questions_judged']} faithful={m['faithful_rate']:.3f} "
          f"claim_support={m['claim_support']:.3f} unparsed={m['unparsed']} agreement={agr_str} "
          f"judge_model={judge_model} same_as_answer={m['judge_is_answer_model']} {tail}")
    return 0 if limited or not failed else 1


def _correctness_command(d: Path, a: argparse.Namespace, complete: Callable[[dict], dict]) -> int:
    report_path = d / "evals" / "correctness_report.json"
    agreement_block = None
    try:
        golden = load_jsonl(d / "answer_golden.jsonl", "answer_golden.v1")
        if not golden:
            raise ValueError("answer_golden.jsonl has no questions")
        results = load_jsonl(a.results, "answer_response.v1")
        m = judge_correctness(golden, results, complete, a.limit)
        if a.labels is not None:
            agreement_block = correctness_agreement(m["per_question"], load_jsonl(a.labels, "correctness_label.v1"))
    except (OSError, ValueError, UpstreamError) as e:
        print(f"error: {e}", file=sys.stderr)
        report_path.unlink(missing_ok=True)
        return 2
    finally:
        flush()

    limited = a.limit is not None
    thresholds = {"min_correct": a.min_correct}
    failed = [] if limited else ["correct_rate"] if m["correct_rate"] < a.min_correct else []
    if agreement_block is not None:
        thresholds["min_agreement"] = a.min_agreement
        if not limited and (agreement_block["labelled"] == 0 or agreement_block["agreement"] < a.min_agreement
                             or agreement_block["judge_over_human"] > 0):
            failed.append("agreement")

    report = {"prompt_version": m["prompt_version"], "judge_model_ids": m["judge_model_ids"],
              "answer_model_ids": m["answer_model_ids"], "judge_is_answer_model": m["judge_is_answer_model"],
              "questions_judged": m["questions_judged"], "correct_rate": round(m["correct_rate"], 4),
              "partial_rate": round(m["partial_rate"], 4), "incorrect_rate": round(m["incorrect_rate"], 4),
              "fact_coverage": round(m["fact_coverage"], 4), "contradictions": m["contradictions"],
              "unparsed": m["unparsed"], "unparsed_ids": m["unparsed_ids"],
              "refused_answerable": m["refused_answerable"], "refused_answerable_ids": m["refused_answerable_ids"],
              "correct_of_answerable": round(m["correct_of_answerable"], 4),
              "per_question": m["per_question"], "agreement": agreement_block, "thresholds": thresholds,
              "failed": failed, "passed": None if limited else not failed, "limit": a.limit, "usage": m["usage"]}
    write_atomic(report_path, json.dumps(report, indent=2))

    shown = 0
    for p in m["per_question"]:
        if shown >= 10:
            break
        if not p["parsed"]:
            print(f"UNPARSED {p['id']}")
        elif p["verdict"] == "incorrect":
            print(f"INCORRECT {p['id']}")
        elif p["verdict"] == "partial":
            print(f"PARTIAL {p['id']}: {p['facts'] - p['covered']} of {p['facts']} facts missing")
        else:
            continue
        shown += 1

    agr_str = f"{agreement_block['agreement']:.3f}" if agreement_block is not None else "-"
    judge_model = ",".join(m["judge_model_ids"]) or "-"
    tail = f"DEV (limit {a.limit}, no gate)" if limited else ("PASS" if not failed else "FAIL " + ",".join(failed))
    print(f"correctness-eval judged={m['questions_judged']} correct={m['correct_rate']:.3f} "
          f"partial={m['partial_rate']:.3f} fact_coverage={m['fact_coverage']:.3f} unparsed={m['unparsed']} "
          f"refused_answerable={m['refused_answerable']} agreement={agr_str} "
          f"judge_model={judge_model} same_as_answer={m['judge_is_answer_model']} {tail}")
    return 0 if limited or not failed else 1


def main(argv: list[str] | None = None, make_complete: Callable[[], Callable[[dict], dict]] | None = None) -> int:
    """check: validate the golden set against the corpus. score: compute metrics, gate on --min-recall.
    access-check: leak eval for one principal against retrieval_result.v2 and data/acl/acl.json.
    judge: faithfulness judge over answer_response.v1 results, gate on --min-faithful (and
    --min-agreement when --labels is given). correctness: reference-answer judge, gate on --min-correct
    (and --min-agreement when --labels is given). `make_complete` mirrors answer.main's make_deps: a test
    injection hook, real runs build a lambda posting to LLM_URL.
    Exit codes: 0 ok (or a --limit dev run), 1 problems found or below threshold (or leaks found), 2 unusable input."""
    ap = argparse.ArgumentParser(prog="evals")
    ap.add_argument("command", choices=("check", "score", "answer-score", "access-check", "judge", "correctness"))
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("DATA_DIR", "data")))
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--min-recall", type=float, default=MIN_RECALL)
    ap.add_argument("--min-answered", type=float, default=MIN_ANSWERED)
    ap.add_argument("--min-citation", type=float, default=MIN_CITATION)
    ap.add_argument("--min-refused", type=float, default=MIN_REFUSED)
    ap.add_argument("--min-faithful", type=float, default=MIN_FAITHFUL)
    ap.add_argument("--min-correct", type=float, default=MIN_CORRECT)
    ap.add_argument("--min-agreement", type=float, default=MIN_AGREEMENT)
    ap.add_argument("--principal", type=str, default=None)
    ap.add_argument("--results", type=Path, default=None)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--acl-max-age-s", type=float, default=DEFAULT_ACL_MAX_AGE_S)
    a = ap.parse_args(argv)
    if a.k < 1:
        ap.error("--k must be at least 1")
    for flag in ("min_recall", "min_answered", "min_citation", "min_refused", "min_faithful", "min_correct", "min_agreement"):
        if not (math.isfinite(v := getattr(a, flag)) and 0 <= v <= 1):  # nan would make every gate pass
            ap.error(f"--{flag.replace('_', '-')} must be a number between 0 and 1")
    if a.limit is not None and a.limit < 1:
        ap.error("--limit must be an integer >= 1")
    d = a.data_dir
    if a.command == "answer-score":
        return _answer_score_command(d, a)
    if a.command in ("judge", "correctness"):
        if a.results is None:
            a.results = d / "answers" / "results.jsonl"
        complete = (make_complete or (lambda: real_complete(os.environ.get("LLM_URL", "http://127.0.0.1:8002"))))()
        return (_judge_command if a.command == "judge" else _correctness_command)(d, a, complete)
    if a.command == "access-check":
        if not (math.isfinite(a.acl_max_age_s) and a.acl_max_age_s > 0):
            ap.error("--acl-max-age-s must be a finite number > 0")
        if a.principal is None:
            ap.error("--principal is required for access-check")
        try:
            a.principal = parse_principal(a.principal)
        except ValueError as e:
            ap.error(str(e))
        if a.results is None:
            a.results = d / "retrieval" / "results.jsonl"
        return _access_check_command(d, a)
    report_path = d / "evals" / "report.json"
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
        m = score(golden, load_jsonl(d / "retrieval" / "results.jsonl", "retrieval_result.v2"), a.k)
    except (OSError, ValueError) as e:  # missing file, bad line, questions and results that do not match
        print(f"error: {e}", file=sys.stderr)
        if a.command != "check":  # check owns no report file
            report_path.unlink(missing_ok=True)
        return 2
    finally:
        flush()  # a CLI process exits right after this; the SDK sends in a background thread

    passed = m["recall_at_k"] >= a.min_recall
    report = {**m, "recall_at_k": round(m["recall_at_k"], 4), "mrr": round(m["mrr"], 4),
              "min_recall": a.min_recall, "passed": passed}
    write_atomic(report_path, json.dumps(report, indent=2))
    for miss in m["misses"][:10]:
        print(f"MISS {miss['id']}: expected {miss['expected']} got {miss['got']}")
    print(f"eval questions={m['questions']} recall@{a.k}={m['recall_at_k']:.3f} mrr={m['mrr']:.3f} "
          f"min_recall={a.min_recall} {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
