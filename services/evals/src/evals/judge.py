"""Faithfulness judge: purpose=judge calls to services/llm. The only network-dependent code in
evals, kept in its own module so __main__.py's "pure and deterministic" claim stays true for
score/answer-score/access-check.

Faithfulness = every claim in an answer is supported by the text of the blocks the answer CITES,
not every block retrieve returned -- this matches answer.v2's own rule ("cite every claim with the
number of the block it came from"), so checking against cited blocks tests exactly the promise the
answer makes. Context is rebuilt from the citations plus data/chunks, not from a new contract field.

Drift gap: a chunk whose text changed under the same chunk_id and title since `answer run` produced
the results file is undetected (only chunk_id and title are checked, not content or mtime, since
`chunk` rewrites every file on every run regardless of change). Run `evals judge` right after
`answer run`, nothing else in between."""
import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable
from importlib import resources

from rag_common.http import UpstreamError
from rag_common.tracing import safe_kv, traced

JUDGE_PROMPT_VERSION = "judge.v1"
_TAG = re.compile(r"<\s*/?\s*(sources|answer|question)", re.I)  # a source or the answer must not be able to close our data wrappers
_FAKE_HEADER = re.compile(r"(?m)^[ \t]*\[(\d+)\]")  # a chunk must not be able to look like one of our numbered block headers
_FENCE = re.compile(r"^```[a-zA-Z]*\n?|```\s*$")


def load_judge_prompt(version: str = JUDGE_PROMPT_VERSION) -> str:
    return (resources.files("evals") / "prompts" / f"{version}.txt").read_text(encoding="utf-8").strip()


def _neutralize(text: str) -> str:
    return _TAG.sub("[tag removed]", text)


def _source_block(block: dict) -> str:
    head = " > ".join([block["title"], *block["heading_path"]])
    return _neutralize(f"[{block['n']}] {head}\n{_FAKE_HEADER.sub(r'(\1)', block['text'])}")


def build_judge_request(qid: str, question: str, answer_text: str, blocks: list[dict]) -> dict:
    """blocks: cited blocks only, in the answer's own n order and n numbers, each
    {n, title, heading_path, text}. reference_answer never goes anywhere near this request."""
    sources = "\n\n".join(_source_block(b) for b in blocks)
    user = (f"<sources>\n{sources}\n</sources>\n\n<question>{_neutralize(question)}</question>\n"
            f"<answer>\n{_neutralize(answer_text)}\n</answer>")
    return {"schema_version": 1, "request_id": qid, "user_ref": "eval", "purpose": "judge",
            "system": load_judge_prompt(), "messages": [{"role": "user", "content": user}],
            "max_tokens": 1024, "temperature": 0}


def parse_verdict(text: str) -> dict | None:
    """Fail-closed: anything not exactly {"claims": [{"claim": str, "supported": bool}, ...]},
    non-empty, returns None. `supported` must be a real bool: "true" (string) and 1 (int) are rejected."""
    text = _FENCE.sub("", text.strip()).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    claims = obj.get("claims")
    if not isinstance(claims, list) or not claims:
        return None
    for c in claims:
        if not isinstance(c, dict):
            return None
        claim, supported = c.get("claim"), c.get("supported")
        if not isinstance(claim, str) or not claim or not isinstance(supported, bool):
            return None
    return obj


def _judge_outputs(outputs: dict | None) -> dict:
    """Numbers and model ids only, never claim, answer or question text."""
    if outputs is None:
        return {}
    return safe_kv(questions_judged=outputs["questions_judged"], faithful_rate=round(outputs["faithful_rate"], 4),
                   claim_support=round(outputs["claim_support"], 4), unparsed=outputs["unparsed"],
                   judge_model_ids=outputs["judge_model_ids"], answer_model_ids=outputs["answer_model_ids"],
                   judge_is_answer_model=outputs["judge_is_answer_model"])


def _reject_duplicate_golden(golden: list[dict]) -> None:
    if dups := sorted(i for i, n in Counter(q["id"] for q in golden).items() if n > 1):
        raise ValueError(f"duplicate ids in the golden set: {dups}")


def _join_answers(golden: list[dict], results: list[dict]) -> dict[str, dict]:
    """Join on id = request_id. Duplicate, extra (a result for a question not in the golden set) and
    missing (a golden question with no result) are all errors: a silent gap here would score a
    partial run as if it were complete. Shared by answer_score and the judge CLI path."""
    by_id: dict[str, dict] = {}
    for res in results:
        if res["request_id"] in by_id:
            raise ValueError(f"duplicate result for question {res['request_id']}")
        by_id[res["request_id"]] = res
    if extra := sorted(set(by_id) - {q["id"] for q in golden}):
        raise ValueError(f"results for questions not in the golden set: {extra}")
    if missing := [q["id"] for q in golden if q["id"] not in by_id]:
        raise ValueError(f"no answer result for questions: {missing}")
    return by_id


def _call(complete: Callable[[dict], dict], req: dict) -> dict:
    try:
        return complete(req)
    except UpstreamError as e:
        raise UpstreamError(e.status, e.code, f"llm: {e.message}") from e
    except ValueError as e:
        raise UpstreamError(502, "upstream_error", f"llm: bad exchange ({type(e).__name__})") from e


def _citation_blocks(q: dict, res: dict, chunks_by_id: dict[str, dict]) -> list[dict]:
    blocks = []
    for cite in res["citations"]:
        chunk = chunks_by_id.get(cite["chunk_id"])
        if chunk is None:
            raise ValueError(f"citation {cite['chunk_id']} of {q['id']} not in data/chunks; re-run answer run")
        if chunk["title"] != cite["title"] or chunk["page_id"] != cite["page_id"]:
            raise ValueError(f"citation {cite['chunk_id']} of {q['id']} title or page changed since the "
                             "answer run; re-run answer run")
        blocks.append({"n": cite["n"], "title": cite["title"], "heading_path": chunk["heading_path"], "text": chunk["text"]})
    return blocks


@traced(name="evals.judge", run_type="chain", process_inputs=lambda inputs: {}, process_outputs=_judge_outputs)
def judge_answers(golden: list[dict], results: list[dict], chunks_by_id: dict[str, dict],
                   complete: Callable[[dict], dict], limit: int | None = None) -> dict:
    """Join golden and results on id (see _join_answers), judge every result with refused == false,
    in golden order, first `limit` of them if `limit` is given. Drift guards run before any LLM call:
    every citation's chunk_id must exist in chunks_by_id with a matching title and page_id, checked
    for every eligible question in one pass before the second pass makes any `complete` call."""
    _reject_duplicate_golden(golden)
    by_id = _join_answers(golden, results)
    eligible = [q for q in golden if not by_id[q["id"]]["refused"]]
    to_judge = eligible if limit is None else eligible[:limit]
    if not to_judge:
        raise ValueError("no answered results to judge")

    requests = []
    for q in to_judge:
        res = by_id[q["id"]]
        blocks = _citation_blocks(q, res, chunks_by_id)
        requests.append((q, res, build_judge_request(q["id"], q["question"], res["answer"], blocks)))

    per_question, judge_model_ids, answer_model_ids = [], set(), set()
    total_claims = total_supported = unparsed = 0
    unparsed_ids: list[str] = []
    usage = {"input_tokens": 0, "output_tokens": 0}

    for q, res, req in requests:
        answer_model_ids.add(res["model_id"])
        resp = _call(complete, req)
        judge_model_ids.add(resp["model_id"])
        usage["input_tokens"] += resp["usage"]["input_tokens"]
        usage["output_tokens"] += resp["usage"]["output_tokens"]
        verdict = None if resp["stop_reason"] == "max_tokens" else parse_verdict(resp["text"])
        answer_sha256 = hashlib.sha256(res["answer"].encode("utf-8")).hexdigest()
        if verdict is None:
            unparsed += 1
            unparsed_ids.append(q["id"])
            per_question.append({"id": q["id"], "answerable": q["answerable"], "faithful": False, "parsed": False,
                                 "claims": 0, "supported": 0, "answer_sha256": answer_sha256, "unsupported": []})
            continue
        claims = verdict["claims"]
        n_supported = sum(1 for c in claims if c["supported"])
        total_claims += len(claims)
        total_supported += n_supported
        per_question.append({"id": q["id"], "answerable": q["answerable"], "faithful": n_supported == len(claims),
                             "parsed": True, "claims": len(claims), "supported": n_supported,
                             "answer_sha256": answer_sha256, "unsupported": [c["claim"] for c in claims if not c["supported"]]})

    n = len(per_question)
    faithful = sum(1 for p in per_question if p["faithful"])
    return {"prompt_version": JUDGE_PROMPT_VERSION, "judge_model_ids": sorted(judge_model_ids),
            "answer_model_ids": sorted(answer_model_ids), "judge_is_answer_model": bool(judge_model_ids & answer_model_ids),
            "questions_judged": n, "faithful_rate": faithful / n if n else 0.0,
            "claim_support": total_supported / total_claims if total_claims else 0.0,
            "unparsed": unparsed, "unparsed_ids": unparsed_ids, "per_question": per_question, "usage": usage}


def agreement(per_question: list[dict], labels: list[dict]) -> dict:
    """A label whose answer_sha256 no longer matches the judged answer is stale: it graded a
    different answer text (`answer run` regenerated it) and must never be scored. A label id absent
    from per_question is a usage error, not a stale label: raise so the caller exits 2. A duplicate
    label id is also a usage error: it would double-count one answer's agreement or disagreement."""
    if dups := sorted(i for i, n in Counter(l["id"] for l in labels).items() if n > 1):
        raise ValueError(f"duplicate ids in judge_labels: {dups}")
    by_id = {p["id"]: p for p in per_question}
    if unknown := sorted({l["id"] for l in labels} - set(by_id)):
        raise ValueError(f"judge_labels reference ids not in this judge run: {unknown}")

    stale = agree = judge_yes_human_no = judge_no_human_yes = 0
    for label in labels:
        p = by_id[label["id"]]
        if label["answer_sha256"] != p["answer_sha256"]:
            stale += 1
            continue
        if p["faithful"] == label["faithful"]:
            agree += 1
        elif p["faithful"] and not label["faithful"]:
            judge_yes_human_no += 1
        else:
            judge_no_human_yes += 1
    labelled = len(labels) - stale
    return {"labelled": labelled, "stale_labels": stale, "agree": agree,
            "agreement": agree / labelled if labelled else 0.0,
            "judge_yes_human_no": judge_yes_human_no, "judge_no_human_yes": judge_no_human_yes}
