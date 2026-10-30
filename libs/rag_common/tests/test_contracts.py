"""Example validation for the answer-stage contracts and acl_snapshot and stage_report: one valid record passes, each named negative fails,
and additionalProperties:false is enforced at every object level."""
import copy
import json
import re

import pytest
from jsonschema import ValidationError

from rag_common import check, contracts_dir

HIT = {"chunk_id": "1:0:0", "page_id": "1", "score": 0.5, "title": "T", "url": "https://x/1",
       "heading_path": ["T"], "text": "body"}
CITE = {"n": 1, "chunk_id": "1:0:0", "page_id": "1", "url": "https://x/1", "title": "T"}
TIMINGS = {"retrieve": 1, "llm": 2, "total": 3}
ANSWERED = {"schema_version": 1, "request_id": "q1", "answer": "Do X [1].", "refused": False, "citations": [CITE],
            "prompt_version": "answer.v1", "model_id": "eu.m", "timings_ms": TIMINGS}
REFUSED = {"schema_version": 1, "request_id": "q1", "answer": "No.", "refused": True, "refusal_reason": "weak_retrieval",
           "citations": [], "prompt_version": "answer.v1", "timings_ms": TIMINGS}
GOOD = {
    "search_request.v1": {"schema_version": 1, "user_ref": "local", "question": "q?", "top": 5},
    "search_response.v1": {"schema_version": 1, "request_id": "r", "mode": "hybrid+rerank", "hits": [HIT]},
    "llm_request.v1": {"schema_version": 1, "user_ref": "local", "purpose": "answer", "system": "s",
                       "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100, "temperature": 0},
    "llm_response.v1": {"schema_version": 1, "request_id": "r", "text": "ok", "model_id": "eu.m",
                        "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 2}, "latency_ms": 5},
    "answer_request.v1": {"schema_version": 1, "user_ref": "local", "question": "q?"},
    "answer_response.v1": ANSWERED,
    "answer_golden.v1": {"id": "a-1", "question": "How so?", "answerable": True, "expected_page_ids": ["1"],
                         "reference_answer": "Like so."},
    "judge_label.v1": {"id": "a-1", "answer_sha256": "a" * 64, "faithful": True},
    "correctness_label.v1": {"id": "a-1", "answer_sha256": "a" * 64, "verdict": "partial"},
    "error.v1": {"schema_version": 1, "code": "internal", "message": "boom"},
    "acl_snapshot.v1": {
        "schema_version": 1, "synced_at": "2030-01-01T12:00:00Z", "scope": {"space_ids": ["9"]},
        "spaces": {"9": {"type": "collaboration", "readers": [{"type": "user", "id": "test-owner"},
                                                             {"type": "access-class", "id": "ALL_LICENSED_USERS"}]}},
        "pages": {"1001": {"space_id": "9", "version": 3, "restrictions_hash": "h1", "read_levels": []},
                  "1002": {"space_id": "9", "version": 1, "restrictions_hash": "h2",
                           "read_levels": [[{"type": "user", "id": "test-owner"}, {"type": "group", "id": "grp-a"}]]}},
        "groups": {"grp-a": {"members": ["test-alice"]}}},
    "stage_report.v1": {
        "schema_version": 1, "stage": "ingest", "mode": "delta", "result": "ok",
        "started_at": "2030-01-01T12:00:00Z", "finished_at": "2030-01-01T12:00:05.123+00:00", "changed": True,
        "counts": {"pages_seen": 11, "deleted": 0}, "drift_pages": 1,
        "changed_pages": [{"page_id": "1001", "version": 4, "edited_at": "2030-01-01T11:59:00.000Z"}]},
}


def bad(name, mutate):
    rec = copy.deepcopy(GOOD[name])
    mutate(rec)
    with pytest.raises(ValidationError):
        check(rec, name)


@pytest.mark.parametrize("name", GOOD)
def test_valid_example_passes(name):
    check(GOOD[name], name)


@pytest.mark.parametrize("name", GOOD)
def test_extra_top_level_property_rejected(name):
    bad(name, lambda r: r.update(extra=1))


@pytest.mark.parametrize("name,path", [
    ("search_response.v1", ("hits", 0)), ("llm_request.v1", ("messages", 0)), ("llm_response.v1", ("usage",)),
    ("answer_response.v1", ("citations", 0)), ("answer_response.v1", ("timings_ms",)),
    ("acl_snapshot.v1", ("scope",)), ("acl_snapshot.v1", ("spaces", "9")), ("acl_snapshot.v1", ("spaces", "9", "readers", 0)),
    ("acl_snapshot.v1", ("pages", "1002")), ("acl_snapshot.v1", ("pages", "1002", "read_levels", 0, 0)),
    ("acl_snapshot.v1", ("groups", "grp-a")), ("stage_report.v1", ("changed_pages", 0))])
def test_extra_nested_property_rejected(name, path):
    def add(r):
        for p in path:
            r = r[p]
        r["extra"] = 1
    bad(name, add)


@pytest.mark.parametrize("name", ["search_request.v1", "llm_request.v1", "answer_request.v1"])
@pytest.mark.parametrize("ref", ["a@b.com", "", "x" * 65, "a b"])
def test_user_ref_rejects_emails_and_junk(name, ref):
    bad(name, lambda r: r.update(user_ref=ref))


@pytest.mark.parametrize("name", ["search_request.v1", "llm_request.v1", "answer_request.v1"])
def test_request_id_optional_but_patterned(name):
    rec = {**GOOD[name], "request_id": "abc_1-2"}
    check(rec, name)
    bad(name, lambda r: r.update(request_id="a/b"))


def test_schema_version_must_be_1():
    bad("error.v1", lambda r: r.update(schema_version=2))


def test_search_request_bounds():
    bad("search_request.v1", lambda r: r.update(top=0))
    bad("search_request.v1", lambda r: r.update(top=21))
    bad("search_request.v1", lambda r: r.update(question=""))
    bad("search_request.v1", lambda r: r.update(question="x" * 2001))


def test_search_hit_rules():
    bad("search_response.v1", lambda r: r["hits"][0].update(url=""))
    bad("search_response.v1", lambda r: r["hits"][0].update(title=""))
    bad("search_response.v1", lambda r: r["hits"][0].update(text=""))
    bad("search_response.v1", lambda r: r["hits"][0].update(heading_path=[]))
    bad("search_response.v1", lambda r: r["hits"][0].update(page_id="abc"))
    bad("search_response.v1", lambda r: r.update(mode="magic"))
    check({**GOOD["search_response.v1"], "hits": []}, "search_response.v1")  # no hits is a valid answer


def test_llm_request_rules():
    bad("llm_request.v1", lambda r: r.update(purpose="chat"))
    bad("llm_request.v1", lambda r: r.update(messages=[]))
    bad("llm_request.v1", lambda r: r["messages"][0].update(role="system"))
    bad("llm_request.v1", lambda r: r["messages"][0].update(content=""))
    bad("llm_request.v1", lambda r: r.update(max_tokens=4097))
    bad("llm_request.v1", lambda r: r.update(temperature=1.5))
    bad("llm_request.v1", lambda r: r.update(model="x"))  # no model field: llm maps purpose to a model


def test_llm_response_rules():
    bad("llm_response.v1", lambda r: r.update(stop_reason="weird"))
    bad("llm_response.v1", lambda r: r["usage"].update(input_tokens=-1))
    bad("llm_response.v1", lambda r: r.update(latency_ms=-1))


def test_answer_response_refusal_rules():
    check(REFUSED, "answer_response.v1")
    bad("answer_response.v1", lambda r: r.update(citations=[]))                       # answered, no citations
    bad("answer_response.v1", lambda r: r.update(refusal_reason="weak_retrieval"))    # answered with a reason
    rec = {k: v for k, v in REFUSED.items() if k != "refusal_reason"}
    with pytest.raises(ValidationError):
        check(rec, "answer_response.v1")                                               # refused, no reason
    with pytest.raises(ValidationError):
        check({**REFUSED, "citations": [CITE]}, "answer_response.v1")                  # refused but cites
    with pytest.raises(ValidationError):
        check({**REFUSED, "refusal_reason": "because"}, "answer_response.v1")
    bad("answer_response.v1", lambda r: r["citations"][0].update(n=0))


def test_correctness_label_rules():
    bad("correctness_label.v1", lambda r: r.update(verdict="maybe"))
    bad("correctness_label.v1", lambda r: r.update(answer_sha256="a" * 63))
    bad("correctness_label.v1", lambda r: r.pop("verdict"))
    check({**GOOD["correctness_label.v1"], "notes": "n"}, "correctness_label.v1")


def test_answer_golden_rules():
    unans = {"id": "u1", "question": "What is X?", "answerable": False, "expected_page_ids": []}
    check(unans, "answer_golden.v1")
    with pytest.raises(ValidationError):
        check({**unans, "answerable": True}, "answer_golden.v1")  # answerable, no pages, no reference
    bad("answer_golden.v1", lambda r: r.update(expected_page_ids=[]))
    bad("answer_golden.v1", lambda r: r.pop("reference_answer"))
    with pytest.raises(ValidationError):
        check({**unans, "reference_answer": "x"}, "answer_golden.v1")
    with pytest.raises(ValidationError):
        check({**unans, "expected_page_ids": ["1"]}, "answer_golden.v1")
    bad("answer_golden.v1", lambda r: r.update(expected_page_ids=["1", "1"]))
    bad("answer_golden.v1", lambda r: r.update(question="hi"))


def test_error_codes():
    bad("error.v1", lambda r: r.update(code="nope"))
    bad("error.v1", lambda r: r.update(message=""))
    check({**GOOD["error.v1"], "request_id": "r1"}, "error.v1")


@pytest.mark.parametrize("name", ["search_request.v1", "llm_request.v1", "answer_request.v1"])
def test_trailing_newline_rejected(name):
    bad(name, lambda r: r.update(request_id="abc\n"))
    bad(name, lambda r: r.update(user_ref="local\n"))


def test_trailing_newline_rejected_elsewhere():
    bad("error.v1", lambda r: r.update(request_id="abc\n"))
    bad("search_response.v1", lambda r: r["hits"][0].update(page_id="1\n"))
    bad("answer_golden.v1", lambda r: r.update(id="a\n"))


def test_answered_requires_model_id():
    bad("answer_response.v1", lambda r: r.pop("model_id"))
    check({k: v for k, v in REFUSED.items() if k != "model_id"}, "answer_response.v1")  # refused may omit it


def test_golden_id_max_64():
    check({**GOOD["answer_golden.v1"], "id": "a" * 64}, "answer_golden.v1")
    bad("answer_golden.v1", lambda r: r.update(id="a" * 65))


# Older contracts: `$` in a pattern accepts one trailing newline under Python re, so they end in (?![\s\S]).
SHA = "a" * 64
OLD = ("raw_page.v1", "parsed_page.v1", "chunk.v1", "raw_attachment.v1", "extracted_attachment.v1",
       "extracted_attachment.v2", "golden.v1", "retrieval_result.v1")


def _patterns(schema, path=""):
    """Yield (json path, pattern) for every `pattern` string in a schema."""
    if isinstance(schema, dict):
        if isinstance(schema.get("pattern"), str):
            yield path, schema["pattern"]
        for k, v in schema.items():
            yield from _patterns(v, f"{path}/{k}")
    elif isinstance(schema, list):
        for i, v in enumerate(schema):
            yield from _patterns(v, f"{path}/{i}")


def _sample(pattern):
    if "att" in pattern:
        return "att1"
    return SHA if "{64}" in pattern else ("a-1" if "A-Za-z" in pattern else "123")


@pytest.mark.parametrize("name", OLD)
def test_older_patterns_reject_trailing_newline(name):
    """Every pattern in the older contracts: the plain value matches, the same value plus \\n does not."""
    schema = json.loads((contracts_dir() / f"{name}.schema.json").read_text())
    pats = list(_patterns(schema))
    assert pats
    for path, p in pats:
        v = _sample(p)
        assert re.search(p, v), (name, path, p)
        assert not re.search(p, v + "\n"), (name, path, p)


def test_no_contract_pattern_ends_in_dollar():
    """Guard for every contract file, present and future: a trailing `$` lets a final newline through."""
    bad_ones = [f"{f.name}{path}: {p}" for f in sorted(contracts_dir().glob("*.schema.json"))
                for path, p in _patterns(json.loads(f.read_text()))
                if re.search(r"(?<!\\)\$$", p)]
    assert not bad_ones, "pattern ends in $ (use (?![\\s\\S])): " + "; ".join(bad_ones)


@pytest.mark.parametrize("name", ["acl_snapshot.v1", "stage_report.v1"])
def test_new_contracts_follow_conventions(name):
    schema = json.loads((contracts_dir() / f"{name}.schema.json").read_text())
    assert "version=1" in schema["description"]
    assert schema["properties"]["schema_version"] == {"const": 1} and "schema_version" in schema["required"]
    bad(name, lambda r: r.pop("schema_version"))
    bad(name, lambda r: r.update(schema_version=2))

    def objects(s):
        if isinstance(s, dict):
            if s.get("type") == "object":
                yield s
            for v in s.values():
                yield from objects(v)
        elif isinstance(s, list):
            for v in s:
                yield from objects(v)
    found = list(objects(schema))
    assert found and all(o.get("additionalProperties") is False for o in found)


def test_acl_snapshot_negatives():
    n = "acl_snapshot.v1"
    bad(n, lambda r: r.pop("groups"))  # required even when empty
    check({**GOOD[n], "groups": {}}, n)
    bad(n, lambda r: r["pages"]["1001"].update(title="A title"))  # title-like field
    bad(n, lambda r: r.update(source_account_ref="hmac:abc"))
    bad(n, lambda r: r["pages"]["1001"].update(read_levels=[[{"type": "user", "id": "a@b.com"}]]))  # email-shaped
    bad(n, lambda r: r["spaces"]["9"]["readers"].append({"type": "user", "id": "a b"}))
    bad(n, lambda r: r["groups"]["grp-a"]["members"].append("a@b.com"))
    bad(n, lambda r: r["groups"].update({"g@x": {"members": []}}))
    bad(n, lambda r: r["pages"].update({"abc": r["pages"]["1001"]}))  # page key must be digits
    bad(n, lambda r: r["pages"].update({"12\n": r["pages"]["1001"]}))
    bad(n, lambda r: r["pages"]["1001"].update(space_id="9\n"))
    bad(n, lambda r: r["pages"]["1001"].update(version=0))
    bad(n, lambda r: r["pages"]["1001"].pop("restrictions_hash"))
    bad(n, lambda r: r["pages"]["1002"]["read_levels"][0][0].update(type="access-class"))  # levels: user or group only
    bad(n, lambda r: r["pages"]["1002"].update(read_levels=[[]]))
    bad(n, lambda r: r.update(synced_at="2030-01-01T12:00:00"))  # no timezone
    bad(n, lambda r: r.update(synced_at="2030-01-01T12:00:00Z\n"))
    bad(n, lambda r: r["scope"].pop("space_ids"))


def test_stage_report_negatives():
    n = "stage_report.v1"
    for result in ("ok", "failed", "auth_failed", "rate_limited", "db_unavailable", "mass_delete_refused"):
        check({**GOOD[n], "result": result}, n)
    bad(n, lambda r: r.update(result="partial"))
    bad(n, lambda r: r.update(stage="refresh"))
    bad(n, lambda r: r.update(mode="everything"))
    bad(n, lambda r: r["counts"].update({"Bad Key": 1}))
    bad(n, lambda r: r["counts"].update(pages_seen=-1))
    bad(n, lambda r: r["counts"].update(title="A title"))  # counts are integers
    bad(n, lambda r: r["changed_pages"][0].update(title="A title"))
    bad(n, lambda r: r["changed_pages"][0].pop("edited_at"))
    bad(n, lambda r: r["changed_pages"][0].update(page_id="1001\n"))
    bad(n, lambda r: r.update(changed="yes"))
    bad(n, lambda r: r.pop("started_at"))


def test_stage_report_description_carries_exit_code_table():
    d = json.loads((contracts_dir() / "stage_report.v1.schema.json").read_text())["description"]
    for line in ("0 = ok", "1 = failed", "2 = usage or config error", "3 = auth_failed"):
        assert line in d
