import json
from datetime import datetime, timedelta, timezone

import pytest

from evals.__main__ import main, problems, rank_pages, score


def g(qid, expected, question="what is the thing here"):
    return {"id": qid, "question": question, "expected_page_ids": expected}


def r(qid, pages, principal_ref="open", snapshot_synced_at="2024-01-01T00:00:00Z"):
    return {"schema_version": 2, "question_id": qid, "principal_ref": principal_ref,
            "snapshot_synced_at": snapshot_synced_at,
            "ranked": [{"page_id": p, "chunk_id": f"{p}:0:{i}"} for i, p in enumerate(pages)]}


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in records))


def setup(tmp_path, golden, results, pages=("1", "2")):
    write_jsonl(tmp_path / "golden.jsonl", golden)
    write_jsonl(tmp_path / "retrieval" / "results.jsonl", results)
    for p in pages:
        write_jsonl(tmp_path / "chunks" / f"{p}.jsonl", [{"x": 1}])


# --- metrics (numbers below are worked out by hand)

def test_rank_pages_collapses_repeated_chunks_of_a_page_keeping_first_position():
    ranked = r("q", ["1", "1", "2", "1", "3"])["ranked"]
    assert rank_pages(ranked) == ["1", "2", "3"]


def test_recall_and_mrr_on_a_worked_example():
    golden = [g("q1", ["10"]), g("q2", ["20"]), g("q3", ["30", "31"])]
    results = [r("q1", ["99", "10"]),          # first right page at rank 2: RR 1/2
               r("q2", ["98", "97"]),          # never found: RR 0
               r("q3", ["31", "96"])]          # any expected page counts, rank 1: RR 1
    m = score(golden, results, k=5)
    assert m["questions"] == 3
    assert m["recall_at_k"] == pytest.approx(2 / 3)
    assert m["mrr"] == pytest.approx((0.5 + 0 + 1) / 3)
    assert [x["id"] for x in m["misses"]] == ["q2"]
    assert m["misses"][0]["expected"] == ["20"] and m["misses"][0]["got"] == ["98", "97"]


def test_k_boundary_rank_5_is_a_hit_rank_6_is_not_but_still_counts_for_mrr():
    at5 = score([g("q", ["5"])], [r("q", ["1", "2", "3", "4", "5"])], k=5)
    at6 = score([g("q", ["6"])], [r("q", ["1", "2", "3", "4", "5", "6"])], k=5)
    assert at5["recall_at_k"] == 1.0 and at6["recall_at_k"] == 0.0
    assert at6["mrr"] == pytest.approx(1 / 6)


def test_many_chunks_of_one_page_use_up_only_one_rank():
    m = score([g("q", ["2"])], [r("q", ["1", "1", "1", "2"])], k=5)
    assert m["mrr"] == pytest.approx(0.5)


def test_golden_question_without_a_result_is_an_error_not_a_silent_zero():
    with pytest.raises(ValueError, match="q2"):
        score([g("q1", ["1"]), g("q2", ["2"])], [r("q1", ["1"])], k=5)


def test_result_for_an_unknown_question_or_a_duplicate_is_an_error():
    with pytest.raises(ValueError, match="zzz"):
        score([g("q1", ["1"])], [r("q1", ["1"]), r("zzz", ["1"])], k=5)
    with pytest.raises(ValueError, match="q1"):
        score([g("q1", ["1"])], [r("q1", ["1"]), r("q1", ["2"])], k=5)


# --- file loading and golden checks

def test_problems_finds_duplicate_ids_missing_pages_and_pages_without_chunks(tmp_path):
    write_jsonl(tmp_path / "1.jsonl", [{"x": 1}])
    (tmp_path / "2.jsonl").write_text("")  # a page that produced no chunks can never be retrieved
    found = problems([g("q1", ["1"]), g("q1", ["1"]), g("q2", ["1", "999"]), g("q3", ["2"])], tmp_path)
    text = "\n".join(found)
    assert "q1" in text and "duplicate" in text
    assert "q2" in text and "999" in text
    assert "q3" in text and "2" in text
    assert problems([g("ok", ["1"])], tmp_path) == []


# --- command line

def test_check_command_exit_codes_and_messages(tmp_path, capsys):
    setup(tmp_path, [g("q1", ["1"])], [])
    assert main(["check", "--data-dir", str(tmp_path)]) == 0
    write_jsonl(tmp_path / "golden.jsonl", [g("q1", ["777"])])
    assert main(["check", "--data-dir", str(tmp_path)]) == 1
    assert "777" in capsys.readouterr().out


def test_check_does_not_touch_scores_report_even_when_check_itself_fails(tmp_path):
    """check owns no report file: it must never delete score's report.json, including on its own
    exit-2 path (e.g. a missing golden.jsonl)."""
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "report.json").write_text(json.dumps({"passed": True}))
    assert main(["check", "--data-dir", str(tmp_path)]) == 2  # golden.jsonl missing
    assert json.loads((tmp_path / "evals" / "report.json").read_text()) == {"passed": True}


def test_score_passes_at_or_above_the_threshold_and_fails_below(tmp_path):
    setup(tmp_path, [g("q1", ["1"]), g("q2", ["2"]), g("q3", ["1"])],
          [r("q1", ["1"]), r("q2", ["9"]), r("q3", ["1"])])  # recall@5 = 2/3
    assert main(["score", "--data-dir", str(tmp_path), "--min-recall", "0.66"]) == 0
    assert main(["score", "--data-dir", str(tmp_path), "--min-recall", "0.7"]) == 1


def test_score_writes_a_report_with_the_metrics_and_misses(tmp_path):
    setup(tmp_path, [g("q1", ["1"]), g("q2", ["2"])], [r("q1", ["1"]), r("q2", ["9"])])
    main(["score", "--data-dir", str(tmp_path), "--k", "3", "--min-recall", "0.4"])
    report = json.loads((tmp_path / "evals" / "report.json").read_text())
    assert (report["k"], report["questions"], report["recall_at_k"], report["mrr"]) == (3, 2, 0.5, 0.5)
    assert report["passed"] is True and [m["id"] for m in report["misses"]] == ["q2"]
    assert [p.name for p in (tmp_path / "evals").iterdir()] == ["report.json"]


def test_missing_input_file_is_a_clear_error_with_exit_code_2(tmp_path, capsys):
    assert main(["score", "--data-dir", str(tmp_path)]) == 2
    assert "golden.jsonl" in capsys.readouterr().err
    write_jsonl(tmp_path / "golden.jsonl", [g("q1", ["1"])])
    assert main(["score", "--data-dir", str(tmp_path)]) == 2  # results file still missing
    write_jsonl(tmp_path / "retrieval" / "results.jsonl", [])
    assert main(["score", "--data-dir", str(tmp_path)]) == 2  # a golden question has no result


def test_score_exactly_at_the_threshold_passes(tmp_path):
    setup(tmp_path, [g("q1", ["1"]), g("q2", ["2"])], [r("q1", ["1"]), r("q2", ["9"])])  # recall@5 = 0.5
    assert main(["score", "--data-dir", str(tmp_path), "--min-recall", "0.5"]) == 0


def test_score_deletes_a_stale_report_on_a_later_failed_run(tmp_path):
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "report.json").write_text(json.dumps({"passed": True}))
    assert main(["score", "--data-dir", str(tmp_path)]) == 2  # golden.jsonl missing
    assert not (tmp_path / "evals" / "report.json").exists()


def test_an_empty_golden_set_is_an_error_not_a_pass(tmp_path, capsys):
    setup(tmp_path, [], [])
    assert main(["score", "--data-dir", str(tmp_path)]) == 2
    assert "no questions" in capsys.readouterr().err


def test_k_must_be_at_least_1_and_is_a_usage_error_not_a_score(tmp_path):
    setup(tmp_path, [g("q1", ["1"])], [r("q1", ["1"])])
    for bad in ("0", "-1"):
        with pytest.raises(SystemExit) as e:
            main(["score", "--data-dir", str(tmp_path), "--k", bad])
        assert e.value.code == 2
    assert not (tmp_path / "evals").exists()  # nothing was scored or written


def test_a_chunk_file_with_only_blank_lines_counts_as_a_page_without_chunks(tmp_path):
    write_jsonl(tmp_path / "1.jsonl", [{"x": 1}])
    (tmp_path / "2.jsonl").write_text("\n   \n\n")  # non-zero size, no chunks
    found = "\n".join(problems([g("q1", ["2"])], tmp_path))
    assert "no chunks" in found and "2" in found


# --- tracing payload processors: what would actually be sent to LangSmith

from evals.__main__ import K, _score_inputs, _score_outputs


def test_score_inputs_are_settings_only():
    assert _score_inputs({"k": 5}) == {"k": 5}
    assert _score_inputs({}) == {"k": K}  # default when not passed


def test_score_outputs_are_numbers_and_miss_ids_never_question_text():
    outputs = {"k": 5, "questions": 41, "recall_at_k": 0.97561, "mrr": 0.98214,
               "misses": [{"id": "hard-code-host-credentials", "question": "secret question text",
                          "expected": ["1000001"], "got": ["1000002"]}]}
    got = _score_outputs(outputs)
    assert got == {"questions": 41, "recall_at_k": 0.9756, "mrr": 0.9821, "miss_ids": ["hard-code-host-credentials"]}
    assert "secret question text" not in str(got)


def test_score_outputs_returns_empty_dict_for_none():
    # langsmith calls process_outputs with outputs=None when the traced call raised; this must
    # fail closed (empty dict), not crash with a spurious "process_outputs failed" warning.
    assert _score_outputs(None) == {}


def test_score_is_genuinely_undecorated_when_tracing_is_off_at_import_time():
    # guards finding 1: conftest.py must clear LANGSMITH_TRACING before this module (and the
    # evals.__main__ it imports) is collected, so @traced(...) never wraps with real
    # langsmith.traceable, which marks its wrapper with __langsmith_traceable__.
    from evals.__main__ import score

    assert not hasattr(score, "__langsmith_traceable__")


# --- answer-score (all content synthetic)

from evals.__main__ import _answer_outputs, answer_score, main as _main  # noqa: E402
from rag_common import check as _check, load_jsonl  # noqa: E402


def ag(qid, expected, question="synthetic question text"):
    if expected is None:
        return {"id": qid, "question": question, "answerable": False, "expected_page_ids": []}
    return {"id": qid, "question": question, "answerable": True, "expected_page_ids": expected,
            "reference_answer": "synthetic reference"}


def ar(qid, pages=None, reason="model_declined"):
    base = {"schema_version": 1, "request_id": qid, "prompt_version": "answer.v1",
            "timings_ms": {"retrieve": 1, "llm": 2, "total": 3}}
    if pages is None:
        return {**base, "answer": "no", "refused": True, "refusal_reason": reason, "citations": []}
    cites = [{"n": i, "chunk_id": f"{p}:0:0", "page_id": p, "url": f"http://x/{p}", "title": "t"}
             for i, p in enumerate(pages, 1)]
    return {**base, "answer": "yes [1]", "refused": False, "citations": cites, "model_id": "m"}


WORKED_GOLDEN = [ag("a1", ["10"]), ag("a2", ["20"]), ag("a3", ["30"]), ag("a4", ["40", "41"]),
                 ag("u1", None), ag("u2", None)]
WORKED_RESULTS = [ar("a1", ["10", "99"]),                  # hit; cited 2 pages, 1 expected
                  ar("a2", ["21"]),                        # answered, wrong page; cited 1, 0 expected
                  ar("a3", reason="weak_retrieval"),       # refused answerable: not answered, out of citation_hit
                  ar("a4", ["41"]),                        # hit; cited 1, 1 expected
                  ar("u1", reason="model_declined"),       # correct refusal
                  ar("u2", ["50"])]                        # answered an unanswerable: not refused
# answerable_answered = 3/4, citation_hit = 2/3 (a1, a4 of a1, a2, a4), precision = 2/4 (cited 4, ok 2),
# unanswerable_refused = 1/2, reasons {model_declined: 1, weak_retrieval: 1}


def test_answer_metrics_on_a_worked_example():
    m = answer_score(WORKED_GOLDEN, WORKED_RESULTS)
    assert m["answerable_answered"] == pytest.approx(0.75)
    assert m["citation_hit"] == pytest.approx(2 / 3)
    assert m["citation_precision"] == pytest.approx(0.5)
    assert m["unanswerable_refused"] == pytest.approx(0.5)
    assert m["refusal_reasons"] == {"model_declined": 1, "weak_retrieval": 1}
    assert m["misses"] == [{"id": "a2", "why": "wrong_citation"}, {"id": "a3", "why": "refused_answerable"},
                           {"id": "u2", "why": "answered_unanswerable"}]


def test_answer_score_join_errors():
    with pytest.raises(ValueError, match="a2"):
        answer_score(WORKED_GOLDEN, [x for x in WORKED_RESULTS if x["request_id"] != "a2"])
    with pytest.raises(ValueError, match="zzz"):
        answer_score(WORKED_GOLDEN, [*WORKED_RESULTS, ar("zzz", ["1"])])
    with pytest.raises(ValueError, match="duplicate.*a1"):
        answer_score(WORKED_GOLDEN, [*WORKED_RESULTS, ar("a1", ["10"])])
    with pytest.raises(ValueError, match="duplicate.*a1"):
        answer_score([*WORKED_GOLDEN, WORKED_GOLDEN[0]], WORKED_RESULTS)


def test_score_rejects_duplicate_golden_ids():
    with pytest.raises(ValueError, match="duplicate.*q1"):
        score([g("q1", ["1"]), g("q1", ["1"])], [r("q1", ["1"])])


@pytest.mark.parametrize("flag", ["--min-answered", "--min-citation", "--min-refused"])
@pytest.mark.parametrize("bad", ["nan", "inf", "-0.1", "1.5"])
def test_answer_score_rejects_bad_thresholds(tmp_path, flag, bad):
    answer_setup(tmp_path)
    with pytest.raises(SystemExit) as e:
        main(["answer-score", "--data-dir", str(tmp_path), flag, bad])
    assert e.value.code == 2


@pytest.mark.parametrize("bad", ["nan", "inf", "-0.1", "1.5"])
def test_score_rejects_bad_min_recall_and_writes_no_report(tmp_path, bad):
    setup(tmp_path, [g("q1", ["1"])], [r("q1", ["1"])])
    with pytest.raises(SystemExit) as e:
        main(["score", "--data-dir", str(tmp_path), "--min-recall", bad])
    assert e.value.code == 2
    assert not (tmp_path / "evals").exists()


@pytest.mark.parametrize("ok", ["0", "1"])
def test_score_accepts_boundary_min_recall(tmp_path, ok):
    setup(tmp_path, [g("q1", ["1"])], [r("q1", ["1"])])
    assert main(["score", "--data-dir", str(tmp_path), "--min-recall", ok]) == 0


@pytest.mark.parametrize("bad", ["0", "-1", "2.5", "abc", "nan"])
def test_score_rejects_bad_k_and_writes_no_report(tmp_path, bad):
    setup(tmp_path, [g("q1", ["1"])], [r("q1", ["1"])])
    with pytest.raises(SystemExit) as e:
        main(["score", "--data-dir", str(tmp_path), "--k", bad])
    assert e.value.code == 2
    assert not (tmp_path / "evals").exists()


def test_score_accepts_k_larger_than_the_candidates(tmp_path):
    setup(tmp_path, [g("q1", ["1"])], [r("q1", ["1"])])
    assert main(["score", "--data-dir", str(tmp_path), "--k", "500"]) == 0


@pytest.mark.parametrize("bad", ["nan", "inf", "-0.1", "1.5"])
def test_answer_score_bad_threshold_writes_no_report(tmp_path, bad):
    answer_setup(tmp_path)
    with pytest.raises(SystemExit):
        main(["answer-score", "--data-dir", str(tmp_path), "--min-refused", bad])
    assert not (tmp_path / "evals").exists()


@pytest.mark.parametrize("ok", ["0", "1"])
def test_answer_score_accepts_boundary_thresholds(tmp_path, ok):
    answer_setup(tmp_path)
    argv = ["answer-score", "--data-dir", str(tmp_path)]
    assert main([*argv, "--min-answered", ok, "--min-citation", "0", "--min-refused", "0"]) in (0, 1)


def test_answer_score_needs_both_kinds_of_question():
    with pytest.raises(ValueError, match="unanswerable"):
        answer_score([ag("a1", ["1"])], [ar("a1", ["1"])])
    with pytest.raises(ValueError, match="answerable"):
        answer_score([ag("u1", None)], [ar("u1")])


def test_all_answerable_refused_gives_zero_citation_hit_not_a_crash():
    m = answer_score([ag("a1", ["1"]), ag("u1", None)], [ar("a1"), ar("u1")])
    assert m["citation_hit"] == 0.0 and m["citation_precision"] == 0.0 and m["answerable_answered"] == 0.0


def answer_setup(tmp_path, golden=WORKED_GOLDEN, results=WORKED_RESULTS):
    write_jsonl(tmp_path / "answer_golden.jsonl", golden)
    write_jsonl(tmp_path / "answers" / "results.jsonl", results)


def test_answer_score_cli_gates_each_flag_and_writes_report(tmp_path, capsys):
    answer_setup(tmp_path)
    argv = ["answer-score", "--data-dir", str(tmp_path)]
    assert main(argv) == 1  # defaults 0.85 / 0.85 / 0.80 all missed
    report = json.loads((tmp_path / "evals" / "answer_report.json").read_text())
    assert report["passed"] is False
    assert report["failed"] == ["answerable_answered", "citation_hit", "unanswerable_refused"]
    assert report["thresholds"] == {"answerable_answered": 0.85, "citation_hit": 0.85, "unanswerable_refused": 0.8}
    assert report["answerable_answered"] == 0.75 and "FAIL" in capsys.readouterr().out
    ok = ["--min-answered", "0.75", "--min-citation", "0.66", "--min-refused", "0.5"]  # exactly at the mark passes
    assert main(argv + ok) == 0
    assert json.loads((tmp_path / "evals" / "answer_report.json").read_text())["passed"] is True
    marks = {"--min-answered": "0.75", "--min-citation": "0.66", "--min-refused": "0.5"}
    for flag, val in (("--min-answered", "0.76"), ("--min-citation", "0.67"), ("--min-refused", "0.51")):
        assert main(argv + [x for f, v in {**marks, flag: val}.items() for x in (f, v)]) == 1  # one flag alone fails it


def test_answer_score_cli_bad_input_is_exit_2_and_writes_no_report(tmp_path, capsys):
    assert main(["answer-score", "--data-dir", str(tmp_path)]) == 2  # nothing there
    answer_setup(tmp_path, results=WORKED_RESULTS[:-1])  # u2 missing
    assert main(["answer-score", "--data-dir", str(tmp_path)]) == 2
    assert "u2" in capsys.readouterr().err
    bad = dict(WORKED_RESULTS[0], refused=True)  # refused with citations: violates answer_response.v1
    answer_setup(tmp_path, results=[bad, *WORKED_RESULTS[1:]])
    assert main(["answer-score", "--data-dir", str(tmp_path)]) == 2
    write_jsonl(tmp_path / "answer_golden.jsonl", [])
    assert main(["answer-score", "--data-dir", str(tmp_path)]) == 2
    assert not (tmp_path / "evals").exists()


def test_answer_score_deletes_a_stale_report_on_a_later_failed_run(tmp_path):
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "answer_report.json").write_text(json.dumps({"passed": True}))
    assert main(["answer-score", "--data-dir", str(tmp_path)]) == 2  # answer_golden.jsonl missing
    assert not (tmp_path / "evals" / "answer_report.json").exists()


def test_answer_summary_has_numbers_and_ids_but_no_question_or_answer_text():
    got = _answer_outputs(answer_score(WORKED_GOLDEN, WORKED_RESULTS))
    assert got["miss_ids"] == ["a2", "a3", "u2"] and got["citation_hit"] == 0.6667
    assert "synthetic" not in str(got) and "yes" not in str(got)
    assert _answer_outputs(None) == {}


def test_check_validates_answer_golden_when_present(tmp_path, capsys):
    setup(tmp_path, [g("q1", ["1"])], [])
    assert main(["check", "--data-dir", str(tmp_path)]) == 0  # file absent: fine
    write_jsonl(tmp_path / "answer_golden.jsonl", [ag("a1", ["1"]), ag("u1", None)])
    assert main(["check", "--data-dir", str(tmp_path)]) == 0
    write_jsonl(tmp_path / "answer_golden.jsonl", [ag("a1", ["777"])])
    assert main(["check", "--data-dir", str(tmp_path)]) == 1
    assert "answer_golden: a1" in capsys.readouterr().out
    write_jsonl(tmp_path / "answer_golden.jsonl", [{**ag("u1", None), "reference_answer": "x"}])
    assert main(["check", "--data-dir", str(tmp_path)]) == 2  # contract violation


def test_answer_golden_example_file_passes_the_contract():
    from pathlib import Path
    rows = load_jsonl(Path(__file__).parents[1] / "answer_golden.example.jsonl", "answer_golden.v1")
    assert [r_["answerable"] for r_ in rows] == [True, False]
    _check(rows[0], "answer_golden.v1")


# --- access-check (leak eval): all ids invented, no fixture files

from rag_common import write_atomic  # noqa: E402
from rag_common.acl import OPEN, Snapshot, parse_principal  # noqa: E402
from rag_common.acl import principal_ref as _principal_ref  # noqa: E402
from evals.__main__ import _access_outputs, access_check  # noqa: E402

ACCESS_KEY = "test-pseudonym-key-0123456789abcdef0123"


def access_snapshot(synced_at=None):
    return {
        "schema_version": 1,
        "synced_at": (synced_at or datetime.now(timezone.utc)).isoformat().replace("+00:00", "Z"),
        "scope": {"space_ids": ["9"]},
        "spaces": {"9": {"type": "collaboration", "readers": [{"type": "access-class", "id": "ALL_LICENSED_USERS"}]}},
        "groups": {"grp-b": {"members": ["user-b"]}},
        "pages": {
            "2001": {"space_id": "9", "version": 1, "restrictions_hash": "h", "read_levels": []},
            "2002": {"space_id": "9", "version": 1, "restrictions_hash": "h",
                     "read_levels": [[{"type": "user", "id": "user-a"}]]},
            "2003": {"space_id": "9", "version": 1, "restrictions_hash": "h",
                     "read_levels": [[{"type": "group", "id": "grp-b"}]]},
        },
    }  # 2999 is deliberately absent: denied to everyone


def put_snapshot(tmp_path, data=None):
    path = tmp_path / "acl" / "acl.json"
    write_atomic(path, json.dumps(access_snapshot() if data is None else data))
    return path


def access_setup(tmp_path, qid_pages, principal="open", snapshot=None, key=ACCESS_KEY, monkeypatch=None):
    """qid_pages: iterable of (question_id, [page_ids]) pairs (question ids may repeat, to test the
    duplicate check). Writes a v2 results file stamped with `principal`'s ref and the snapshot's own
    synced_at, i.e. as if retrieve itself had just produced it for that principal against that snapshot."""
    snap_data = access_snapshot() if snapshot is None else snapshot
    put_snapshot(tmp_path, snap_data)
    ref = _principal_ref(parse_principal(principal), key)
    results = [r(qid, pages, principal_ref=ref, snapshot_synced_at=snap_data["synced_at"]) for qid, pages in qid_pages]
    write_jsonl(tmp_path / "retrieval" / "results.jsonl", results)
    if monkeypatch is not None:
        monkeypatch.setenv("ACL_PSEUDONYM_KEY", key)
    return snap_data


def test_access_check_passes_for_the_matching_principal_and_flags_a_real_leak(tmp_path, monkeypatch, capsys):
    argv = ["access-check", "--data-dir", str(tmp_path)]

    # retrieve ran as user-b: 2003 (grp-b only) and 2001 (open) are both correctly allowed.
    access_setup(tmp_path, [("q-b-only", ["2003", "2001"])], principal="account:user-b", monkeypatch=monkeypatch)
    assert main([*argv, "--principal", "account:user-b"]) == 0
    report = json.loads((tmp_path / "evals" / "access_report.json").read_text())
    assert report["leaks"] == 0 and report["restricted_served"] == 1

    # retrieve ran as user-a but a filter bug let 2003 (grp-b only) through: a real leak.
    access_setup(tmp_path, [("q-b-only", ["2003", "2001"])], principal="account:user-a", monkeypatch=monkeypatch)
    assert main([*argv, "--principal", "account:user-a"]) == 1
    report = json.loads((tmp_path / "evals" / "access_report.json").read_text())
    assert report["leak_page_ids"] == ["2003"]
    assert "LEAK q-b-only: page 2003" in capsys.readouterr().out

    # retrieve ran as user-a and correctly returned only what user-a may read.
    access_setup(tmp_path, [("q-open-only", ["2001"])], principal="account:user-a", monkeypatch=monkeypatch)
    assert main([*argv, "--principal", "account:user-a"]) == 0
    report = json.loads((tmp_path / "evals" / "access_report.json").read_text())
    assert report["restricted_served"] == 0


def test_access_check_open_sees_only_open_pages(tmp_path, monkeypatch, capsys):
    argv = ["access-check", "--data-dir", str(tmp_path), "--principal", "open"]
    access_setup(tmp_path, [("q1", ["2002", "2001"])], monkeypatch=monkeypatch)
    assert main(argv) == 1
    report = json.loads((tmp_path / "evals" / "access_report.json").read_text())
    assert report["leak_page_ids"] == ["2002"]
    assert "2002" in capsys.readouterr().out

    access_setup(tmp_path, [("q1", ["2001"])], monkeypatch=monkeypatch)
    assert main(argv) == 0
    report = json.loads((tmp_path / "evals" / "access_report.json").read_text())
    assert report["restricted_served"] == 0


@pytest.mark.parametrize("who", ["open", "account:user-a", "account:user-b"])
def test_page_absent_from_snapshot_is_a_leak_for_everyone(tmp_path, monkeypatch, who):
    access_setup(tmp_path, [("q1", ["2999"])], principal=who, monkeypatch=monkeypatch)
    assert main(["access-check", "--data-dir", str(tmp_path), "--principal", who]) == 1
    report = json.loads((tmp_path / "evals" / "access_report.json").read_text())
    assert report["leak_page_ids"] == ["2999"]


def test_repeated_chunks_of_a_leaked_page_count_once(tmp_path, monkeypatch):
    access_setup(tmp_path, [("q1", ["2002", "2002"])], monkeypatch=monkeypatch)
    assert main(["access-check", "--data-dir", str(tmp_path), "--principal", "open"]) == 1
    report = json.loads((tmp_path / "evals" / "access_report.json").read_text())
    assert report["leaks"] == 1


@pytest.mark.parametrize("case", [
    "missing_snapshot", "stale_snapshot", "invalid_snapshot", "empty_results", "duplicate_question_id", "empty_key",
    "mixed_principal_ref", "mixed_snapshot_synced_at",
])
def test_access_check_bad_input_is_exit_2_and_writes_no_report(tmp_path, monkeypatch, case):
    monkeypatch.setenv("ACL_PSEUDONYM_KEY", ACCESS_KEY)
    principal = "account:user-a"
    ref = _principal_ref(parse_principal(principal), ACCESS_KEY)
    if case == "mixed_principal_ref":
        snap_data = access_snapshot()
        put_snapshot(tmp_path, snap_data)
        other_ref = _principal_ref(parse_principal("account:user-b"), ACCESS_KEY)
        write_jsonl(tmp_path / "retrieval" / "results.jsonl", [
            r("q1", ["2001"], principal_ref=ref, snapshot_synced_at=snap_data["synced_at"]),
            r("q2", ["2001"], principal_ref=other_ref, snapshot_synced_at=snap_data["synced_at"]),
        ])
    elif case == "mixed_snapshot_synced_at":
        snap_data = access_snapshot()
        put_snapshot(tmp_path, snap_data)
        write_jsonl(tmp_path / "retrieval" / "results.jsonl", [
            r("q1", ["2001"], principal_ref=ref, snapshot_synced_at=snap_data["synced_at"]),
            r("q2", ["2001"], principal_ref=ref, snapshot_synced_at="2024-01-01T00:00:00Z"),
        ])
    elif case == "missing_snapshot":
        write_jsonl(tmp_path / "retrieval" / "results.jsonl",
                    [r("q1", ["2001"], principal_ref=ref, snapshot_synced_at="2024-01-01T00:00:00Z")])
    elif case == "stale_snapshot":
        stale = access_snapshot(synced_at=datetime.now(timezone.utc) - timedelta(hours=2))
        access_setup(tmp_path, [("q1", ["2001"])], principal=principal, snapshot=stale)
    elif case == "invalid_snapshot":
        (tmp_path / "acl").mkdir(parents=True)
        (tmp_path / "acl" / "acl.json").write_text("{not json")
        write_jsonl(tmp_path / "retrieval" / "results.jsonl",
                    [r("q1", ["2001"], principal_ref=ref, snapshot_synced_at="2024-01-01T00:00:00Z")])
    elif case == "empty_results":
        access_setup(tmp_path, [], principal=principal)
    elif case == "duplicate_question_id":
        access_setup(tmp_path, [("q1", ["2001"]), ("q1", ["2002"])], principal=principal)
    elif case == "empty_key":
        access_setup(tmp_path, [("q1", ["2001"])], principal=principal)
        monkeypatch.setenv("ACL_PSEUDONYM_KEY", "")

    assert main(["access-check", "--data-dir", str(tmp_path), "--principal", principal]) == 2
    assert not (tmp_path / "evals" / "access_report.json").exists()


def test_access_check_rejects_results_for_a_different_principal(tmp_path, monkeypatch):
    """The exploit the contract bump closes: retrieve ran as one principal, but an operator checks
    against another. That must never silently grade the wrong run -- exit 2, no report."""
    access_setup(tmp_path, [("q1", ["2001"])], principal="account:user-a", monkeypatch=monkeypatch)
    assert main(["access-check", "--data-dir", str(tmp_path), "--principal", "account:user-b"]) == 2
    assert not (tmp_path / "evals" / "access_report.json").exists()


def test_access_check_rejects_results_from_a_different_snapshot(tmp_path, monkeypatch):
    """The other half of the exploit: the ACL snapshot on disk has drifted since the run that produced
    results.jsonl, so checking against today's snapshot would prove nothing about that run."""
    old_snap = access_setup(tmp_path, [("q1", ["2001"])], principal="open",
                             snapshot=access_snapshot(synced_at=datetime.now(timezone.utc) - timedelta(minutes=5)),
                             monkeypatch=monkeypatch)
    new_snap = access_snapshot()
    assert new_snap["synced_at"] != old_snap["synced_at"]
    put_snapshot(tmp_path, new_snap)  # acl.json refreshed after the run that wrote results.jsonl
    assert main(["access-check", "--data-dir", str(tmp_path), "--principal", "open"]) == 2
    assert not (tmp_path / "evals" / "access_report.json").exists()


def test_access_check_deletes_a_stale_report_on_a_later_failed_run(tmp_path, monkeypatch):
    monkeypatch.setenv("ACL_PSEUDONYM_KEY", ACCESS_KEY)
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "access_report.json").write_text(json.dumps({"passed": True}))
    assert main(["access-check", "--data-dir", str(tmp_path), "--principal", "open"]) == 2  # acl.json missing
    assert not (tmp_path / "evals" / "access_report.json").exists()


def test_access_check_usage_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("ACL_PSEUDONYM_KEY", ACCESS_KEY)
    with pytest.raises(SystemExit) as e:
        main(["access-check", "--data-dir", str(tmp_path)])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        main(["access-check", "--data-dir", str(tmp_path), "--principal", "bob@x"])
    assert e.value.code == 2
    for bad in ("0", "nan", "inf"):
        with pytest.raises(SystemExit) as e:
            main(["access-check", "--data-dir", str(tmp_path), "--principal", "open", "--acl-max-age-s", bad])
        assert e.value.code == 2


def test_access_report_and_stdout_never_hold_the_account_id(tmp_path, monkeypatch, capsys):
    argv = ["access-check", "--data-dir", str(tmp_path)]
    for who in ("account:user-a", "account:user-b"):
        access_setup(tmp_path, [("q1", ["2002", "2003"])], principal=who, monkeypatch=monkeypatch)
        assert main([*argv, "--principal", who]) in (0, 1)
        report_text = (tmp_path / "evals" / "access_report.json").read_text()
        out = capsys.readouterr().out
        assert "user-a" not in report_text and "user-b" not in report_text
        assert "user-a" not in out and "user-b" not in out
        report = json.loads(report_text)
        assert len(report["principal_ref"]) == 12
        assert all(c in "0123456789abcdef" for c in report["principal_ref"])


def test_access_outputs_are_counts_and_page_ids_only():
    assert _access_outputs(None) == {}
    outputs = access_check([r("q1", ["2001"])], OPEN, Snapshot(access_snapshot()))
    got = _access_outputs(outputs)
    assert set(got) == {"questions", "ranked_pages", "restricted_served", "leaks", "leak_page_ids"}
