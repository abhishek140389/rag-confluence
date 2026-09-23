import json

import pytest

from evals.__main__ import main, problems, rank_pages, score


def g(qid, expected, question="what is the thing here"):
    return {"id": qid, "question": question, "expected_page_ids": expected}


def r(qid, pages):
    return {"schema_version": 1, "question_id": qid,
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
                          "expected": ["2424861"], "got": ["2818076"]}]}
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
