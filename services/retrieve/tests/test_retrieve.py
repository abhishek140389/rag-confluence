import json

import pytest
from langchain_core.documents import Document

from retrieve.__main__ import Backends, keyword_query, main, retrieve, rrf


def doc(chunk_id, text="t"):
    return Document(page_content=text, metadata={"chunk_id": chunk_id, "page_id": chunk_id.split(":")[0],
                                                 "heading_path": ["T", "H"]})


def backends(vector=(), keyword=(), rerank=None):
    """Fakes that honour k like the real ones do, and record how they were called."""
    calls = {"vector": [], "keyword": [], "rerank": []}

    def v(q, k):
        calls["vector"].append((q, k))
        return [doc(c) for c in vector][:k]

    def kw(q, k):
        calls["keyword"].append((q, k))
        return [doc(c) for c in keyword][:k]

    def rr(q, docs):
        calls["rerank"].append([d.metadata["chunk_id"] for d in docs])
        return rerank(docs)

    return Backends(vector=v, keyword=kw, rerank=rr if rerank else None), calls


def ids(hits):
    return [h["chunk_id"] for h in hits]


# --- keyword query and fusion (numbers worked out by hand)

def test_keyword_query_is_an_or_of_clean_lowercase_words():
    assert keyword_query("How do I start a local SonarQube server on a Mac?") == \
        "how | start | local | sonarqube | server | mac"
    assert keyword_query("Jenkins jenkins JENKINS") == "jenkins"  # deduplicated


def test_keyword_query_strips_everything_that_could_be_query_syntax():
    assert keyword_query("foo:* & (bar) ! 'baz' | \\qux") == "foo | bar | baz | qux"
    assert keyword_query("?? a to") == ""  # nothing usable


def test_rrf_worked_example():
    # A: rank1 in list 1, rank3 in list 2 -> 1/61 + 1/63; B: rank2 and rank1 -> 1/62 + 1/61
    # C: only list 1, rank3 -> 1/63; D: only list 2, rank2 -> 1/62
    scored = dict(rrf([["A", "B", "C"], ["B", "D", "A"]], k=60))
    assert scored["A"] == pytest.approx(1 / 61 + 1 / 63)
    assert scored["B"] == pytest.approx(1 / 62 + 1 / 61)
    assert scored["C"] == pytest.approx(1 / 63) and scored["D"] == pytest.approx(1 / 62)
    assert [i for i, _ in rrf([["A", "B", "C"], ["B", "D", "A"]], k=60)] == ["B", "A", "D", "C"]


def test_rrf_ties_break_by_first_appearance_and_a_single_list_keeps_its_order():
    assert [i for i, _ in rrf([["Y"], ["X"]])] == ["Y", "X"]  # tied at 1/61: first list wins, not the alphabet
    assert [i for i, _ in rrf([["C", "A", "B"]])] == ["C", "A", "B"]
    assert rrf([]) == []


# --- retrieval modes

def test_vector_and_keyword_modes_use_only_their_own_branch():
    b, calls = backends(vector=["1:0:0", "2:0:0"], keyword=["3:0:0"])
    assert ids(retrieve("q", b, "vector")) == ["1:0:0", "2:0:0"] and calls["keyword"] == []
    assert ids(retrieve("q", b, "keyword")) == ["3:0:0"] and len(calls["vector"]) == 1


def test_hybrid_finds_what_only_keyword_search_finds_and_ranks_agreement_first():
    b, _ = backends(vector=["1:0:0", "2:0:0", "3:0:0"], keyword=["9:0:0", "2:0:0"])
    got = ids(retrieve("q", b, "hybrid"))
    assert "9:0:0" in got  # vector search never returned it
    assert got[0] == "2:0:0"  # found by both branches
    assert len(got) == len(set(got))  # a chunk in both lists appears once


def test_each_branch_is_asked_for_fetch_candidates_and_output_is_cut_to_top():
    b, calls = backends(vector=[f"{i}:0:0" for i in range(1, 11)], keyword=[])
    hits = retrieve("q", b, "hybrid", fetch=8, top=3)
    assert calls["vector"] == [("q", 8)] and calls["keyword"] == [("q", 8)]
    assert ids(hits) == ["1:0:0", "2:0:0", "3:0:0"]


def test_rerank_reorders_the_fused_candidates_and_reports_the_rerank_score():
    def by_page_number_desc(docs):  # a fake cross-encoder that prefers higher page numbers
        return [float(d.metadata["page_id"]) for d in docs]

    b, calls = backends(vector=["1:0:0", "5:0:0"], keyword=["3:0:0"], rerank=by_page_number_desc)
    hits = retrieve("q", b, "hybrid+rerank")
    assert ids(hits) == ["5:0:0", "3:0:0", "1:0:0"]
    assert [h["score"] for h in hits] == [5.0, 3.0, 1.0]
    assert sorted(calls["rerank"][0]) == ["1:0:0", "3:0:0", "5:0:0"]  # it saw the fused candidates


def test_rerank_only_sees_the_top_fetch_of_the_fused_list():
    # 3 vector + 3 keyword candidates fuse into 6; the reranker must only see the best fetch=3 of them
    b, calls = backends(vector=[f"{i}:0:0" for i in range(1, 4)], keyword=[f"{i}:0:0" for i in range(4, 7)],
                        rerank=lambda docs: [0.0] * len(docs))
    retrieve("q", b, "hybrid+rerank", fetch=3)
    assert calls["rerank"][0] == ["1:0:0", "4:0:0", "2:0:0"]  # fused order: rank-1s first, then rank-2s


def test_rerank_ties_keep_the_fused_order():
    b, _ = backends(vector=["1:0:0", "2:0:0", "3:0:0"], rerank=lambda docs: [1.0] * len(docs))
    assert ids(retrieve("q", b, "hybrid+rerank")) == ["1:0:0", "2:0:0", "3:0:0"]


def test_unknown_mode_and_missing_reranker_are_errors():
    b, _ = backends(vector=["1:0:0"])
    with pytest.raises(ValueError, match="mode"):
        retrieve("q", b, "magic")
    with pytest.raises(ValueError, match="reranker"):
        retrieve("q", b, "hybrid+rerank")


def test_hits_carry_page_id_chunk_id_and_score():
    b, _ = backends(vector=["12:3:4"])
    assert retrieve("q", b, "vector") == [{"page_id": "12", "chunk_id": "12:3:4", "score": pytest.approx(1 / 61)}]


# --- command line: run (for evals) and ask

def write_golden(data_dir, questions):
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "golden.jsonl").write_text("".join(
        json.dumps({"id": qid, "question": q, "expected_page_ids": ["1"]}) + "\n" for qid, q in questions))


def test_run_writes_one_contract_valid_result_per_golden_question_in_order(tmp_path):
    write_golden(tmp_path, [("b-question", "second one asked first here"), ("a-question", "and another question")])
    b, _ = backends(vector=["1:0:0", "1:0:1", "2:0:0"], keyword=["2:0:0"])
    assert main(["run", "--data-dir", str(tmp_path), "--mode", "hybrid"], make_backends=lambda *a, **k: b) == 0
    out = tmp_path / "retrieval" / "results.jsonl"
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert [x["question_id"] for x in lines] == ["b-question", "a-question"]
    assert all(x["schema_version"] == 1 and x["ranked"] for x in lines)
    assert [p.name for p in out.parent.iterdir()] == ["results.jsonl"]


def test_run_output_is_scoreable_by_evals_contract_and_respects_top(tmp_path):
    write_golden(tmp_path, [("q1", "some question text")])
    b, _ = backends(vector=[f"{i}:0:0" for i in range(1, 30)])
    main(["run", "--data-dir", str(tmp_path), "--mode", "vector", "--top", "4"], make_backends=lambda *a, **k: b)
    ranked = json.loads((tmp_path / "retrieval" / "results.jsonl").read_text())["ranked"]
    assert [r["page_id"] for r in ranked] == ["1", "2", "3", "4"]


def test_ask_prints_the_top_hits_with_page_heading_and_score(tmp_path, capsys):
    b, _ = backends(vector=["7:0:0"])
    assert main(["ask", "where is the thing", "--mode", "vector", "--data-dir", str(tmp_path)],
                make_backends=lambda *a, **k: b) == 0
    out = capsys.readouterr().out
    assert "7:0:0" in out and "T > H" in out


def test_missing_golden_file_is_a_clear_error_and_unknown_mode_is_rejected(tmp_path, capsys):
    b, _ = backends(vector=["1:0:0"])
    assert main(["run", "--data-dir", str(tmp_path)], make_backends=lambda *a, **k: b) == 2
    assert "golden.jsonl" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["run", "--data-dir", str(tmp_path), "--mode", "magic"])
