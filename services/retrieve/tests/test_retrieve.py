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


# --- review fixes

def test_keyword_query_keeps_non_english_letters_inside_whole_words():
    assert keyword_query("Miten VPN-yhteys otetaan käyttöön?") == "miten | vpn | yhteys | otetaan | käyttöön"
    assert keyword_query("Hur får jag tillgång till servern?") == "hur | får | jag | tillgång | till | servern"
    assert keyword_query("Åäö") == "åäö"


def test_keyword_query_drops_absurdly_long_words_and_words_with_no_letters_or_digits():
    assert keyword_query("a" * 100 + " hello") == "hello"
    assert keyword_query("a" * 2100) == ""
    assert keyword_query("___ hello") == "hello"


def test_a_contract_invalid_result_is_a_clean_error_naming_the_question(tmp_path, capsys):
    write_golden(tmp_path, [("q1", "some question text")])
    b, _ = backends(vector=["abc:0:0"])  # page id "abc" breaks retrieval_result.v1
    assert main(["run", "--data-dir", str(tmp_path), "--mode", "vector"], make_backends=lambda *a, **k: b) == 2
    assert "q1" in capsys.readouterr().err
    assert not (tmp_path / "retrieval").exists()  # nothing half-written


@pytest.mark.parametrize("flag,value", [("--top", "0"), ("--top", "-2"), ("--fetch", "0"), ("--fetch", "-1")])
def test_top_and_fetch_must_be_positive(tmp_path, capsys, flag, value):
    write_golden(tmp_path, [("q1", "some question text")])
    b, _ = backends(vector=["1:0:0", "2:0:0"])
    assert main(["run", "--data-dir", str(tmp_path), flag, value], make_backends=lambda *a, **k: b) == 2
    assert "at least 1" in capsys.readouterr().err
    assert not (tmp_path / "retrieval").exists()


def test_search_itself_rejects_non_positive_fetch_and_top():
    b, _ = backends(vector=["1:0:0"])
    with pytest.raises(ValueError, match="at least 1"):
        retrieve("q", b, "vector", top=0)
    with pytest.raises(ValueError, match="at least 1"):
        retrieve("q", b, "vector", fetch=0)


def test_a_reranker_returning_the_wrong_number_of_scores_is_an_error_not_silent_truncation():
    b, _ = backends(vector=["1:0:0", "2:0:0", "3:0:0"], rerank=lambda docs: [1.0])
    with pytest.raises(ValueError, match="scores"):
        retrieve("q", b, "hybrid+rerank")


# --- tracing payload processors: what would actually be sent to LangSmith. Each is a plain
# function tested directly, independent of whether tracing is on (traced() is a no-op when off,
# tested in rag_common; these tests cover the redaction logic that runs when it is on).

from retrieve.__main__ import (_rerank_inputs, _rerank_outputs, _search_inputs, _search_outputs,
                                _vector_or_keyword_inputs, _vector_or_keyword_outputs)


def test_search_inputs_never_include_the_backends_object_and_question_is_gated_by_payload(monkeypatch):
    monkeypatch.delenv("LANGSMITH_PAYLOAD", raising=False)
    b, _ = backends()
    got = _search_inputs({"question": "how do I reset my password", "backends": b, "mode": "hybrid",
                          "fetch": 30, "top": 20})
    assert got == {"mode": "hybrid", "fetch": 30, "top": 20}  # default "ids" policy: no question text
    assert "backends" not in got

    monkeypatch.setenv("LANGSMITH_PAYLOAD", "questions")
    got = _search_inputs({"question": "how do I reset my password", "backends": b, "mode": "hybrid",
                          "fetch": 30, "top": 20})
    assert got["question"] == "how do I reset my password"


def test_search_outputs_are_ids_and_scores_never_chunk_text():
    hits = [(doc("1:0:0", text="the actual secret chunk text"), 0.9), (doc("2:0:0"), 0.5)]
    got = _search_outputs(hits)
    assert got == {"chunk_ids": ["1:0:0", "2:0:0"], "scores": [0.9, 0.5]}
    assert "the actual secret chunk text" not in str(got)


def test_vector_or_keyword_inputs_and_outputs_never_include_chunk_text():
    got = _vector_or_keyword_inputs({"question": "some question", "k": 30})
    assert got == {"k": 30}  # default policy: no question text
    docs = [doc("1:0:0", text="chunk body text here")]
    got = _vector_or_keyword_outputs(docs)
    assert got == {"count": 1, "chunk_ids": ["1:0:0"]}
    assert "chunk body text here" not in str(got)


def test_rerank_inputs_and_outputs_never_include_chunk_text():
    docs = [doc("1:0:0", text="body one"), doc("2:0:0", text="body two")]
    got = _rerank_inputs({"question": "q", "docs": docs})
    assert got == {"candidate_count": 2}
    got = _rerank_outputs([0.91234, 0.5])
    assert got == {"scores": [0.9123, 0.5]}


def test_search_outputs_include_chunk_text_only_at_the_full_payload_level(monkeypatch):
    hits = [(doc("1:0:0", text="the actual chunk text"), 0.9)]
    monkeypatch.delenv("LANGSMITH_PAYLOAD", raising=False)
    assert "chunk_text" not in _search_outputs(hits)
    monkeypatch.setenv("LANGSMITH_PAYLOAD", "questions")
    assert "chunk_text" not in _search_outputs(hits)
    monkeypatch.setenv("LANGSMITH_PAYLOAD", "full")
    got = _search_outputs(hits)
    assert got["chunk_text"] == ["the actual chunk text"]


def test_vector_or_keyword_outputs_include_chunk_text_only_at_the_full_payload_level(monkeypatch):
    docs = [doc("1:0:0", text="chunk body text here")]
    monkeypatch.delenv("LANGSMITH_PAYLOAD", raising=False)
    assert "chunk_text" not in _vector_or_keyword_outputs(docs)
    monkeypatch.setenv("LANGSMITH_PAYLOAD", "full")
    got = _vector_or_keyword_outputs(docs)
    assert got["chunk_text"] == ["chunk body text here"]


# --- process_outputs must fail closed (return {}), not crash, when the traced call itself raised:
# langsmith calls the output processor with outputs=None on an error path.

def test_search_outputs_returns_empty_dict_for_none():
    assert _search_outputs(None) == {}


def test_vector_or_keyword_outputs_returns_empty_dict_for_none():
    assert _vector_or_keyword_outputs(None) == {}


def test_rerank_outputs_returns_empty_dict_for_none():
    assert _rerank_outputs(None) == {}


# --- import-time tracing (finding 1): conftest.py must clear LANGSMITH_TRACING before this test
# module (and the retrieve.__main__ it imports) is collected, so @traced(...) never wraps with a
# real, network-capable langsmith.traceable. traceable marks its wrapper with
# __langsmith_traceable__; its absence proves search() and rrf() are still the plain functions.

def test_traced_functions_are_genuinely_undecorated_when_tracing_is_off_at_import_time():
    from retrieve.__main__ import search

    assert not hasattr(search, "__langsmith_traceable__")
    assert not hasattr(rrf, "__langsmith_traceable__")


# --- finding 3: a SQL error must never leak the question's words, even through the exception text

def test_keyword_search_sql_errors_never_expose_the_question_words_in_the_engine():
    from retrieve.__main__ import build_backends

    b = build_backends("sqlite:///:memory:", "keyword")  # sqlite lacks to_tsquery/@@: guaranteed error
    with pytest.raises(Exception) as exc_info:
        b.keyword("reset | password | secret", 20)
    assert "reset" not in str(exc_info.value)
    assert "password" not in str(exc_info.value)
    assert "secret" not in str(exc_info.value)

