import json

import pytest
from langchain_core.documents import Document

from retrieve.__main__ import AclView, Backends, keyword_query, main, retrieve, rrf
from rag_common.acl import Snapshot


class OpenAcl:
    """Test guard that allows every page id it is told about at version 3 (real snapshots: test_acl.py)."""
    ref = "open"

    def __init__(self, *page_ids):
        self.page_ids = page_ids

    def current(self):
        pages = {p: {"version": 3} for p in self.page_ids}
        return AclView(Snapshot({"pages": pages, "synced_at": "2024-01-01T00:00:00Z"}), frozenset(pages), 0.0)


ALL_PAGES = tuple(str(i) for i in range(0, 100))


def doc(chunk_id, text="t", version=3):
    return Document(page_content=text, metadata={"chunk_id": chunk_id, "page_id": chunk_id.split(":")[0],
                                                 "heading_path": ["T", "H"], "version": version,
                                                 "title": "T", "url": f"https://x/{chunk_id.split(':')[0]}"})


def backends(vector=(), keyword=(), rerank=None, acl=None):
    """Fakes that honour k and the allowed set like the real ones do, and record how they were called."""
    calls = {"vector": [], "keyword": [], "rerank": []}

    def v(q, k, allowed):
        calls["vector"].append((q, k))
        return [doc(c) for c in vector if c.split(":")[0] in allowed][:k]

    def kw(q, k, allowed):
        calls["keyword"].append((q, k))
        return [doc(c) for c in keyword if c.split(":")[0] in allowed][:k]

    def rr(q, docs):
        calls["rerank"].append([d.metadata["chunk_id"] for d in docs])
        return rerank(docs)

    return Backends(vector=v, keyword=kw, acl=acl or OpenAcl(*ALL_PAGES), rerank=rr if rerank else None), calls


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
    assert all(x["schema_version"] == 2 and x["ranked"] for x in lines)
    assert all(x["principal_ref"] == "open" and x["snapshot_synced_at"] == "2024-01-01T00:00:00Z" for x in lines)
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
    b, _ = backends(vector=["abc:0:0"], acl=OpenAcl("abc"))  # page id "abc" breaks retrieval_result.v2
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


def test_full_trace_keeps_chunk_ids_complete_but_omits_only_the_marked_chunks_text(monkeypatch):
    monkeypatch.setenv("LANGSMITH_PAYLOAD", "full")
    marked = doc("1:0:0", "[REDACTED:page-content]")
    sibling = doc("1:0:1", "sibling from the same page")
    got = _vector_or_keyword_outputs([marked, sibling])
    assert got["chunk_ids"] == ["1:0:0", "1:0:1"]  # ids stay complete
    assert got["chunk_text"] == ["sibling from the same page"]  # only the marked chunk's text is held back
    # search() itself has already filtered the marked chunk out upstream, so its own trace never sees it
    assert _search_outputs([(sibling, 0.8)]) == {"chunk_ids": ["1:0:1"], "scores": [0.8], "chunk_text": ["sibling from the same page"]}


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

    b = build_backends("sqlite:///:memory:", "keyword", acl=OpenAcl())  # sqlite lacks to_tsquery/@@: guaranteed error
    with pytest.raises(Exception) as exc_info:
        b.keyword("reset | password | secret", 20, frozenset({"1"}))
    assert "reset" not in str(exc_info.value)
    assert "password" not in str(exc_info.value)
    assert "secret" not in str(exc_info.value)



# --- U2: online path (search_hits, /search, keyword url/title)

import logging  # noqa: E402

from rag_common import check  # noqa: E402
from rag_common.http import dispatch  # noqa: E402

from retrieve.__main__ import (KEYWORD_SQL, _serve_inputs, _serve_outputs, hit_from, keyword_row_to_doc,  # noqa: E402
                               routes, search_hits)


def search_call(b, mode="hybrid", **req):
    body = json.dumps({"schema_version": 1, "user_ref": "u1", "question": "how", **req}).encode()
    return dispatch(routes(b, mode), "POST", "/search", body, "retrieve")


def test_search_hits_carry_text_url_title_heading_and_pass_the_contract():
    b, _ = backends(vector=["1:0:0", "2:0:0"])
    status, out = search_call(b, "vector")
    assert status == 200 and out["mode"] == "vector"
    assert [h["chunk_id"] for h in out["hits"]] == ["1:0:0", "2:0:0"]
    h = out["hits"][0]
    assert (h["title"], h["url"], h["heading_path"], h["text"]) == ("T", "https://x/1", ["T", "H"], "t")
    check(out, "search_response.v1")


def test_embedded_prefix_is_stripped_exactly_once_and_inner_blank_lines_survive():
    d = doc("1:0:0", "T > H\n\nfirst para\n\nT > H\n\nsecond")
    assert hit_from(d, 1.0)["text"] == "first para\n\nT > H\n\nsecond"
    d = doc("1:0:0", "no prefix here\n\nmore")  # already clean text is kept whole
    assert hit_from(d, 1.0)["text"] == "no prefix here\n\nmore"


def test_empty_title_falls_back_to_page_title_and_empty_url_skips_the_hit_not_the_response(caplog):
    b, _ = backends(vector=["1:0:0", "2:0:0", "3:0:0"])
    real = b.vector

    def patched(q, k, allowed):
        ds = real(q, k, allowed)
        ds[0].metadata["title"] = ""    # title lost; heading_path[0] is the page title
        ds[1].metadata["url"] = ""      # cannot be cited
        return ds
    b.vector = patched
    with caplog.at_level(logging.WARNING, logger="retrieve"):
        status, out = search_call(b, "vector")
    assert status == 200
    assert [h["chunk_id"] for h in out["hits"]] == ["1:0:0", "3:0:0"]
    assert out["hits"][0]["title"] == "T"
    assert "2:0:0" in caplog.text
    check(out, "search_response.v1")


def test_hit_with_only_the_heading_prefix_as_text_is_skipped():
    assert hit_from(doc("1:0:0", "T > H\n\n"), 1.0) is None


def test_marked_hit_is_dropped_by_search_but_its_clean_sibling_from_the_same_page_is_kept():
    b, _ = backends(vector=["1:0:0", "1:0:1", "2:0:0"])
    real = b.vector

    def patched(q, k, allowed):
        ds = real(q, k, allowed)
        ds[0].page_content = "[REDACTED:page-content]"
        ds[0].metadata["title"] = ""
        ds[0].metadata["url"] = ""
        ds[0].metadata["heading_path"] = ["[REDACTED:page-content]"]
        ds[1].page_content = "clean sibling"
        return ds

    b.vector = patched
    status, out = search_call(b, "vector")
    assert status == 200
    assert [h["chunk_id"] for h in out["hits"]] == ["1:0:1", "2:0:0"]
    assert "[REDACTED:" not in json.dumps(out)


def test_url_credentials_hit_is_kept_and_ranked_while_a_labelled_secret_hit_is_dropped():
    b, calls = backends(vector=["1:0:0", "1:0:1", "2:0:0"], rerank=lambda docs: [1.0] * len(docs))
    real = b.vector

    def patched(q, k, allowed):
        ds = real(q, k, allowed)
        ds[0].page_content = "git clone https://[REDACTED:url-credentials]@git.example.invalid/repo"
        ds[1].page_content = "Password [REDACTED:labelled-secret]"
        return ds

    b.vector = patched
    got = retrieve("q", b, "hybrid+rerank", top=5)
    assert ids(got) == ["1:0:0", "2:0:0"]
    assert sorted(calls["rerank"][0]) == ["1:0:0", "2:0:0"]


def test_redaction_marker_drops_only_that_chunk_before_rerank_and_top_cut(caplog):
    b, calls = backends(vector=["1:0:0", "1:0:1", "2:0:0"], rerank=lambda docs: [1.0] * len(docs))
    real = b.vector

    def patched(q, k, allowed):
        ds = real(q, k, allowed)
        ds[0].page_content = "[REDACTED:page-content]"
        return ds

    b.vector = patched
    with caplog.at_level(logging.INFO, logger="retrieve"):
        got = retrieve("q", b, "hybrid+rerank", top=2)
    assert ids(got) == ["1:0:1", "2:0:0"]  # the clean sibling from the same page survives
    assert sorted(calls["rerank"][0]) == ["1:0:1", "2:0:0"]
    assert "dropped_redacted=1" in caplog.text


def test_top_is_honoured_defaults_to_5_and_bad_requests_are_400():
    b, _ = backends(vector=[f"{i}:0:0" for i in range(1, 12)])
    assert len(search_call(b, "vector")[1]["hits"]) == 5
    assert len(search_call(b, "vector", top=3)[1]["hits"]) == 3
    assert search_call(b, "vector", top=0)[0] == 400
    assert search_call(b, "vector", user_ref="a@b.com")[0] == 400


def test_search_order_matches_retrieve_run_for_every_mode():
    vec, kw = ["1:0:0", "2:0:0", "3:0:0", "4:0:0"], ["3:0:0", "9:0:0", "1:0:0"]
    for mode in ("vector", "keyword", "hybrid", "hybrid+rerank"):
        b, _ = backends(vector=vec, keyword=kw, rerank=lambda docs: [len(d.metadata["chunk_id"]) + int(d.metadata["page_id"]) % 3
                                                                    for d in docs])
        expected = retrieve("how", b, mode, top=20)
        _, out = search_call(b, mode, top=20)
        assert [h["chunk_id"] for h in out["hits"]] == [r["chunk_id"] for r in expected]
        assert [h["score"] for h in out["hits"]] == [r["score"] for r in expected]


def test_keyword_row_mapper_puts_url_and_title_in_metadata():
    row = ("5:1:0", "body", "5", "https://x/5", "Five", '{"heading_path": ["Five", "H"], "chunk_idx": 0}', 4)
    d = keyword_row_to_doc(row)
    assert d.metadata["url"] == "https://x/5" and d.metadata["title"] == "Five"
    assert d.metadata["heading_path"] == ["Five", "H"] and d.metadata["chunk_id"] == "5:1:0"
    assert hit_from(d, 1.0)["url"] == "https://x/5"
    assert d.metadata["version"] == 4
    assert keyword_row_to_doc(("a", "b", "1", "u", "t", {"k": 1}, 2)).metadata["k"] == 1  # jsonb already a dict


def test_keyword_sql_selects_url_and_title_in_the_order_the_mapper_reads():
    cols = KEYWORD_SQL.split(" FROM ")[0]
    assert cols.split(", ")[2:5] == ["page_id", "url", "title"]


def test_serve_payloads_never_carry_question_or_chunk_text_under_ids(monkeypatch):
    monkeypatch.setenv("LANGSMITH_PAYLOAD", "ids")
    req = {"request_id": "r1", "user_ref": "u1", "question": "SECRET QUESTION", "top": 3}
    i = _serve_inputs({"req": req, "backends": object(), "mode": "hybrid"})
    o = _serve_outputs({"hits": [{"chunk_id": "1:0:0", "text": "SECRET CHUNK"}]})
    assert "SECRET" not in json.dumps([i, o])
    assert i["request_id"] == "r1" and o["chunk_ids"] == ["1:0:0"]
    monkeypatch.setenv("LANGSMITH_PAYLOAD", "full")
    assert "SECRET QUESTION" in json.dumps(_serve_inputs({"req": req, "backends": None, "mode": "hybrid"}))
    assert _serve_outputs(None) == {}


def test_serve_command_builds_backends_once_and_serves_loopback_unthreaded():
    b, _ = backends(vector=["1:0:0"])
    built, served = [], {}
    assert main(["serve", "--mode", "vector", "--port", "8123"],
                make_backends=lambda *a, **k: built.append(a) or b,
                serve_fn=lambda r, **kw: served.update(routes=r, **kw)) == 0
    assert len(built) == 1 and served["port"] == 8123 and served["threaded"] is False
    assert "POST /search" in served["routes"]


def test_ask_prints_title_and_url(capsys):
    b, _ = backends(vector=["7:0:0"])
    main(["ask", "q", "--mode", "vector"], make_backends=lambda *a, **k: b)
    assert "https://x/7" in capsys.readouterr().out


def test_empty_title_never_falls_back_to_a_section_heading():
    d = doc("1:0:0")
    d.metadata.update(title="", heading_path=["", "Install"])
    assert hit_from(d, 1.0) is None
    d.metadata["heading_path"] = ["Real Title", "Install"]
    assert hit_from(d, 1.0)["title"] == "Real Title"


def test_serve_passes_fetch_to_the_search_call():
    body = json.dumps({"schema_version": 1, "user_ref": "u1", "request_id": "r", "question": "q"}).encode()
    b, calls = backends(vector=["1:0:0"])
    assert dispatch(routes(b, "vector", 50), "POST", "/search", body, "retrieve")[0] == 200
    assert calls["vector"] == [("q", 50)]
    b, calls = backends(vector=["1:0:0"])  # the CLI flag reaches the routes too
    main(["serve", "--mode", "vector", "--fetch", "7"], make_backends=lambda *a, **k: b,
         serve_fn=lambda r, **kw: dispatch(r, "POST", "/search", body, "retrieve"))
    assert calls["vector"] == [("q", 7)]


def test_serve_outputs_lead_with_hit_count_and_top_chunk_id_ids_only(monkeypatch):
    monkeypatch.setenv("LANGSMITH_PAYLOAD", "ids")
    o = _serve_outputs({"hits": [{"chunk_id": "1:0:0", "text": "SECRET"}, {"chunk_id": "2:0:0", "text": "SECRET"}]})
    assert o == {"hit_count": 2, "top_chunk_id": "1:0:0", "chunk_ids": ["1:0:0", "2:0:0"]}
    assert _serve_outputs({"hits": []}) == {"hit_count": 0, "top_chunk_id": None, "chunk_ids": []}
