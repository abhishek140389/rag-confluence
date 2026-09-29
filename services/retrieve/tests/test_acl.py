"""Access control in retrieve: the snapshot filter before ranking and the post-rank check. Fake backends, real
acl_snapshot.v1 files in tmp dirs, no DB, no network. All ids are invented."""
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from langchain_core.documents import Document
from rag_common import check, write_atomic
from rag_common.acl import parse_principal, principal_ref
from rag_common.http import dispatch

import retrieve.__main__ as R
from retrieve.__main__ import AclGuard, Backends, main, retrieve, routes, search

OWNER = "test-owner"
KEY = "test-pseudonym-key-0123456789abcdef0123"
NOW = datetime(2030, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
ALL = {"type": "access-class", "id": "ALL_LICENSED_USERS"}
MODES = ("vector", "keyword", "hybrid", "hybrid+rerank")


def snapshot(pages=None, synced_at=NOW, groups=None):
    """1001 open, 1003 open at version 5, 1002 restricted to the owner. 1004 (trashed) is absent."""
    pages = pages or {
        "1001": {"space_id": "9", "version": 3, "restrictions_hash": "h", "read_levels": []},
        "1002": {"space_id": "9", "version": 3, "restrictions_hash": "h",
                 "read_levels": [[{"type": "user", "id": OWNER}]]},
        "1003": {"space_id": "9", "version": 5, "restrictions_hash": "h", "read_levels": []},
    }
    return {"schema_version": 1, "synced_at": synced_at.isoformat().replace("+00:00", "Z"),
            "scope": {"space_ids": ["9"]}, "spaces": {"9": {"type": "collaboration", "readers": [ALL]}},
            "pages": pages, "groups": groups or {}}


def put(tmp_path, data=None) -> Path:
    path = tmp_path / "acl" / "acl.json"
    write_atomic(path, json.dumps(data or snapshot()))  # atomic replace: a new inode, like ingest's writer
    return path


def put_now(tmp_path) -> Path:
    """For tests that go through main(), which uses the real clock."""
    return put(tmp_path, snapshot(synced_at=datetime.now(timezone.utc)))


def guard(tmp_path, who="open", max_age=3600.0, clock=lambda: NOW) -> AclGuard:
    p = parse_principal(who)
    return AclGuard(tmp_path / "acl" / "acl.json", max_age, p, principal_ref(p, KEY), clock)


def cdoc(chunk_id, version=None, text="chunk body text"):
    page = chunk_id.split(":")[0]
    version = {"1001": 3, "1002": 3, "1003": 5}.get(page, 3) if version is None else version
    return Document(page_content=text, metadata={"chunk_id": chunk_id, "page_id": page, "version": version,
                                                 "heading_path": ["T", "H"], "title": "T", "url": f"https://x/{page}"})


CHUNKS = ["1002:0:0", "1001:0:0", "1002:att77:0:0", "1003:0:0", "1004:0:0"]  # 1004 is trashed, never in the snapshot


def fakes(acl, chunks=CHUNKS, honour_filter=True, on_vector=None):
    """Backends over `chunks`. honour_filter=False models a broken filter: the post-check must still hold."""
    calls = {"vector": [], "keyword": [], "rerank": []}

    def find(name):
        def f(q, k, allowed):
            calls[name].append(allowed)
            if name == "vector" and on_vector:
                on_vector()
            return [cdoc(c) for c in chunks if not honour_filter or c.split(":")[0] in allowed][:k]
        return f

    def rerank(q, docs):
        calls["rerank"].append([d.metadata["chunk_id"] for d in docs])
        return [float(len(d.metadata["chunk_id"])) for d in docs]

    return Backends(find("vector"), find("keyword"), acl, rerank), calls


def ids(hits):
    return [h["chunk_id"] for h in hits]


# --- filter before ranking

@pytest.mark.parametrize("mode", MODES)
def test_restricted_page_never_appears_for_open_and_never_reaches_the_reranker(tmp_path, mode):
    put(tmp_path)
    b, calls = fakes(guard(tmp_path))
    got = ids(retrieve("q", b, mode))
    assert set(got) == {"1001:0:0", "1003:0:0"}
    assert all(a == frozenset({"1001", "1003"}) for a in calls["vector"] + calls["keyword"])
    for seen in calls["rerank"]:
        assert set(seen) <= {"1001:0:0", "1003:0:0"}


def test_attachment_chunk_of_a_restricted_page_is_denied_and_allowed_for_the_owner(tmp_path):
    put(tmp_path)
    assert "1002:att77:0:0" not in ids(retrieve("q", fakes(guard(tmp_path))[0], "hybrid"))
    owner = ids(retrieve("q", fakes(guard(tmp_path, f"account:{OWNER}"))[0], "hybrid"))
    assert "1002:att77:0:0" in owner and "1002:0:0" in owner


def test_owner_sees_the_restricted_page_but_a_trashed_page_is_never_returned_to_anyone(tmp_path):
    put(tmp_path)
    for who in ("open", f"account:{OWNER}"):
        for honour in (True, False):  # with the filter working and with it broken
            got = ids(retrieve("q", fakes(guard(tmp_path, who), honour_filter=honour)[0], "hybrid"))
            assert "1004:0:0" not in got
    assert "1002:0:0" in ids(retrieve("q", fakes(guard(tmp_path, f"account:{OWNER}"))[0], "vector"))


def test_empty_allowed_set_returns_nothing_and_calls_no_backend(tmp_path):
    only_restricted = {"1002": snapshot()["pages"]["1002"]}
    put(tmp_path, snapshot(only_restricted))
    for mode in MODES:
        b, calls = fakes(guard(tmp_path))
        assert retrieve("q", b, mode) == []
        assert calls == {"vector": [], "keyword": [], "rerank": []}


def test_real_backends_run_no_sql_and_no_vector_query_for_an_empty_allowed_set(monkeypatch):
    fake = _fake_store_and_engine(monkeypatch)
    b = R.build_backends("postgresql+psycopg://x", "hybrid", acl=None)
    assert b.vector("q", 5, frozenset()) == [] and b.keyword("some words", 5, frozenset()) == []
    assert fake["searches"] == [] and fake["executes"] == []


def _fake_store_and_engine(monkeypatch):
    import rag_store
    import sqlalchemy
    rec = {"searches": [], "executes": []}

    class Store:
        def similarity_search(self, q, k, filter=None):
            rec["searches"].append(filter)
            return []

    class Result:
        def all(self):
            return []

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params):
            rec["executes"].append((str(sql), params))
            return Result()

    class Engine:
        def connect(self):
            return Conn()

    monkeypatch.setattr(rag_store, "open_store", lambda *a, **k: (Store(), False))
    monkeypatch.setattr(rag_store, "make_embeddings", lambda *a, **k: None)
    monkeypatch.setattr(sqlalchemy, "create_engine", lambda *a, **k: Engine())
    return rec


def test_real_vector_branch_filters_by_page_id_in_allowed(monkeypatch):
    rec = _fake_store_and_engine(monkeypatch)
    b = R.build_backends("postgresql+psycopg://x", "vector", acl=None)
    b.vector("q", 5, frozenset({"1003", "1001"}))
    assert rec["searches"] == [{"page_id": {"$in": ["1001", "1003"]}}]


def test_real_keyword_branch_binds_allowed_and_the_sql_restricts_page_id(monkeypatch):
    rec = _fake_store_and_engine(monkeypatch)
    b = R.build_backends("postgresql+psycopg://x", "keyword", acl=None)
    b.keyword("reset password", 5, frozenset({"1003", "1001"}))
    sql, params = rec["executes"][0]
    assert "page_id = ANY(:allowed)" in sql and params["allowed"] == ["1001", "1003"]
    assert sql.index("page_id = ANY(:allowed)") < sql.index("ORDER BY")  # in the WHERE, before ranking
    assert R.keyword_row_to_doc(("c", "t", "1", "u", "T", "{}", 4)).metadata["version"] == 4
    assert R.KEYWORD_SQL.split(" FROM ")[0].endswith(", version")  # the column keyword_row_to_doc reads as r[6]


# --- post-rank check

def test_hit_whose_version_differs_from_the_snapshot_is_dropped_and_counted(tmp_path, caplog):
    put(tmp_path)
    b, _ = fakes(guard(tmp_path), chunks=["1001:0:0", "1003:0:0"])
    real = b.vector
    b.vector = lambda q, k, a: [cdoc("1001:0:0", version=2)] + real(q, k, a)[1:]  # 1001 indexed at v2, snapshot says 3
    with caplog.at_level(logging.INFO, logger="retrieve"):
        got = ids(retrieve("q", b, "vector"))
    assert got == ["1003:0:0"]
    assert "dropped_acl=0 dropped_stale=1" in caplog.text


def test_a_hit_with_no_version_is_dropped(tmp_path):
    put(tmp_path)
    b, _ = fakes(guard(tmp_path))
    b.vector = lambda q, k, a: [Document(page_content="t", metadata={"chunk_id": "1001:0:0", "page_id": "1001"})]
    assert retrieve("q", b, "vector") == []


def test_post_check_holds_even_if_the_filter_is_broken(tmp_path, caplog):
    put(tmp_path)
    b, _ = fakes(guard(tmp_path), honour_filter=False)
    with caplog.at_level(logging.INFO, logger="retrieve"):
        got = ids(retrieve("q", b, "vector"))
    assert set(got) == {"1001:0:0", "1003:0:0"}
    assert "dropped_acl=3 dropped_stale=0" in caplog.text  # 1002 twice (page and attachment) and 1004


def test_snapshot_swapped_mid_request_is_caught_by_the_post_check(tmp_path, caplog):
    put(tmp_path)
    pages = snapshot()["pages"]
    pages["1001"]["read_levels"] = [[{"type": "user", "id": OWNER}]]  # 1001 becomes restricted during the request
    b, _ = fakes(guard(tmp_path), on_vector=lambda: put(tmp_path, snapshot(pages)))
    with caplog.at_level(logging.INFO, logger="retrieve"):
        got = ids(retrieve("q", b, "vector"))
    assert got == ["1003:0:0"]  # 1001 was allowed when the backends ran, denied by the reloaded snapshot
    assert "dropped_acl=1" in caplog.text


def test_snapshot_going_stale_mid_request_fails_closed(tmp_path):
    put(tmp_path)
    t = [NOW]
    b, _ = fakes(guard(tmp_path, max_age=60, clock=lambda: t[0]), on_vector=lambda: t.__setitem__(0, NOW + timedelta(hours=1)))
    with pytest.raises(R.AclUnavailable) as e:
        retrieve("q", b, "vector")
    assert e.value.reason == "stale"


def test_top_cut_happens_after_the_check(tmp_path):
    put(tmp_path)
    b, _ = fakes(guard(tmp_path), honour_filter=False)  # restricted chunks rank first, top=1 must still give a readable hit
    assert ids(retrieve("q", b, "vector", top=1)) == ["1001:0:0"]


def test_run_path_retrieve_applies_the_check_and_hits_are_search_results(tmp_path):
    put(tmp_path)
    b, _ = fakes(guard(tmp_path), honour_filter=False)
    assert "1002:0:0" not in [r["chunk_id"] for r in retrieve("q", b, "hybrid")]
    assert all(d.metadata["page_id"] in {"1001", "1003"} for d, _ in search("q", b, "hybrid"))


# --- fail closed

def _search(b):
    body = json.dumps({"schema_version": 1, "user_ref": "u1", "request_id": "req1", "question": "how"}).encode()
    return dispatch(routes(b, "hybrid"), "POST", "/search", body, "retrieve")


def _corrupt(tmp_path):
    (tmp_path / "acl").mkdir(exist_ok=True)
    (tmp_path / "acl" / "acl.json").write_text("{not json")


@pytest.mark.parametrize("reason,setup", [
    ("missing", lambda p: None),
    ("stale", lambda p: put(p, snapshot(synced_at=NOW - timedelta(hours=2)))),
    ("future", lambda p: put(p, snapshot(synced_at=NOW + timedelta(hours=2)))),
    ("invalid", _corrupt),
])
def test_unusable_snapshot_gives_503_upstream_unavailable_with_reason_and_no_backend_call(tmp_path, caplog, reason, setup):
    setup(tmp_path)
    b, calls = fakes(guard(tmp_path))
    with caplog.at_level(logging.INFO, logger="retrieve"):
        status, out = _search(b)
    assert status == 503 and out["code"] == "upstream_unavailable" and reason in out["message"]
    check(out, "error.v1")
    assert f"retrieve.acl_unavailable reason={reason} age_s=" in caplog.text
    assert calls == {"vector": [], "keyword": [], "rerank": []}


def test_a_fresh_file_that_ages_past_the_limit_goes_stale_without_being_rewritten(tmp_path):
    put(tmp_path)
    t = [NOW]
    g = guard(tmp_path, max_age=600, clock=lambda: t[0])
    g.current()
    t[0] = NOW + timedelta(seconds=601)  # same file, same mtime: only synced_at can say it is old
    with pytest.raises(R.AclUnavailable) as e:
        g.current()
    assert e.value.reason == "stale"
    t[0] = NOW
    assert g.current().allowed  # recovers with no restart once the clock (or a new snapshot) is fine


def test_health_stays_liveness_only_with_no_snapshot(tmp_path):
    b, _ = fakes(guard(tmp_path))
    assert dispatch(routes(b, "hybrid"), "GET", "/health", b"", "retrieve")[0] == 200


def test_snapshot_is_parsed_once_per_file_version(tmp_path, monkeypatch):
    put(tmp_path)
    n = []
    real = R.load_snapshot
    monkeypatch.setattr(R, "load_snapshot", lambda *a, **k: n.append(1) or real(*a, **k))
    g = guard(tmp_path)
    g.current(), g.current(), g.current()
    assert len(n) == 1
    put(tmp_path, snapshot({"1001": snapshot()["pages"]["1001"]}))
    assert g.current().allowed == frozenset({"1001"}) and len(n) == 2


# --- command line

def golden(tmp_path):
    (tmp_path / "golden.jsonl").write_text(json.dumps({"id": "q1", "question": "how do things work", "expected_page_ids": ["1001"]}) + "\n")


def make(fake_calls=None):
    def mk(dsn, mode, *, acl, prefix=False):
        b, calls = fakes(acl)
        if fake_calls is not None:
            fake_calls.append(calls)
        return b
    return mk


@pytest.mark.parametrize("cmd", ["run", "ask"])
def test_run_and_ask_exit_2_with_no_output_when_the_snapshot_is_unusable(tmp_path, capsys, monkeypatch, cmd):
    monkeypatch.delenv("RETRIEVE_PRINCIPAL", raising=False)
    golden(tmp_path)
    calls = []
    argv = [cmd, "--data-dir", str(tmp_path), "--mode", "hybrid"] + (["a question"] if cmd == "ask" else [])
    assert main(argv, make_backends=make(calls)) == 2
    cap = capsys.readouterr()
    assert "missing" in cap.err and cap.out == ""
    assert not (tmp_path / "retrieval").exists()
    assert calls[0] == {"vector": [], "keyword": [], "rerank": []}


def test_run_writes_only_readable_pages_for_open_and_the_owner_sees_more(tmp_path, monkeypatch):
    monkeypatch.delenv("RETRIEVE_PRINCIPAL", raising=False)
    monkeypatch.setenv("ACL_PSEUDONYM_KEY", KEY)
    put_now(tmp_path)
    golden(tmp_path)

    def pages(*extra):
        assert main(["run", "--data-dir", str(tmp_path), "--mode", "hybrid", *extra], make_backends=make()) == 0
        rec = json.loads((tmp_path / "retrieval" / "results.jsonl").read_text())
        return {r["page_id"] for r in rec["ranked"]}

    assert pages() == {"1001", "1003"}
    assert pages("--principal", f"account:{OWNER}") == {"1001", "1002", "1003"}


def test_run_stamps_every_line_with_schema_v2_principal_ref_and_snapshot_synced_at(tmp_path, monkeypatch):
    monkeypatch.delenv("RETRIEVE_PRINCIPAL", raising=False)
    monkeypatch.setenv("ACL_PSEUDONYM_KEY", KEY)
    acl_path = put_now(tmp_path)
    (tmp_path / "golden.jsonl").write_text("".join(
        json.dumps({"id": qid, "question": "how do things work", "expected_page_ids": ["1001"]}) + "\n"
        for qid in ("q1", "q2")))

    assert main(["run", "--data-dir", str(tmp_path), "--mode", "hybrid",
                 "--principal", f"account:{OWNER}"], make_backends=make()) == 0

    expected_ref = principal_ref(parse_principal(f"account:{OWNER}"), KEY)
    expected_synced_at = json.loads(acl_path.read_text())["synced_at"]
    lines = [json.loads(x) for x in (tmp_path / "retrieval" / "results.jsonl").read_text().splitlines()]
    assert len(lines) == 2
    for line in lines:
        assert line["schema_version"] == 2
        assert line["principal_ref"] == expected_ref
        assert line["snapshot_synced_at"] == expected_synced_at


def test_principal_flag_overrides_env_and_bad_values_are_startup_errors(tmp_path, monkeypatch, capsys):
    put_now(tmp_path)
    monkeypatch.setenv("ACL_PSEUDONYM_KEY", KEY)
    monkeypatch.setenv("RETRIEVE_PRINCIPAL", f"account:{OWNER}")
    built = []

    def mk(dsn, mode, *, acl, prefix=False):
        built.append(acl)
        return fakes(acl)[0]

    assert main(["ask", "q", "--data-dir", str(tmp_path)], make_backends=mk) == 0
    assert built[-1].principal.account_id == OWNER  # from the env
    assert main(["ask", "q", "--data-dir", str(tmp_path), "--principal", "open"], make_backends=mk) == 0
    assert built[-1].principal.account_id is None  # the flag wins
    built.clear()
    monkeypatch.setenv("RETRIEVE_PRINCIPAL", "somebody")  # invalid: refuse to start before building anything
    assert main(["ask", "q", "--data-dir", str(tmp_path)], make_backends=mk) == 2 and built == []
    monkeypatch.setenv("RETRIEVE_PRINCIPAL", f"account:{OWNER}")
    monkeypatch.delenv("ACL_PSEUDONYM_KEY")  # non-open without a key
    assert main(["ask", "q", "--data-dir", str(tmp_path)], make_backends=mk) == 2 and built == []
    assert "ACL_PSEUDONYM_KEY" in capsys.readouterr().err
    assert main(["ask", "q", "--data-dir", str(tmp_path), "--principal", "open"], make_backends=mk) == 0  # open needs no key
    for bad in ("0", "-5", "abc", "nan", "inf"):
        monkeypatch.setenv("RETRIEVE_ACL_MAX_AGE_S", bad)
        assert main(["ask", "q", "--data-dir", str(tmp_path), "--principal", "open"], make_backends=mk) == 2


def test_default_principal_is_open_and_max_age_default_is_an_hour(tmp_path, monkeypatch):
    for k in ("RETRIEVE_PRINCIPAL", "RETRIEVE_ACL_MAX_AGE_S", "ACL_PSEUDONYM_KEY"):
        monkeypatch.delenv(k, raising=False)
    g = R.make_acl(tmp_path, None)
    assert g.principal.account_id is None and g.ref == "open" and g.max_age_s == 3600.0
    assert g.path == tmp_path / "acl" / "acl.json"


# --- logs and secrets

def test_logs_carry_principal_ref_and_never_the_account_id_or_chunk_text(tmp_path, caplog):
    put(tmp_path)
    g = guard(tmp_path, f"account:{OWNER}")
    b, _ = fakes(g)
    with caplog.at_level(logging.INFO, logger="retrieve"):
        retrieve("secret question words", b, "hybrid", request_id="req1")
    ref = principal_ref(parse_principal(f"account:{OWNER}"), KEY)
    assert f"principal_ref={ref}" in caplog.text and "retrieve.acl principal_ref=" in caplog.text
    assert "request_id=req1" in caplog.text and "allowed_pages=4" not in caplog.text and "allowed_pages=3" in caplog.text
    assert OWNER not in caplog.text and "chunk body text" not in caplog.text and "secret question" not in caplog.text
    assert KEY not in caplog.text


def test_open_principal_ref_is_open(tmp_path, caplog):
    put(tmp_path)
    with caplog.at_level(logging.INFO, logger="retrieve"):
        retrieve("q", fakes(guard(tmp_path))[0], "vector")
    assert "principal_ref=open" in caplog.text


def test_retrieve_never_reads_confluence_env(tmp_path, monkeypatch):
    src = Path(R.__file__).read_text()
    assert "CONFLUENCE" not in src  # static: the credential boundary is that retrieve has no such name in it
    put_now(tmp_path)
    golden(tmp_path)
    monkeypatch.setenv("CONFLUENCE_API_TOKEN", "test-not-a-token")
    seen = []

    class Env(dict):
        def get(self, k, *a):
            seen.append(k)
            return super().get(k, *a)

        def __getitem__(self, k):
            seen.append(k)
            return super().__getitem__(k)

        def __contains__(self, k):
            seen.append(k)
            return super().__contains__(k)

    monkeypatch.setattr(os, "environ", Env(os.environ))
    assert main(["run", "--data-dir", str(tmp_path), "--principal", "open"], make_backends=make()) == 0
    assert seen and not [k for k in seen if str(k).startswith("CONFLUENCE")]


def test_traced_search_inputs_stay_ids_only_and_carry_only_a_page_count():
    got = R._vector_or_keyword_inputs({"question": "q", "k": 30, "allowed": frozenset({"1001", "1002"})})
    assert got == {"k": 30, "allowed_pages": 2}


# --- the snapshot contract round trip (real acl_snapshot.v1 documents)

def test_allowed_set_round_trips_real_snapshot_fixtures(tmp_path):
    data = snapshot(groups={"grp-a": {"members": ["test-alice"]}})
    data["pages"]["1003"]["read_levels"] = [[{"type": "group", "id": "grp-a"}]]
    check(data, "acl_snapshot.v1")
    put(tmp_path, data)
    assert guard(tmp_path).current().allowed == frozenset({"1001"})
    assert guard(tmp_path, f"account:{OWNER}").current().allowed == frozenset({"1001", "1002"})
    assert guard(tmp_path, "account:test-alice").current().allowed == frozenset({"1001", "1003"})
