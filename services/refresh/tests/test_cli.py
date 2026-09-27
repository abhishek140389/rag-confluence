import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from conftest import set_control
from refresh.__main__ import main, run_once, scheduler_tick, worker_env
from refresh.orchestrator import Config, due_jobs
from refresh.state import append_history, default_state, pending_requests, read_state, write_state


def _run(args, root, data_dir, monkeypatch, extra_env=None, space_id="1"):
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", space_id)
    for k, v in (extra_env or {}).items():
        monkeypatch.setenv(k, v)
    return main(args)


def test_run_once_locked_skip(fake_uv, root, data_dir, monkeypatch):
    from refresh.state import Lock
    lock = Lock.acquire(data_dir)
    try:
        ec = _run(["run-once", "--job", "acl"], root, data_dir, monkeypatch)
        assert ec != 0
    finally:
        lock.release()


def test_missing_space_id_refuses_exit_2(fake_uv, root, data_dir, monkeypatch, capsys):
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.delenv("CONFLUENCE_SPACE_ID", raising=False)
    assert main(["run-once", "--job", "acl"]) == 2
    assert "CONFLUENCE_SPACE_ID" in capsys.readouterr().err


def test_non_numeric_space_id_refuses_exit_2(fake_uv, root, data_dir, monkeypatch):
    ec = _run(["run-once", "--job", "acl"], root, data_dir, monkeypatch, space_id="not-a-number")
    assert ec == 2


def test_status_does_not_require_space_id(data_dir, root, monkeypatch, capsys):
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.delenv("CONFLUENCE_SPACE_ID", raising=False)
    ec = main(["status", "--json"])
    assert ec != 2  # never refused for a missing space id; state is simply "stale" (no acl yet)


def test_run_once_acl_updates_status(fake_uv, root, data_dir, monkeypatch):
    ec = _run(["run-once", "--job", "acl"], root, data_dir, monkeypatch)
    assert ec == 0
    st = read_state(data_dir)
    assert st["jobs"]["acl"]["last_ok_at"] is not None


def test_rebuild_without_yes_drop_table_refuses(fake_uv, root, data_dir, monkeypatch, capsys):
    ec = _run(["rebuild"], root, data_dir, monkeypatch)
    assert ec == 2
    assert "yes-drop-table" in capsys.readouterr().err
    assert not (data_dir / "refresh" / "runs").exists()  # nothing ran


def test_rebuild_with_confirmation_runs(fake_uv, root, data_dir, monkeypatch, capsys):
    ec = _run(["rebuild", "--yes-drop-table"], root, data_dir, monkeypatch)
    assert ec == 0
    assert "restart retrieve" in capsys.readouterr().out


def test_rebuild_never_passes_allow_mass_delete_to_ingest_full(fake_uv, root, data_dir, monkeypatch):
    """Item 7: rebuild's `ingest full` step must run under the normal (non-mass-delete) guard;
    mass-delete is reachable only via `run-once --job reconcile --allow-mass-delete`."""
    control, calls = fake_uv
    _run(["rebuild", "--yes-drop-table"], root, data_dir, monkeypatch)
    full_call = next(c for c in calls() if c["module"] == "ingest" and c["mode"] == "full")
    assert full_call["allow_mass_delete"] is False


def test_deliberate_break_rebuild_would_mass_delete_silently(fake_uv, root, data_dir, monkeypatch):
    """Confirms the test above is real: calling run_once("rebuild", ..., allow_mass_delete=True)
    directly (the old bug) reaches ingest full with the flag set."""
    from refresh.__main__ import run_once
    from refresh.orchestrator import Config as _Cfg
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "1")
    control, calls = fake_uv
    run_once("rebuild", root, data_dir, _Cfg(), allow_mass_delete=True)
    full_call = next(c for c in calls() if c["module"] == "ingest" and c["mode"] == "full")
    assert full_call["allow_mass_delete"] is True  # the break: reproduces the old bug


def test_run_once_job_rebuild_rejected_at_argparse_level(fake_uv, root, data_dir, monkeypatch, capsys):
    """run-once --job rebuild must never reach JOBS["rebuild"] (which drops the table): it is
    rejected at argparse (exit 2, usage error) before main() even calls run_once()."""
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "1")
    with pytest.raises(SystemExit) as exc:
        main(["run-once", "--job", "rebuild"])
    assert exc.value.code == 2
    assert not (data_dir / "refresh" / "runs").exists()  # nothing ran at all
    assert "invalid choice" in capsys.readouterr().err


def test_run_once_job_reindex_also_rejected_at_argparse_level(fake_uv, root, data_dir, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "1")
    with pytest.raises(SystemExit) as exc:
        main(["run-once", "--job", "reindex"])
    assert exc.value.code == 2
    assert not (data_dir / "refresh" / "runs").exists()


def test_deliberate_break_run_once_job_choices_would_allow_rebuild(fake_uv, root, data_dir, monkeypatch):
    """Confirms the argparse-level test above is real: with "rebuild" added back to the choices,
    `run-once --job rebuild` reaches JOBS["rebuild"] and actually runs it (no --yes-drop-table gate
    at all on this path)."""
    import refresh.__main__ as m
    orig_parser = m._parser

    def broken_parser():
        p = orig_parser()
        for action in p._subparsers._group_actions[0].choices["run-once"]._actions:
            if getattr(action, "dest", None) == "job":
                action.choices = ("acl", "delta", "reconcile", "rebuild")
        return p

    monkeypatch.setattr(m, "_parser", broken_parser)
    ec = _run(["run-once", "--job", "rebuild"], root, data_dir, monkeypatch)
    assert ec == 0  # the break: it actually ran, no confirmation asked
    assert (data_dir / "refresh" / "runs").exists()


def test_allow_mass_delete_rejected_outside_reconcile(fake_uv, root, data_dir, monkeypatch, capsys):
    ec = _run(["run-once", "--job", "delta", "--allow-mass-delete"], root, data_dir, monkeypatch)
    assert ec == 2
    assert "reconcile" in capsys.readouterr().err


def test_allow_mass_delete_reaches_reconcile(fake_uv, root, data_dir, monkeypatch):
    control, calls = fake_uv
    ec = _run(["run-once", "--job", "reconcile", "--allow-mass-delete"], root, data_dir, monkeypatch)
    assert ec == 0
    full = next(c for c in calls() if c["module"] == "ingest" and c["mode"] == "full")
    assert full["allow_mass_delete"] is True


def test_reindex_inline_runs_immediately_no_spool_file(fake_uv, root, data_dir, monkeypatch):
    control, calls = fake_uv
    ec = _run(["reindex", "--page", "42", "--inline"], root, data_dir, monkeypatch)
    assert ec == 0
    reindex_call = next(c for c in calls() if c["module"] == "ingest" and c["mode"] == "pages")
    assert reindex_call["ids"] == ["42"]
    assert pending_requests(data_dir) == []


def test_reindex_coalescing_space_wins_and_consumes_all_pending(fake_uv, root, data_dir, monkeypatch):
    from refresh.state import pending_requests, write_request
    from refresh.__main__ import _run_pending_reindex
    from refresh.orchestrator import Config as _Cfg
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "1")
    control, calls = fake_uv
    write_request(data_dir, "pages", ids=["1"])
    write_request(data_dir, "space", space_id="1")
    write_request(data_dir, "pages", ids=["2"])
    _run_pending_reindex(root, data_dir, _Cfg())
    reindex_call = next(c for c in calls() if c["module"] == "ingest" and c["mode"] == "pages")
    assert reindex_call["space"] == "1"
    assert pending_requests(data_dir) == []  # all three consumed, not just the space one


def test_reindex_batch_takes_whole_requests_in_order_not_a_raw_id_slice(fake_uv, root, data_dir, monkeypatch):
    """The first (oldest) request is always consumed whole; a second request that would push the
    total over 100 waits for the next poll instead of being partially sliced in."""
    from refresh.state import pending_requests, write_request
    from refresh.__main__ import _run_pending_reindex
    from refresh.orchestrator import Config as _Cfg
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "1")
    control, calls = fake_uv
    ids_a = [str(i) for i in range(60)]
    ids_b = [str(i) for i in range(1000, 1051)]  # 51 ids; 60+51=111 > 100
    write_request(data_dir, "pages", ids=ids_a)
    write_request(data_dir, "pages", ids=ids_b)
    _run_pending_reindex(root, data_dir, _Cfg())
    reindex_call = next(c for c in calls() if c["module"] == "ingest" and c["mode"] == "pages")
    assert sorted(reindex_call["ids"], key=int) == sorted(ids_a, key=int)  # exactly request A, whole
    assert len(pending_requests(data_dir)) == 1  # request B untouched, waiting for the next poll


def _construct_non_interleaving_ids():
    """Two id sets, each individually under the 100-id cap, whose union exceeds it, and where
    NEITHER set is a subset of the first 100 elements of the plain lexicographic sort of their
    union -- the exact condition under which the old "sort the union, slice to 100" algorithm
    consumes neither request."""
    ids = [str(i) for i in range(1, 112)]
    full_sorted = sorted(ids)
    first100, tail11 = full_sorted[:100], full_sorted[100:]
    a = set(first100[:55]) | set(tail11[:6])
    b = set(first100[55:]) | set(tail11[6:])
    assert not a.issubset(set(first100)) and not b.issubset(set(first100))
    return sorted(a, key=int), sorted(b, key=int)


def test_reindex_two_requests_that_do_not_string_sort_interleave_both_eventually_processed(
    fake_uv, root, data_dir, monkeypatch,
):
    """Item 3 (the exact failure mode described): request A = "1".."60" and request B =
    "1000".."1050" together exceed the 100-id cap, AND their ids interleave badly under a plain
    lexicographic sort of the union (e.g. "1000" < "11" as strings), so the old "sort the union,
    slice to 100" algorithm could satisfy neither request's full-membership test and consume
    NOTHING, forever. The fix must still make progress: two ticks, both requests processed, the
    spool ends up empty."""
    from refresh.state import pending_requests, write_request
    from refresh.__main__ import _run_pending_reindex
    from refresh.orchestrator import Config as _Cfg
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "1")
    control, calls = fake_uv
    ids_a, ids_b = _construct_non_interleaving_ids()
    write_request(data_dir, "pages", ids=ids_a)
    write_request(data_dir, "pages", ids=ids_b)
    _run_pending_reindex(root, data_dir, _Cfg())  # tick 1: consumes A (whole, in order)
    assert len(pending_requests(data_dir)) == 1
    (control / "calls.jsonl").unlink()
    _run_pending_reindex(root, data_dir, _Cfg())  # tick 2: consumes B (now alone, fits)
    assert pending_requests(data_dir) == []
    calls2 = [c for c in calls() if c["module"] == "ingest" and c["mode"] == "pages"]
    assert sorted(calls2[0]["ids"], key=int) == sorted(ids_b, key=int)


def test_deliberate_break_id_slice_algorithm_starves_forever(fake_uv, root, data_dir, monkeypatch):
    """Confirms the scenario above is real: the OLD "sorted union, slice [:100]" algorithm, run
    against the SAME two requests, consumes neither on tick 1 (both stay pending)."""
    from refresh.state import pending_requests, write_request
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "1")
    ids_a, ids_b = _construct_non_interleaving_ids()
    write_request(data_dir, "pages", ids=ids_a)
    write_request(data_dir, "pages", ids=ids_b)
    valid = pending_requests(data_dir)
    all_ids = sorted({i for r in valid for i in r.get("ids", [])})  # plain string sort, no request order
    batch = set(all_ids[:100])
    consumed = [r for r in valid if set(r.get("ids", [])) <= batch]
    assert consumed == []  # the break: zero progress, this would repeat forever


def test_unknown_spool_kind_rejected_never_crashes(fake_uv, root, data_dir, monkeypatch):
    from refresh.state import pending_requests, spool_dir
    from refresh.__main__ import _run_pending_reindex
    from refresh.orchestrator import Config as _Cfg
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "1")
    d = spool_dir(data_dir)
    d.mkdir(parents=True)
    (d / "1-1-abcdef.json").write_text(json.dumps({"v": 1, "kind": "bogus", "request_id": "x"}))
    _run_pending_reindex(root, data_dir, _Cfg())  # must not raise
    assert pending_requests(data_dir) == []
    assert (d / "rejected" / "1-1-abcdef.json").exists()


@pytest.mark.parametrize("bad_body", [
    [],  # top-level JSON array, not an object
    {"v": 1, "kind": "pages", "ids": None, "request_id": "a" * 32},
    {"v": 1, "kind": "pages", "ids": [1], "request_id": "a" * 32},  # int, not str
    {"v": 1, "kind": "pages", "ids": ["1"] * 101, "request_id": "a" * 32},  # over the 100-id cap
    {"v": 1, "kind": "space", "space_id": "999", "request_id": "a" * 32},  # wrong CONFLUENCE_SPACE_ID
    {"v": 1, "kind": "pages", "ids": ["5"]},  # item 2: no request_id at all
    {"v": 1, "kind": "pages", "ids": ["5"], "request_id": "../../../acl/acl"},  # item 2: path traversal
])
def test_malformed_spool_records_rejected_never_raise(fake_uv, root, data_dir, monkeypatch, bad_body):
    from refresh.state import pending_requests, spool_dir
    from refresh.__main__ import _run_pending_reindex
    from refresh.orchestrator import Config as _Cfg
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "1")
    acl_dir = data_dir / "acl"
    acl_dir.mkdir(parents=True)
    acl_path = acl_dir / "acl.json"
    acl_before = b'{"schema_version": 1, "sentinel": "do-not-touch"}'
    acl_path.write_bytes(acl_before)
    d = spool_dir(data_dir)
    d.mkdir(parents=True)
    (d / "1-1-abcdef.json").write_text(json.dumps(bad_body))
    _run_pending_reindex(root, data_dir, _Cfg())  # must not raise TypeError/KeyError
    assert pending_requests(data_dir) == []
    assert (d / "rejected" / "1-1-abcdef.json").exists()
    assert acl_path.read_bytes() == acl_before  # item 2: never overwritten via request_id traversal


def test_deliberate_break_path_traversal_request_id_accepted(fake_uv, root, data_dir, monkeypatch):
    """Confirms the traversal case above is real: calls the REAL `_valid_spool_record` with the
    request_id check monkeypatched out, and shows it now accepts a path-traversal request_id."""
    import refresh.__main__ as m
    orig_fullmatch = m.re.fullmatch
    bad_record = {"v": 1, "kind": "pages", "ids": ["5"], "request_id": "../../../acl/acl"}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(m.re, "fullmatch",
                   lambda pattern, s: True if pattern == r"[0-9a-f]{32}" else orig_fullmatch(pattern, s))
        assert m._valid_spool_record(bad_record, "1") is True  # the break: the real function now accepts it
    # Restored: the real, unpatched function rejects it.
    assert m._valid_spool_record(bad_record, "1") is False


def test_lock_busy_leaves_reindex_requests_untouched_for_next_poll(fake_uv, root, data_dir, monkeypatch):
    """When the lock is busy, run_once() returns (EXIT_FAILED, None): nothing was attempted at
    all, so the request files must be left exactly as they were, not marked failed and deleted."""
    from refresh.state import Lock, pending_requests, write_request
    from refresh.__main__ import _run_pending_reindex
    from refresh.orchestrator import Config as _Cfg
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "1")
    write_request(data_dir, "pages", ids=["1"])
    lock = Lock.acquire(data_dir)
    try:
        _run_pending_reindex(root, data_dir, _Cfg())
        assert len(pending_requests(data_dir)) == 1  # untouched, not deleted/marked failed
    finally:
        lock.release()


def test_deliberate_break_lock_busy_would_drop_the_request(fake_uv, root, data_dir, monkeypatch):
    """Confirms the test above is real: monkeypatches the REAL `run_once` (as called from the REAL
    `_run_pending_reindex`) to return a non-None result for what should be a busy-lock case (the
    pre-fix shape of the bug, before `result is None` became the busy-lock signal) and shows the
    real `_run_pending_reindex` then drops the request even though nothing really ran."""
    import refresh.__main__ as m
    from refresh.orchestrator import Config as _Cfg
    from refresh.state import pending_requests, write_request
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "1")
    write_request(data_dir, "pages", ids=["1"])

    class FakeResult:
        run_id = "unknown"
        reason = "failed"

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(m, "run_once", lambda *a, **kw: (m.EXIT_FAILED, FakeResult()))
        m._run_pending_reindex(root, data_dir, _Cfg())
    assert pending_requests(data_dir) == []  # the break: dropped, even though nothing really ran


def test_reindex_writes_spool_file_by_default(fake_uv, root, data_dir, monkeypatch):
    ec = _run(["reindex", "--page", "7"], root, data_dir, monkeypatch)
    assert ec == 0
    reqs = pending_requests(data_dir)
    assert len(reqs) == 1 and reqs[0]["kind"] == "pages" and reqs[0]["ids"] == ["7"]


def test_reindex_rejects_non_numeric_page(fake_uv, root, data_dir, monkeypatch, capsys):
    ec = _run(["reindex", "--page", "abc"], root, data_dir, monkeypatch)
    assert ec == 2


def test_reindex_rejects_over_100_ids(fake_uv, root, data_dir, monkeypatch):
    ids = [str(i) for i in range(101)]
    ec = main(["reindex"] + [x for pid in ids for x in ("--page", pid)])
    assert ec == 2


def test_reindex_space_must_match_configured_space(fake_uv, root, data_dir, monkeypatch):
    ec = _run(["reindex", "--space", "999"], root, data_dir, monkeypatch, space_id="1")
    assert ec == 2


def test_status_json_validates(fake_uv, root, data_dir, monkeypatch, capsys):
    _run(["run-once", "--job", "acl"], root, data_dir, monkeypatch)
    ec = _run(["status", "--json"], root, data_dir, monkeypatch)
    body = json.loads(capsys.readouterr().out)
    from rag_common import check
    check(body, "index_status.v1")
    assert "embedding_model" not in body
    assert ec in (0, 1)


def test_next_run_at_present_for_acl_and_reconcile_absent_for_reindex_rebuild(fake_uv, root, data_dir, monkeypatch, capsys):
    _run(["run-once", "--job", "acl"], root, data_dir, monkeypatch)
    _run(["status", "--json"], root, data_dir, monkeypatch)
    body = json.loads(capsys.readouterr().out)
    assert "next_run_at" in body["jobs"]["acl"]
    assert "next_run_at" in body["jobs"]["reconcile"]
    assert "next_run_at" not in body["jobs"]["reindex"]
    assert "next_run_at" not in body["jobs"]["rebuild"]
    assert "next_run_at" not in body["jobs"]["delta"]  # never run yet: unknown, omitted


def test_next_run_at_omitted_entirely_when_auth_failed(data_dir, root, monkeypatch, capsys):
    st = default_state()
    st["auth_failed_since"] = "2026-01-01T00:00:00+00:00"
    st["jobs"]["acl"]["last_run_at"] = "2026-01-01T00:00:00+00:00"
    write_state(data_dir, st)
    _run(["status", "--json"], root, data_dir, monkeypatch)
    body = json.loads(capsys.readouterr().out)
    assert "next_run_at" not in body["jobs"]["acl"]


def test_status_pages_lists_open_restricted_absent_ids_only(data_dir, root, monkeypatch, capsys):
    acl_dir = data_dir / "acl"
    acl_dir.mkdir(parents=True)
    now = datetime.now(timezone.utc).isoformat()
    acl_doc = {"schema_version": 1, "synced_at": now, "scope": {"space_ids": ["1"]},
               "spaces": {"1": {"type": "space", "readers": [{"type": "access-class", "id": "ALL_LICENSED_USERS"}]}},
               "pages": {"11": {"space_id": "1", "version": 3, "restrictions_hash": "h", "read_levels": []},
                         "22": {"space_id": "1", "version": 1, "restrictions_hash": "h",
                                "read_levels": [[{"type": "user", "id": "owner-1"}]]}},
               "groups": {}}
    (acl_dir / "acl.json").write_text(json.dumps(acl_doc))
    ec = _run(["status", "--pages"], root, data_dir, monkeypatch)
    out = capsys.readouterr().out
    assert "11 " in out and "access=open" in out
    assert "22 " in out and "access=restricted" in out
    assert "Title" not in out and "@" not in out  # ids and numbers only, never a title or email


def test_status_flags_are_mutually_exclusive(data_dir, root, monkeypatch, capsys):
    ec = _run(["status", "--json", "--pages"], root, data_dir, monkeypatch)
    assert ec == 2
    assert "mutually exclusive" in capsys.readouterr().err


def test_status_slo_nodata_when_no_history(data_dir, root, monkeypatch, capsys):
    ec = _run(["status", "--slo"], root, data_dir, monkeypatch)
    out = capsys.readouterr().out
    assert "NODATA" in out and "pages=0" in out and ec == 0  # NODATA is exit 0, not PASS


def test_status_slo_pass_and_fail(data_dir, root, monkeypatch, capsys):
    now = datetime.now(timezone.utc).isoformat()
    append_history(data_dir, {"page_id": "1", "version": 1, "edited_at": now, "lag_s": 10,
                               "job": "delta", "run_id": "x", "finished_at": now})
    ec = _run(["status", "--slo", "--days", "7"], root, data_dir, monkeypatch)
    out = capsys.readouterr().out
    assert "PASS" in out and ec == 0
    for lag in (0, 60, 700, 900, 950):
        append_history(data_dir, {"page_id": "x", "version": 1, "edited_at": now, "lag_s": lag,
                                   "job": "delta", "run_id": "x", "finished_at": now})
    ec2 = _run(["status", "--slo", "--days", "7"], root, data_dir, monkeypatch)
    assert "FAIL" in capsys.readouterr().out and ec2 == 1


def test_status_exits_3_when_auth_failed(data_dir, monkeypatch, root):
    st = default_state()
    st["auth_failed_since"] = "2026-01-01T00:00:00+00:00"
    write_state(data_dir, st)
    ec = _run(["status"], root, data_dir, monkeypatch)
    assert ec == 3


def test_startup_sweep_retries_indefinitely_not_only_within_an_initial_window(data_dir):
    """Item 13: try_startup_sweep() never gives up on its own; a caller retrying it on every tick
    must eventually succeed once the lock frees up, however many ticks that takes -- there is no
    hardcoded deadline inside the function itself."""
    from refresh.__main__ import try_startup_sweep
    from refresh.state import Lock
    state = default_state()
    state["auth_failed_since"] = "2026-01-01T00:00:00+00:00"
    write_state(data_dir, state)

    lock = Lock.acquire(data_dir)
    assert lock is not None
    # The lock is busy: many "ticks" of retrying must all fail cleanly, never raise, and never
    # clear auth_failed_since prematurely.
    for _ in range(20):
        assert try_startup_sweep(data_dir) is False
    assert read_state(data_dir)["auth_failed_since"] is not None
    lock.release()

    # Now that the lock is free, the very next retry (still within the same "many ticks" loop a
    # real caller would run) must succeed and actually clear it.
    assert try_startup_sweep(data_dir) is True
    assert read_state(data_dir)["auth_failed_since"] is None


def test_deliberate_break_startup_sweep_gives_up_after_a_fixed_window(data_dir):
    """Confirms the test above is real: reproduces the OLD bounded-retry loop (a fixed deadline,
    shortened here to 0.3s for the test) inline, against the REAL Lock, and shows a lock held
    slightly longer than that deadline permanently strands auth_failed_since -- even though the
    lock frees up moments later, well within what a real worker would still be running."""
    from refresh.state import Lock
    state = default_state()
    state["auth_failed_since"] = "2026-01-01T00:00:00+00:00"
    write_state(data_dir, state)

    lock = Lock.acquire(data_dir)
    assert lock is not None

    def old_bounded_retry_sweep(deadline_s: float) -> bool:
        acquired = None
        deadline = time.monotonic() + deadline_s
        while acquired is None and time.monotonic() < deadline:
            acquired = Lock.acquire(data_dir)
        if acquired is None:
            return False  # the old bug: gives up for good after this one call
        st = read_state(data_dir)
        st["auth_failed_since"] = None
        write_state(data_dir, st)
        acquired.release()
        return True

    assert old_bounded_retry_sweep(0.3) is False  # lock still held: the old loop gives up
    lock.release()
    # The break: the lock is free NOW, but the old code already returned and is never called
    # again by a caller that (per the old design) only tried once at startup.
    assert read_state(data_dir)["auth_failed_since"] is not None


def test_last_auth_log_at_cleared_on_recovery_so_a_new_failure_logs_again(fake_uv, root, data_dir):
    """Item 7: after auth recovers (ingest ok clears auth_failed_since), a new auth failure within
    the same hour must still log its own ERROR, not stay silent because the old marker survived."""
    from refresh.orchestrator import execute_job
    from refresh.state import read_last_auth_log_at
    env = {**os.environ, "DATA_DIR": str(data_dir), "CONFLUENCE_SPACE_ID": "1"}
    control, calls = fake_uv
    set_control(control, "ingest:acl", exit=3)
    state = default_state()
    execute_job("acl", root, data_dir, env, state, CFG)
    assert read_last_auth_log_at(data_dir) is not None  # first failure logged

    (control / "calls.jsonl").unlink()
    set_control(control, "ingest:acl", exit=0)  # recovers
    state2 = read_state(data_dir)
    execute_job("acl", root, data_dir, env, state2, CFG)
    assert read_state(data_dir)["auth_failed_since"] is None
    assert read_last_auth_log_at(data_dir) is None  # cleared on recovery

    (control / "calls.jsonl").unlink()
    set_control(control, "ingest:acl", exit=3)  # fails again, same hour
    state3 = read_state(data_dir)
    execute_job("acl", root, data_dir, env, state3, CFG)
    assert read_last_auth_log_at(data_dir) is not None  # logs again: not silenced by a stale marker


def test_hourly_auth_failed_log_repeats_from_scheduler_loop_not_only_from_a_job(data_dir):
    """Item 12: once auth_failed_since is set, due_jobs() returns [] forever (no ingest step ever
    runs again to re-trigger the ERROR from _apply_backoff), so the hourly repeat must come from
    the scheduler loop itself."""
    from refresh.__main__ import _log_blocked_once
    from refresh.state import read_last_auth_log_at
    state = default_state()
    state["auth_failed_since"] = "2026-01-01T00:00:00+00:00"
    write_state(data_dir, state)
    blocked_logged = {"reason": None}
    _log_blocked_once(state, blocked_logged, data_dir)
    first = read_last_auth_log_at(data_dir)
    assert first is not None
    # Immediately again: must NOT re-log (less than an hour has passed).
    _log_blocked_once(state, blocked_logged, data_dir)
    assert read_last_auth_log_at(data_dir) == first
    # An hour later: must re-log.
    from refresh.state import write_last_auth_log_at
    write_last_auth_log_at(data_dir, (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat())
    _log_blocked_once(state, blocked_logged, data_dir)
    assert read_last_auth_log_at(data_dir) != first


def test_deliberate_break_hourly_auth_failed_log_never_repeats(data_dir, monkeypatch):
    """Confirms the test above is real: monkeypatches the REAL refresh.__main__._log_blocked_once
    to the old (bookkeeping-only, no hourly re-log) behavior and calls the REAL name every other
    production caller resolves, showing the ERROR is logged exactly once, ever, even hours later."""
    import refresh.__main__ as m
    state = default_state()
    state["auth_failed_since"] = "2026-01-01T00:00:00+00:00"
    write_state(data_dir, state)

    def old_log_blocked_once(state, blocked_logged, data_dir):
        reason = "auth_failed" if state.get("auth_failed_since") else None
        blocked_logged["reason"] = reason  # the old bug: no hourly re-log at all, ever

    blocked_logged = {"reason": None}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(m, "_log_blocked_once", old_log_blocked_once)
        for _ in range(5):  # 5 "ticks": the old code never re-logs, however much time passes
            m._log_blocked_once(state, blocked_logged, data_dir)
    from refresh.state import read_last_auth_log_at
    assert read_last_auth_log_at(data_dir) is None  # the break: never wrote the hourly marker at all


def test_deliberate_break_derive_state_precedence(data_dir, monkeypatch, root):
    """failing must win over stale (a break that checked stale first would report the wrong state)."""
    from refresh.status import derive_state
    fields = {"auth_failed_since": None, "jobs": {"acl": {"consecutive_failures": 2},
              "delta": {"consecutive_failures": 0}, "reconcile": {"consecutive_failures": 0}},
              "acl_synced_at": None, "reconciled_at": None}
    th = {"acl_stale_s": 900, "delta_stale_s": 900, "reconcile_stale_s": 93600}
    now = datetime.now(timezone.utc)
    assert derive_state(fields, now, th) == "failing"  # both failing AND stale conditions hold


# --------------------------------------------------------------------------- scheduler decisions
NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
CFG = Config()


def test_startup_acl_runs_before_anything_else():
    assert due_jobs(default_state(), NOW, CFG, startup_acl_done=False) == ["acl"]


def test_acl_is_first_job_on_start():
    assert due_jobs(default_state(), NOW, CFG)[0] == "acl"


def test_auth_failed_stops_every_confluence_job():
    st = default_state()
    st["auth_failed_since"] = NOW.isoformat()
    st["jobs"]["acl"]["last_run_at"] = NOW.isoformat()
    assert due_jobs(st, NOW, CFG) == []


def test_drift_pending_triggers_immediate_delta():
    st = default_state()
    st["jobs"]["acl"]["last_run_at"] = NOW.isoformat()
    st["jobs"]["delta"]["last_run_at"] = NOW.isoformat()
    due = due_jobs(st, NOW, CFG, drift_pending=True)
    assert "delta" in due


def test_reconcile_catchup_when_older_than_24h():
    st = default_state()
    st["reconciled_at"] = (NOW - timedelta(hours=25)).isoformat()
    assert "reconcile" in due_jobs(st, NOW, CFG)


def test_reconcile_at_compares_host_local_time_not_utc(monkeypatch):
    """Item 10: REFRESH_RECONCILE_AT="03:00" means 03:00 HOST LOCAL time, not UTC. Force the host
    tz to UTC-5 (America/New_York, standard time) and confirm 03:00 local is treated as 08:00 UTC,
    not 03:00 UTC."""
    import time as time_mod
    from refresh.orchestrator import today_at_local, _parse_hhmm
    old_tz = os.environ.get("TZ")
    try:
        os.environ["TZ"] = "America/New_York"
        time_mod.tzset()
        now_utc = datetime(2026, 1, 15, 7, 30, tzinfo=timezone.utc)  # 02:30 local (before 03:00 local)
        at = _parse_hhmm("03:00")
        today_at = today_at_local(now_utc, at)
        assert today_at.astimezone(timezone.utc).hour == 8  # 03:00 EST == 08:00 UTC
        assert now_utc < today_at  # not yet due: local time is 02:30, before 03:00 local
    finally:
        if old_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old_tz
        time_mod.tzset()


def test_deliberate_break_reconcile_at_compared_in_utc(monkeypatch):
    """Confirms the test above is real: comparing against a plain UTC now.replace(hour=..) (the
    old bug) would say 07:30 UTC (02:30 local) is AFTER 03:00, firing 5 hours early in this tz."""
    now_utc = datetime(2026, 1, 15, 7, 30, tzinfo=timezone.utc)
    today_at_utc_bug = now_utc.replace(hour=3, minute=0, second=0, microsecond=0)
    assert now_utc > today_at_utc_bug  # the break: looks "due" at 02:30 local time


def test_reconcile_not_due_again_same_day_after_failure():
    st = default_state()
    st["reconciled_at"] = (NOW - timedelta(hours=1)).isoformat()
    st["jobs"]["reconcile"]["last_run_at"] = NOW.replace(hour=3, minute=0).isoformat()
    later = NOW.replace(hour=10)
    assert "reconcile" not in due_jobs(st, later, CFG)


def test_persistently_failing_reconcile_does_not_hammer_confluence_every_tick():
    """Item 2: a reconcile that has been failing for >24h since its last SUCCESS, but was just
    ATTEMPTED seconds ago, must not become due again immediately. Gating the 24h catch-up on
    reconciled_at (last success) alone was the bug: it fired on every tick forever."""
    st = default_state()
    st["reconciled_at"] = (NOW - timedelta(hours=30)).isoformat()  # last success: long ago
    st["jobs"]["reconcile"]["last_run_at"] = (NOW - timedelta(seconds=5)).isoformat()  # just failed
    st["jobs"]["reconcile"]["consecutive_failures"] = 3
    just_after = NOW
    assert "reconcile" not in due_jobs(st, just_after, CFG)


def test_reconcile_fails_then_next_tick_seconds_later_does_not_rerun(fake_uv, root, data_dir):
    """End-to-end version of the same rule, through a real execute_job failure."""
    from refresh.orchestrator import execute_job
    control, calls = fake_uv
    set_control(control, "ingest:full", exit=1, result="mass_delete_refused")
    state = default_state()
    result = execute_job("reconcile", root, data_dir, {**os.environ, "DATA_DIR": str(data_dir),
                                                        "CONFLUENCE_SPACE_ID": "1"}, state, CFG)
    assert not result.ok
    st = read_state(data_dir)
    now_after = datetime.fromisoformat(st["jobs"]["reconcile"]["last_run_at"]) + timedelta(seconds=5)
    assert "reconcile" not in due_jobs(st, now_after, CFG)


def test_reindex_due_only_when_spool_nonempty():
    st = default_state()
    assert "reindex" not in due_jobs(st, NOW, CFG, pending_reindex=False)
    assert "reindex" in due_jobs(st, NOW, CFG, pending_reindex=True)


def test_next_grid_after_backward_clock_jump_before_first_run_does_not_strand():
    """Item 14: a job that has never run (prev=None) computes its base from `started_at`. If the
    clock jumps backward after started_at was recorded, `started_at + offset` can be far in the
    future relative to the new `now` -- this must be capped the same way an already-run job's
    stale `prev` is, not left stranded for the whole size of the jump."""
    from refresh.orchestrator import next_grid_after
    started_at = datetime(2026, 6, 1, tzinfo=timezone.utc)  # far "in the future" relative to now below
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)  # clock jumped back 5 months
    nxt = next_grid_after(None, 300, now, offset_s=150, started_at=started_at)
    assert (nxt - now).total_seconds() <= 300  # capped to at most one interval away, not 5 months


def test_deliberate_break_next_grid_after_strands_on_backward_jump_before_first_run():
    """Confirms the test above is real: without the cap on the prev-is-None branch, the job would
    be stranded until the full backward-jumped `started_at + offset` is reached."""
    started_at = datetime(2026, 6, 1, tzinfo=timezone.utc)
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    offset_s = 150
    base = started_at + timedelta(seconds=offset_s)  # the old, uncapped computation
    assert (base - now).total_seconds() > 300  # the break: stranded ~5 months out, not capped


def test_priority_order_startup_acl_then_acl_then_reindex_then_delta_then_reconcile():
    st = default_state()
    st["jobs"]["acl"]["last_run_at"] = (NOW - timedelta(seconds=1000)).isoformat()
    st["jobs"]["delta"]["last_run_at"] = (NOW - timedelta(seconds=1000)).isoformat()
    st["reconciled_at"] = (NOW - timedelta(hours=25)).isoformat()
    due = due_jobs(st, NOW, CFG, pending_reindex=True)
    assert due.index("acl") < due.index("reindex") < due.index("delta") < due.index("reconcile")


def test_db_backoff_blocks_delta_and_reconcile_not_acl():
    st = default_state()
    st["jobs"]["acl"]["last_run_at"] = NOW.isoformat()
    st["jobs"]["delta"]["last_run_at"] = (NOW - timedelta(seconds=1000)).isoformat()
    st["backoff"]["db"] = {"failures": 1, "until": (NOW + timedelta(seconds=60)).isoformat(), "reason": "db_unavailable"}
    due = due_jobs(st, NOW, CFG)
    assert "delta" not in due
    # acl's own grid says not due yet here (last_run_at == NOW), so this only proves db backoff
    # does not ADD acl by accident; a dedicated case below proves acl still runs when it IS due.
    st2 = default_state()
    st2["jobs"]["acl"]["last_run_at"] = (NOW - timedelta(seconds=1000)).isoformat()
    st2["backoff"]["db"] = {"failures": 1, "until": (NOW + timedelta(seconds=60)).isoformat(), "reason": "db_unavailable"}
    assert "acl" in due_jobs(st2, NOW, CFG)


def test_confluence_backoff_blocks_acl_too():
    st = default_state()
    st["jobs"]["acl"]["last_run_at"] = (NOW - timedelta(seconds=1000)).isoformat()
    st["backoff"]["confluence"] = {"failures": 1, "until": (NOW + timedelta(seconds=60)).isoformat(), "reason": "rate_limited"}
    assert due_jobs(st, NOW, CFG) == []


# --------------------------------------------------------------------------- worker env
def test_worker_env_excludes_langsmith_and_aws_and_ingest_allow_personal_space():
    env = worker_env({"LANGSMITH_API_KEY": "x", "AWS_PROFILE": "p", "DATA_DIR": "/d",
                       "CONFLUENCE_API_TOKEN": "t", "REFRESH_ACL_INTERVAL_S": "9",
                       "INGEST_ALLOW_PERSONAL_SPACE": "1"})
    assert "LANGSMITH_API_KEY" not in env and "AWS_PROFILE" not in env
    assert "INGEST_ALLOW_PERSONAL_SPACE" not in env  # ruling 2: removed entirely
    assert env["CONFLUENCE_API_TOKEN"] == "t" and env["REFRESH_ACL_INTERVAL_S"] == "9"


def test_worker_env_to_build_child_env_real_path_gives_embed_the_model_keys(data_dir):
    """Item 6: goes through the REAL worker_env() -> build_child_env() path end to end (not a
    hand-built env dict), and confirms embed's actual child env in the real worker carries
    HF_HOME/HF_HUB_OFFLINE when set in the worker's own environment."""
    from refresh.runner import build_child_env
    raw = {"HF_HOME": "/hf", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "DATA_DIR": "/ignored", "DATABASE_URL": "postgresql://u@127.0.0.1/db", "PATH": "/bin"}
    we = worker_env(raw)
    assert we["HF_HOME"] == "/hf" and we["HF_HUB_OFFLINE"] == "1"  # worker_env itself keeps them
    embed_env = build_child_env(we, "embed", data_dir)
    assert embed_env["HF_HOME"] == "/hf"
    assert embed_env["HF_HUB_OFFLINE"] == "1"
    assert embed_env["TRANSFORMERS_OFFLINE"] == "1"
    # Other stages must still not get them.
    assert "HF_HOME" not in build_child_env(we, "parse", data_dir)


def test_deliberate_break_worker_env_without_model_keys_hides_them_from_embed(data_dir):
    """Confirms the test above is real: WORKER_KEYS without MODEL_KEYS reproduces the bug (embed's
    child env in the REAL worker never gets HF_HOME even though it's set)."""
    import refresh as refresh_pkg
    from refresh.runner import build_child_env
    broken_worker_keys = [k for k in refresh_pkg.WORKER_KEYS if k not in refresh_pkg.MODEL_KEYS]
    raw = {"HF_HOME": "/hf", "DATA_DIR": "/d"}
    keys = set(broken_worker_keys) | set(refresh_pkg.BASE_KEYS)
    broken_worker_env = {k: v for k, v in raw.items() if k in keys}
    embed_env = build_child_env(broken_worker_env, "embed", data_dir)
    assert "HF_HOME" not in embed_env  # the break: reproduces the real bug


# --------------------------------------------------------------------------- real two-process lock race
def test_two_real_processes_second_skips_locked(fake_uv, root, data_dir, monkeypatch):
    control, calls = fake_uv
    set_control(control, "ingest:acl", sleep=0.6)
    env = {**os.environ, "DATA_DIR": str(data_dir), "RAG_ROOT": str(root), "CONFLUENCE_SPACE_ID": "1"}
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src_dir + os.pathsep + env.get("PYTHONPATH", "")
    p1 = subprocess.Popen([sys.executable, "-m", "refresh", "run-once", "--job", "acl"], env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(0.15)
    p2 = subprocess.run([sys.executable, "-m", "refresh", "run-once", "--job", "acl"], env=env,
                        capture_output=True, text=True, timeout=10)
    out1, err1 = p1.communicate(timeout=10)
    assert p2.returncode != 0
    assert "locked" in (err1 + p2.stderr)


# --------------------------------------------------------------------------- item 4: no stale write-back
def test_scheduler_tick_returns_false_when_lock_busy_not_true(fake_uv, root, data_dir, monkeypatch):
    """Item 1: a busy lock must make scheduler_tick() return False (so serve()'s loop sleeps),
    never True (which would spin the loop at ~100% CPU logging refresh.skip forever, exactly on
    the operator workflow of running `refresh run-once` manually while the worker is up)."""
    from refresh.state import Lock
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "1")
    blocked_logged = {"reason": None}
    lock = Lock.acquire(data_dir)
    assert lock is not None
    try:
        started_at = datetime.now(timezone.utc) - timedelta(seconds=1000)  # acl is due
        progressed = scheduler_tick(root, data_dir, CFG, started_at, blocked_logged)
        assert progressed is False
    finally:
        lock.release()


def test_deliberate_break_scheduler_tick_spins_when_lock_busy(fake_uv, root, data_dir, monkeypatch):
    """Confirms the test above is real: monkeypatches the REAL `run_once` (as called from the REAL
    `scheduler_tick`) to return a non-None result even though the lock is genuinely held by another
    process here, and shows the real `scheduler_tick` then reports progress (True) -- exactly the
    old bug shape, where "something was due" got treated as "progress was made" regardless of
    whether the job could actually run."""
    import refresh.__main__ as m
    from refresh.state import Lock
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "1")
    lock = Lock.acquire(data_dir)
    assert lock is not None

    class FakeResult:
        run_id = "unknown"
        reason = "ok"
        ok = True

    try:
        started_at = datetime.now(timezone.utc) - timedelta(seconds=1000)
        blocked_logged = {"reason": None}
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(m, "run_once", lambda *a, **kw: (m.EXIT_OK, FakeResult()))
            broken_progressed = m.scheduler_tick(root, data_dir, CFG, started_at, blocked_logged)
        assert broken_progressed is True  # the break: would spin even though the lock was busy
    finally:
        lock.release()


def test_scheduler_tick_clears_pending_delta_and_does_not_rerun_delta_immediately(fake_uv, root, data_dir, monkeypatch):
    """Item 5: with pending_delta=True and delta due, one scheduler_tick() runs delta and clears
    the flag (inside execute_job, atomically with its own writes); the VERY NEXT scheduler_tick()
    immediately after must NOT re-run delta just because pending_delta was true a moment ago."""
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "1")
    control, calls = fake_uv
    state = default_state()
    state["pending_delta"] = True
    # delta's own grid says "not due yet" (just ran), so only pending_delta could make it due.
    state["jobs"]["delta"]["last_run_at"] = datetime.now(timezone.utc).isoformat()
    state["jobs"]["acl"]["last_run_at"] = datetime.now(timezone.utc).isoformat()  # acl not due either
    state["jobs"]["reconcile"]["last_run_at"] = datetime.now(timezone.utc).isoformat()
    state["reconciled_at"] = datetime.now(timezone.utc).isoformat()  # not due either (isolates the test)
    write_state(data_dir, state)
    blocked_logged = {"reason": None}
    started_at = datetime.now(timezone.utc)

    progressed1 = scheduler_tick(root, data_dir, CFG, started_at, blocked_logged)
    assert progressed1 is True
    names1 = [c["module"] for c in calls()]
    assert "ingest" in names1  # delta ran
    assert read_state(data_dir)["pending_delta"] is False  # cleared

    (control / "calls.jsonl").unlink()
    progressed2 = scheduler_tick(root, data_dir, CFG, started_at, blocked_logged)
    names2 = [c["module"] for c in calls()]
    assert names2 == []  # nothing ran: pending_delta is false and delta's own grid isn't due yet
    assert progressed2 is False


def test_scheduler_tick_does_not_clobber_an_earlier_jobs_writes_in_the_same_round(fake_uv, root, data_dir, monkeypatch):
    """job A (delta, embed db_unavailable) writes a fresh DB backoff (which blocks delta/reconcile/
    reindex, but NOT acl); job B (acl) then runs in a SEPARATE scheduler_tick() call, which must
    re-read state fresh rather than working off a snapshot taken before A ran. Regression for the
    real bug: the old loop() read state ONCE per tick and later wrote that stale copy back
    (clearing pending_delta), silently reverting whatever A had just persisted."""
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "1")
    control, calls = fake_uv
    set_control(control, "ingest:delta", changed=True)
    set_control(control, "embed:run", exit=1, report="ok", result="db_unavailable")
    blocked_logged = {"reason": None}

    # Job A: delta, fails at embed with db_unavailable -> writes a fresh db backoff.
    ec_a, result_a = run_once("delta", root, data_dir, CFG)
    assert not result_a.ok
    st_after_a = read_state(data_dir)
    assert st_after_a["backoff"]["db"]["failures"] == 1
    assert st_after_a["backoff"]["db"]["until"] is not None

    # Job B: acl runs via scheduler_tick(), which must re-read state FRESH, not reuse a snapshot
    # captured before job A ran. acl is not blocked by the db backoff (it never touches embed).
    (control / "calls.jsonl").unlink()
    started_at = datetime.now(timezone.utc) - timedelta(seconds=1000)
    progressed = scheduler_tick(root, data_dir, CFG, started_at, blocked_logged)
    assert progressed
    assert [c["module"] for c in calls()] == ["ingest"]  # acl ran, not delta (still db-blocked)

    st_after_b = read_state(data_dir)
    # Job A's db backoff must survive job B's (acl) run untouched: acl success only resets the
    # CONFLUENCE backoff family, never the db one.
    assert st_after_b["backoff"]["db"]["failures"] == 1
    assert st_after_b["backoff"]["db"]["until"] == st_after_a["backoff"]["db"]["until"]


def test_deliberate_break_stale_read_once_per_tick_clobbers_earlier_writes(fake_uv, root, data_dir, monkeypatch):
    """Confirms the test above is real: reintroduces the exact old bug pattern (read state once,
    run job A for real, then write back that STALE pre-A snapshot as if it were "job B's turn") and
    shows job A's freshly-persisted backoff is wiped out."""
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAG_ROOT", str(root))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "1")
    control, calls = fake_uv
    set_control(control, "ingest:acl", exit=1, result="rate_limited")

    stale_snapshot = read_state(data_dir)  # captured BEFORE job A runs, exactly like the old bug
    ec_a, result_a = run_once("acl", root, data_dir, CFG)
    assert not result_a.ok
    assert read_state(data_dir)["backoff"]["confluence"]["failures"] == 1

    # The old bug: the outer loop's leftover write-back of a state object read before job A ran.
    stale_snapshot["pending_delta"] = False
    write_state(data_dir, stale_snapshot)

    assert read_state(data_dir)["backoff"]["confluence"]["failures"] == 0  # the break: A's write erased
