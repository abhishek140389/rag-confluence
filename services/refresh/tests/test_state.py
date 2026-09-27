import json
import re
import time
from pathlib import Path

from refresh.state import (
    append_history, default_state, done_dir, mark_requests_done, new_run_id, pending_requests,
    read_history, read_state, reject_request, request_done_result, spool_dir,
    sweep_stray_spool_tmp, trim_history, write_request, write_state,
)


def test_default_state_shape():
    st = default_state()
    assert st["dirty"] is False and st["auth_failed_since"] is None
    assert set(st["jobs"]) == {"acl", "delta", "reindex", "reconcile", "rebuild"}
    assert st["backoff"] == {"confluence": {"failures": 0, "until": None, "reason": None},
                              "db": {"failures": 0, "until": None, "reason": None}}


def test_read_state_missing_file_gives_default(data_dir):
    assert read_state(data_dir) == default_state()


def test_write_then_read_roundtrips(data_dir):
    st = default_state()
    st["dirty"] = True
    st["jobs"]["acl"]["consecutive_failures"] = 2
    write_state(data_dir, st)
    assert read_state(data_dir)["dirty"] is True
    assert read_state(data_dir)["jobs"]["acl"]["consecutive_failures"] == 2


def test_read_state_corrupt_file_falls_back_to_default(data_dir):
    p = data_dir / "refresh" / "state.json"
    p.parent.mkdir(parents=True)
    p.write_text("{not json")
    assert read_state(data_dir) == default_state()


def test_new_run_id_matches_contract_pattern():
    for job in ("acl", "delta", "reindex", "reconcile", "rebuild"):
        rid = new_run_id(job)
        assert re.fullmatch(rf"[0-9]{{8}}T[0-9]{{6}}Z-{job}-[0-9a-f]{{6}}", rid)


# --------------------------------------------------------------------------- spool
def test_reindex_request_body_shape(data_dir):
    path, rid = write_request(data_dir, "pages", ids=["3", "1", "1"])
    body = json.loads(path.read_text())
    assert body["kind"] == "pages" and body["ids"] == ["1", "3"] and body["request_id"] == rid
    assert re.fullmatch(r"[0-9]+-[0-9]+-[0-9a-f]{6}\.json", path.name)


def test_space_request_carries_space_id_not_ids(data_dir):
    path, rid = write_request(data_dir, "space", space_id="9")
    body = json.loads(path.read_text())
    assert body["kind"] == "space" and body["space_id"] == "9" and "ids" not in body


def test_pending_requests_lists_all_files(data_dir):
    write_request(data_dir, "pages", ids=["1"])
    write_request(data_dir, "pages", ids=["2"])
    assert len(pending_requests(data_dir)) == 2


def test_reject_request_moves_file_out_of_the_spool(data_dir):
    path, rid = write_request(data_dir, "pages", ids=["1"])
    reject_request(data_dir, path)
    assert not path.exists()
    assert (data_dir / "refresh" / "requests" / "rejected" / path.name).exists()
    assert pending_requests(data_dir) == []


def test_mark_requests_done_writes_result_and_is_readable(data_dir):
    path, rid = write_request(data_dir, "pages", ids=["1"])
    mark_requests_done(data_dir, [rid], "20260101T000000Z-reindex-abcdef", "ok")
    done = request_done_result(data_dir, rid)
    assert done["result"] == "ok" and done["run_id"] == "20260101T000000Z-reindex-abcdef"


def test_sweep_stray_spool_tmp_only_removes_old_tmp_files(data_dir):
    d = spool_dir(data_dir)
    d.mkdir(parents=True)
    old = d / "stale.tmp"
    old.write_text("x")
    import os
    old_time = time.time() - 7200
    os.utime(old, (old_time, old_time))
    fresh = d / "fresh.tmp"
    fresh.write_text("y")
    removed = sweep_stray_spool_tmp(data_dir, older_than_s=3600)
    assert removed == 1
    assert not old.exists() and fresh.exists()


def test_deliberate_break_sweep_would_remove_a_live_request(data_dir):
    """Demonstrates why sweep_stray_spool_tmp only matches *.tmp: a real pending request file
    (*.json) must never be touched by it, unlike rag_common.sweep_tmp."""
    write_request(data_dir, "pages", ids=["1"])
    [req] = pending_requests(data_dir)
    sweep_stray_spool_tmp(data_dir, older_than_s=0)
    assert req["_path"].exists()  # still there: sweep only ever globs *.tmp, never *.json


# --------------------------------------------------------------------------- history / slo
def test_history_round_trips(data_dir):
    now = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
    append_history(data_dir, {"page_id": "1", "version": 1, "edited_at": now,
                               "lag_s": 10, "job": "delta", "run_id": "x", "finished_at": now})
    rows = read_history(data_dir, days=7)
    assert len(rows) == 1 and rows[0]["lag_s"] == 10


def test_history_excludes_entries_older_than_window(data_dir):
    append_history(data_dir, {"page_id": "1", "version": 1, "edited_at": "2000-01-01T00:00:00+00:00",
                               "lag_s": 5, "job": "delta", "run_id": "x", "finished_at": "2000-01-01T00:00:00+00:00"})
    append_history(data_dir, {"page_id": "2", "version": 1, "edited_at": None or __import__("datetime").datetime.now(
        __import__("datetime").timezone.utc).isoformat(), "lag_s": 5, "job": "delta", "run_id": "x",
        "finished_at": "2026-01-01T00:00:00+00:00"})
    assert len(read_history(data_dir, days=1)) == 1


def test_trim_history_drops_old_lines(data_dir):
    append_history(data_dir, {"page_id": "1", "version": 1, "edited_at": "2000-01-01T00:00:00+00:00",
                               "lag_s": 5, "job": "delta", "run_id": "x", "finished_at": "2000-01-01T00:00:00+00:00"})
    trim_history(data_dir, days=35)
    assert read_history(data_dir, days=99999) == []
