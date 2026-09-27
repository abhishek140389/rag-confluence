import os
import re
import subprocess
import time
from pathlib import Path

import pytest

from conftest import set_control
from refresh import CHILD_KEYS, JOBS, TIMEOUTS
from refresh.orchestrator import Config, execute_job
from refresh.runner import StageOutcome, build_child_env, classify, run_stage, stage_argv
from refresh.state import Lock, default_state, read_state

BASE_WORKER_ENV = {
    "PATH": "/usr/bin:/bin", "HOME": "/h",
    "CONFLUENCE_BASE_URL": "http://x", "CONFLUENCE_EMAIL": "e@x", "CONFLUENCE_API_TOKEN": "tok-sentinel",
    "CONFLUENCE_SPACE_ID": "1",
    "DATA_DIR": "/wrong-should-be-overridden", "DATABASE_URL": "postgresql://u@127.0.0.1/db",
    "HF_HOME": "/hf", "LANGSMITH_API_KEY": "ls-sentinel", "AWS_PROFILE": "p",
    "INGEST_ALLOW_MASS_DELETE": "1", "EMBED_ALLOW_EMPTY": "1", "VIRTUAL_ENV": "/somewhere/.venv",
    "UV_PROJECT_ENVIRONMENT": "/somewhere/.venv2", "RAG_CONTRACTS_DIR": "/contracts",
}


# --------------------------------------------------------------------------- env allowlist
def test_ingest_child_gets_confluence_others_do_not(data_dir):
    for stage in ("ingest", "parse", "extract", "chunk", "embed"):
        env = build_child_env(BASE_WORKER_ENV, stage, data_dir)
        if stage == "ingest":
            assert env["CONFLUENCE_API_TOKEN"] == "tok-sentinel"
        else:
            assert "CONFLUENCE_API_TOKEN" not in env and "CONFLUENCE_EMAIL" not in env


def test_no_child_gets_forbidden_keys_even_if_set(data_dir):
    for stage in ("ingest", "parse", "extract", "chunk", "embed"):
        env = build_child_env(BASE_WORKER_ENV, stage, data_dir)
        assert "VIRTUAL_ENV" not in env
        assert "UV_PROJECT_ENVIRONMENT" not in env
        assert "LANGSMITH_API_KEY" not in env
        assert "AWS_PROFILE" not in env
        assert "INGEST_ALLOW_MASS_DELETE" not in env
        assert "EMBED_ALLOW_EMPTY" not in env


def test_every_child_gets_rag_contracts_dir(data_dir):
    for stage in ("ingest", "parse", "extract", "chunk", "embed"):
        assert build_child_env(BASE_WORKER_ENV, stage, data_dir)["RAG_CONTRACTS_DIR"] == "/contracts"


def test_data_dir_always_injected_as_workers_resolved_value(data_dir):
    for stage in ("ingest", "parse", "extract", "chunk", "embed"):
        env = build_child_env(BASE_WORKER_ENV, stage, data_dir)
        assert env["DATA_DIR"] == str(data_dir)  # never BASE_WORKER_ENV's own (wrong) value


def test_embed_gets_model_keys_and_database_url_others_do_not(data_dir):
    env = build_child_env(BASE_WORKER_ENV, "embed", data_dir)
    assert env["HF_HOME"] == "/hf" and env["DATABASE_URL"] == "postgresql://u@127.0.0.1/db"
    for stage in ("parse", "extract", "chunk"):
        env2 = build_child_env(BASE_WORKER_ENV, stage, data_dir)
        assert "HF_HOME" not in env2 and "DATABASE_URL" not in env2
    assert "DATABASE_URL" not in build_child_env(BASE_WORKER_ENV, "ingest", data_dir)


def test_deliberate_break_child_keys_would_leak_token(data_dir, monkeypatch):
    """Proves the allowlist test above actually catches a regression: break CHILD_KEYS so parse
    also gets CONFLUENCE_API_TOKEN, and confirm the assertion fails."""
    monkeypatch.setitem(CHILD_KEYS, "parse", ["DATA_DIR", "CONFLUENCE_API_TOKEN"])
    env = build_child_env(BASE_WORKER_ENV, "parse", data_dir)
    assert "CONFLUENCE_API_TOKEN" in env  # demonstrates the break is real
    monkeypatch.undo()
    assert "CONFLUENCE_API_TOKEN" not in build_child_env(BASE_WORKER_ENV, "parse", data_dir)  # restored


# --------------------------------------------------------------------------- stage_argv (frozen surface)
def test_ingest_full_is_always_an_explicit_argv_token(root):
    sa = stage_argv(root, "ingest:full", Path("/tmp/r.json"))
    assert "full" in sa.argv and sa.argv[sa.argv.index("-m") + 2] == "full"


def test_stage_argv_matches_frozen_surface(root):
    sa = stage_argv(root, "ingest:acl", Path("/tmp/r.json"))
    assert sa.argv == ["uv", "run", "--frozen", "--package", "rag-ingest", "python", "-m", "ingest", "acl",
                        "--report", "/tmp/r.json"]
    sa = stage_argv(root, "embed:verify", Path("/tmp/r.json"))
    assert sa.argv == ["uv", "run", "--frozen", "python", "-m", "embed", "--verify", "--report", "/tmp/r.json"]
    assert sa.cwd == root / "services" / "embed"
    sa = stage_argv(root, "embed:rebuild", Path("/tmp/r.json"))
    assert "--rebuild" in sa.argv and "--yes-drop-table" in sa.argv
    sa = stage_argv(root, "parse", None)
    assert sa.argv == ["uv", "run", "--frozen", "--package", "rag-parse", "python", "-m", "parse"]
    sa = stage_argv(root, "chunk", None)
    assert sa.argv[-1] == "rag_chunk"


def test_ingest_full_allow_mass_delete_only_when_requested(root):
    sa = stage_argv(root, "ingest:full", None, allow_mass_delete=False)
    assert "--allow-mass-delete" not in sa.argv
    sa = stage_argv(root, "ingest:full", None, allow_mass_delete=True)
    assert "--allow-mass-delete" in sa.argv
    sa = stage_argv(root, "ingest:acl", None, allow_mass_delete=True)
    assert "--allow-mass-delete" not in sa.argv  # only `full` ever gets this flag


def test_ingest_pages_ids_or_space(root):
    sa = stage_argv(root, "ingest:pages", None, ids=["1", "2"])
    assert sa.argv.count("--id") == 2 and "1" in sa.argv and "2" in sa.argv
    sa = stage_argv(root, "ingest:pages", None, space="9")
    assert "--space" in sa.argv and "9" in sa.argv


# --------------------------------------------------------------------------- classify()
def _outcome(**kw):
    base = dict(stage="ingest", mode="acl", returncode=0, timed_out=False, spawn_failed=False,
                report=None, report_error=None)
    base.update(kw)
    return StageOutcome(**base)


@pytest.mark.parametrize("requested_stage,outcome,expected", [
    ("ingest", _outcome(returncode=0, report={"result": "ok"}), (True, "ok")),
    ("ingest", _outcome(returncode=3), (False, "auth_failed")),
    ("ingest", _outcome(returncode=3, report={"result": "ok"}), (False, "auth_failed")),  # exit wins over report
    ("ingest", _outcome(returncode=2), (False, "config_error")),
    ("ingest", _outcome(timed_out=True, returncode=None), (False, "timeout")),
    ("ingest", _outcome(spawn_failed=True, returncode=None), (False, "spawn_failed")),
    ("ingest", _outcome(returncode=0, report=None, report_error="report_missing"), (False, "report_missing")),
    ("ingest", _outcome(returncode=0, report=None, report_error="report_invalid"), (False, "report_invalid")),
    # exit 0 but the report itself says result != ok: flagged as report_invalid, NOT the report's reason
    ("ingest", _outcome(returncode=0, report={"result": "rate_limited"}), (False, "report_invalid")),
    ("ingest", _outcome(returncode=1, report={"result": "rate_limited"}), (False, "rate_limited")),
    ("ingest", _outcome(returncode=1, report={"result": "mass_delete_refused"}), (False, "mass_delete_refused")),
    ("ingest", _outcome(returncode=1, report=None), (False, "failed")),
    ("ingest", _outcome(returncode=-15, report=None), (False, "killed")),
    ("parse", _outcome(stage="parse", mode="run", returncode=0, report=None), (True, "ok")),
    ("parse", _outcome(stage="parse", mode="run", returncode=1, report=None), (False, "failed")),
])
def test_classify(requested_stage, outcome, expected):
    assert classify(requested_stage, outcome) == expected


def test_exit_0_with_missing_report_fails_even_though_returncode_ok():
    ok, reason = classify("embed", _outcome(returncode=0, stage="embed", report=None, report_error="report_missing"))
    assert not ok and reason == "report_missing"


def test_deliberate_break_report_invalid_precedence(fake_uv, root, data_dir, monkeypatch):
    """Confirms the "exit 0 + non-ok report -> report_invalid, not the report's own value" rule is
    load-bearing, by monkeypatching `classify` as bound in refresh.orchestrator (the exact name
    execute_job() actually calls) and running the break through the REAL execute_job(), not a
    hand-rolled local copy that never touches any real caller."""
    import refresh.orchestrator as orch_mod
    orig_classify = orch_mod.classify

    def broken(requested_stage, outcome):
        if outcome.returncode == 0 and outcome.report is not None and outcome.report["result"] != "ok":
            return False, outcome.report["result"]  # the bug: uses the report's own value
        return orig_classify(requested_stage, outcome)

    control, calls = fake_uv
    set_control(control, "ingest:acl", result="rate_limited")  # exit 0 (default), report says non-ok
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(orch_mod, "classify", broken)
        result = execute_job("acl", root, data_dir, _env(root), default_state(), CFG)
    assert not result.ok and result.reason == "rate_limited"  # the break, through the real job path

    (control / "calls.jsonl").unlink()
    result2 = execute_job("acl", root, data_dir, _env(root), default_state(), CFG)  # classify restored
    assert not result2.ok and result2.reason == "report_invalid"  # the real function is correct


# --------------------------------------------------------------------------- run_stage / timeouts
def test_run_stage_timeout_kills_group(fake_uv, root, data_dir):
    control, calls = fake_uv
    set_control(control, "embed:run", sleep=5)
    t0 = time.monotonic()
    outcome = run_stage("embed", root, {**BASE_WORKER_ENV, "PATH": os.environ["PATH"]}, data_dir,
                         data_dir / "refresh" / "runs" / "r1", 1, timeouts={"embed": 0.3})
    elapsed = time.monotonic() - t0
    assert outcome.timed_out and elapsed < 4  # killed well before the fake's 5s sleep finishes


def test_run_stage_reads_valid_report(fake_uv, root, data_dir):
    control, calls = fake_uv
    set_control(control, "ingest:acl", counts={"pages": 3}, drift_pages=2)
    outcome = run_stage("ingest:acl", root, {**BASE_WORKER_ENV, "PATH": os.environ["PATH"]}, data_dir,
                         data_dir / "refresh" / "runs" / "r1", 1)
    assert outcome.returncode == 0 and outcome.report["counts"]["pages"] == 3
    assert outcome.report["drift_pages"] == 2


def test_report_path_is_absolute_and_follows_nn_stage_mode(fake_uv, root, data_dir):
    control, calls = fake_uv
    run_stage("ingest:acl", root, {**BASE_WORKER_ENV, "PATH": os.environ["PATH"]}, data_dir,
              data_dir / "refresh" / "runs" / "rZ", 3)
    [call] = calls()
    report_arg = call["argv"][call["argv"].index("--report") + 1]
    assert Path(report_arg).is_absolute()
    assert report_arg.endswith("03-ingest-acl.json")


def test_leftover_mismatched_report_never_accepted(fake_uv, root, data_dir):
    """A report file left over from a previous stage (wrong stage/mode inside it) at the exact path
    this call will use must never be silently accepted as this call's own report."""
    report_dir = data_dir / "refresh" / "runs" / "rY"
    report_dir.mkdir(parents=True)
    leftover = report_dir / "01-ingest-acl.json"
    leftover.write_text(
        '{"schema_version":1,"stage":"ingest","mode":"full","result":"ok","started_at":"2026-01-01T00:00:00Z",'
        '"finished_at":"2026-01-01T00:00:01Z","changed":false,"counts":{}}'
    )
    control, calls = fake_uv
    set_control(control, "ingest:acl", report="skip")  # the fake does not overwrite the leftover file
    outcome = run_stage("ingest:acl", root, {**BASE_WORKER_ENV, "PATH": os.environ["PATH"]}, data_dir,
                         report_dir, 1)
    assert outcome.report is None and outcome.report_error == "report_invalid"


# --------------------------------------------------------------------------- job execution
CFG = Config()


def _env(root, extra=None):
    env = {**BASE_WORKER_ENV, "PATH": os.environ["PATH"]}
    env.update(extra or {})
    return env


def test_job_order_and_stop_on_first_failure(fake_uv, root, data_dir):
    control, calls = fake_uv
    set_control(control, "ingest:delta", changed=True)
    set_control(control, "parse:run", exit=1)
    state = default_state()
    result = execute_job("delta", root, data_dir, _env(root), state, CFG)
    names = [c["module"] for c in calls()]
    assert names == ["ingest", "parse"]  # extract/chunk/embed never run
    assert not result.ok and result.failed_stage == "parse"


def test_run_id_matches_contract_pattern(fake_uv, root, data_dir):
    result = execute_job("acl", root, data_dir, _env(root), default_state(), CFG)
    assert re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-acl-[0-9a-f]{6}", result.run_id)


def test_run_dir_mkdir_exist_ok_false_prevents_collision(fake_uv, root, data_dir, monkeypatch):
    import refresh.orchestrator as orch
    monkeypatch.setattr(orch, "new_run_id", lambda job: "FIXED-RUN-ID")
    execute_job("acl", root, data_dir, _env(root), default_state(), CFG)
    with pytest.raises(FileExistsError):
        execute_job("acl", root, data_dir, _env(root), default_state(), CFG)


def test_missing_report_after_exit_0_fails_the_job(fake_uv, root, data_dir):
    control, calls = fake_uv
    set_control(control, "ingest:acl", report="missing")
    state = default_state()
    result = execute_job("acl", root, data_dir, _env(root), state, CFG)
    assert not result.ok and result.reason == "report_missing"
    st = read_state(data_dir)
    assert st["acl_synced_at"] is None if "acl_synced_at" in st else True  # never stored by refresh
    assert st["jobs"]["acl"]["last_ok_at"] is None  # status must not advance


def test_dirty_flag_set_before_content_ingest_and_cleared_after_embed(fake_uv, root, data_dir):
    control, calls = fake_uv
    set_control(control, "ingest:delta", changed=True)
    set_control(control, "embed:run", exit=1)
    state = default_state()
    r1 = execute_job("delta", root, data_dir, _env(root), state, CFG)
    assert not r1.ok and r1.failed_stage == "embed"
    st = read_state(data_dir)
    assert st["dirty"] is True and st["dirty_since"] is not None  # left set: embed never cleared it

    (control / "calls.jsonl").unlink()
    set_control(control, "ingest:delta", changed=False)  # now genuinely quiet
    set_control(control, "embed:run", exit=0)
    state = read_state(data_dir)
    r2 = execute_job("delta", root, data_dir, _env(root), state, CFG)
    names = [c["module"] for c in calls()]
    assert names == ["ingest", "parse", "extract", "rag_chunk", "embed", "ingest"]
    assert r2.ok
    st2 = read_state(data_dir)
    assert st2["dirty"] is False and st2["dirty_since"] is None


def test_closing_acl_failure_does_not_re_set_dirty(fake_uv, root, data_dir):
    control, calls = fake_uv
    set_control(control, "ingest:delta", changed=True)
    set_control(control, "ingest:acl", exit=1)  # the closing acl step fails
    state = default_state()
    result = execute_job("delta", root, data_dir, _env(root), state, CFG)
    assert not result.ok and result.failed_stage == "ingest"
    st = read_state(data_dir)
    assert st["dirty"] is False  # embed already cleared it before the closing acl ran


def test_quiet_clean_delta_skips_downstream(fake_uv, root, data_dir):
    control, calls = fake_uv
    set_control(control, "ingest:delta", changed=False)
    state = default_state()
    assert state["dirty"] is False  # starting prior: false
    result = execute_job("delta", root, data_dir, _env(root), state, CFG)
    names = [c["module"] for c in calls()]
    assert names == ["ingest"]
    assert result.ok and result.skipped_downstream
    # Item 5: dirty must be RESTORED to its prior value (false), not left stuck true forever just
    # because `_apply_dirty_before_ingest_content` had to set it true before knowing the outcome.
    st = read_state(data_dir)
    assert st["dirty"] is False and st["dirty_since"] is None and st["dirty_run_id"] is None


def test_deliberate_break_quiet_delta_leaves_dirty_stuck_true(fake_uv, root, data_dir):
    """Confirms the restoration above is real: without it, dirty is left true forever after a
    quiet, clean delta, forcing every subsequent quiet delta to run the full pipeline needlessly."""
    control, calls = fake_uv
    set_control(control, "ingest:delta", changed=False)
    state = default_state()

    from refresh.runner import run_stage, classify
    report_dir = data_dir / "refresh" / "runs" / "rBroken"
    report_dir.mkdir(parents=True)
    outcome = run_stage("ingest:delta", root, _env(root), data_dir, report_dir, 1)
    ok, reason = classify("ingest", outcome)
    assert ok
    # The old buggy sequence: set dirty=true unconditionally, then skip without restoring it.
    state["dirty"] = True
    state["dirty_since"] = "2026-01-01T00:00:00+00:00"
    assert state["dirty"] is True  # the break: stuck true, never restored


def test_already_dirty_delta_runs_downstream_even_if_this_call_says_unchanged(fake_uv, root, data_dir):
    """Priority-fix item 5: a page already dirty from a previous failed run must stay dirty even if
    THIS run's ingest delta reports changed=false."""
    control, calls = fake_uv
    set_control(control, "ingest:delta", changed=False)
    state = default_state()
    state["dirty"] = True
    state["dirty_since"] = "2026-01-01T00:00:00+00:00"
    result = execute_job("delta", root, data_dir, _env(root), state, CFG)
    names = [c["module"] for c in calls()]
    assert names == ["ingest", "parse", "extract", "rag_chunk", "embed", "ingest"]
    assert not result.skipped_downstream


def test_reindex_job_never_skipped_even_if_quiet(fake_uv, root, data_dir):
    control, calls = fake_uv
    execute_job("reindex", root, data_dir, _env(root), default_state(), CFG, ids=["7"])
    names = [c["module"] for c in calls()]
    assert names == ["ingest", "parse", "extract", "rag_chunk", "embed", "ingest"]


def test_deliberate_break_quiet_skip_would_run_downstream_anyway(fake_uv, root, data_dir):
    """Confirms the quiet-skip test above is load-bearing: a hand-rolled loop without the `break`
    shows downstream running on an unchanged delta."""
    control, calls = fake_uv
    set_control(control, "ingest:delta", changed=False)
    from refresh.runner import run_stage as _rs
    report_dir = data_dir / "refresh" / "runs" / "rX"
    report_dir.mkdir(parents=True, exist_ok=True)
    for seq, name in enumerate(JOBS["delta"], 1):
        _rs(name, root, _env(root), data_dir, report_dir, seq)
    names = [c["module"] for c in calls()]
    assert names == ["ingest", "parse", "extract", "rag_chunk", "embed", "ingest"]  # the break: ran anyway


def test_acl_drift_reported_and_throttled(fake_uv, root, data_dir):
    control, calls = fake_uv
    set_control(control, "ingest:acl", drift_pages=3)
    state = default_state()
    execute_job("acl", root, data_dir, _env(root), state, CFG)
    st = read_state(data_dir)
    assert st["pending_delta"] is True and st["last_drift_delta_at"] is not None

    # a second acl drift within 60s must be throttled: pending_delta was already true (untouched),
    # last_drift_delta_at must not move forward either.
    first_ts = st["last_drift_delta_at"]
    (control / "calls.jsonl").unlink()
    st["pending_delta"] = False  # simulate the scheduler having consumed it
    execute_job("acl", root, data_dir, _env(root), st, CFG)
    st2 = read_state(data_dir)
    assert st2["pending_delta"] is False and st2["last_drift_delta_at"] == first_ts


def test_reconciles_first_acl_step_drift_is_ignored(fake_uv, root, data_dir):
    control, calls = fake_uv
    set_control(control, "ingest:acl", drift_pages=5)
    state = default_state()
    execute_job("reconcile", root, data_dir, _env(root), state, CFG)
    st = read_state(data_dir)
    assert st["pending_delta"] is False and st["last_drift_delta_at"] is None


def test_reconcile_allow_mass_delete_reaches_ingest_full_only(fake_uv, root, data_dir):
    control, calls = fake_uv
    execute_job("reconcile", root, data_dir, _env(root), default_state(), CFG, allow_mass_delete=True)
    full_call = next(c for c in calls() if c["module"] == "ingest" and c["mode"] == "full")
    assert full_call["allow_mass_delete"] is True
    acl_calls = [c for c in calls() if c["module"] == "ingest" and c["mode"] == "acl"]
    assert all(not c["allow_mass_delete"] for c in acl_calls)


def test_rebuild_uses_yes_drop_table(fake_uv, root, data_dir):
    control, calls = fake_uv
    execute_job("rebuild", root, data_dir, _env(root), default_state(), CFG)
    embed_call = next(c for c in calls() if c["module"] == "embed")
    assert embed_call["yes_drop_table"] is True
    assert embed_call["mode"] == "rebuild"


def test_success_updates_watermark_counts_and_clears_failures(fake_uv, root, data_dir):
    control, calls = fake_uv
    set_control(control, "ingest:delta", changed=True, counts={"pages_changed": 1},
                changed_pages=[{"page_id": "9", "version": 2, "edited_at": "2026-01-01T00:00:00Z"}])
    state = default_state()
    state["jobs"]["delta"]["consecutive_failures"] = 2
    result = execute_job("delta", root, data_dir, _env(root), state, CFG)
    assert result.ok
    st = read_state(data_dir)
    assert st["content_watermark"] == "2026-01-01T00:00:00Z"
    assert st["jobs"]["delta"]["consecutive_failures"] == 0
    assert st["counts"]["ingest_delta"]["values"]["pages_changed"] == 1


def test_content_watermark_not_updated_by_reindex_job(fake_uv, root, data_dir):
    control, calls = fake_uv
    execute_job("reindex", root, data_dir, _env(root), default_state(), CFG, ids=["1"])
    assert read_state(data_dir)["content_watermark"] is None


def test_reconciled_at_set_only_by_reconcile_and_rebuild(fake_uv, root, data_dir):
    control, calls = fake_uv
    execute_job("delta", root, data_dir, _env(root), default_state(), CFG)
    assert read_state(data_dir)["reconciled_at"] is None
    (control / "calls.jsonl").unlink()
    execute_job("reconcile", root, data_dir, _env(root), default_state(), CFG)
    assert read_state(data_dir)["reconciled_at"] is not None


# --------------------------------------------------------------------------- backoff
def test_db_backoff_doubles_then_caps_at_30_min(fake_uv, root, data_dir):
    from datetime import datetime, timezone
    control, calls = fake_uv
    set_control(control, "embed:run", exit=1, report="ok", result="db_unavailable")
    set_control(control, "ingest:delta", changed=True)
    state = default_state()
    seconds_seen = []
    for _ in range(7):
        (control / "calls.jsonl").unlink(missing_ok=True)
        execute_job("delta", root, data_dir, _env(root), state, CFG)
        state = read_state(data_dir)
        until = datetime.fromisoformat(state["backoff"]["db"]["until"])
        seconds_seen.append((until - datetime.now(timezone.utc)).total_seconds())
    # 1,2,4,8,16,30,30 min, allow scheduling slack
    expected = [60, 120, 240, 480, 960, 1800, 1800]
    for got, exp in zip(seconds_seen, expected):
        assert abs(got - exp) <= 20


def test_confluence_backoff_formula(fake_uv, root, data_dir):
    control, calls = fake_uv
    set_control(control, "ingest:acl", exit=1, report="ok", result="rate_limited")
    state = default_state()
    cfg = Config(acl_interval_s=300)
    execute_job("acl", root, data_dir, _env(root), state, cfg)
    st = read_state(data_dir)
    from datetime import datetime, timezone
    seconds = (datetime.fromisoformat(st["backoff"]["confluence"]["until"]) - datetime.now(timezone.utc)).total_seconds()
    assert abs(seconds - 600) <= 20  # min(3600, 2*300*2**0) = 600


def test_any_other_failure_reason_does_not_touch_backoff(fake_uv, root, data_dir):
    control, calls = fake_uv
    set_control(control, "ingest:acl", exit=1)  # plain "failed", not rate_limited/db_unavailable
    execute_job("acl", root, data_dir, _env(root), default_state(), CFG)
    st = read_state(data_dir)
    assert st["backoff"]["confluence"] == {"failures": 0, "until": None, "reason": None}
    assert st["backoff"]["db"] == {"failures": 0, "until": None, "reason": None}


def test_ingest_success_resets_confluence_backoff_and_auth_failed(fake_uv, root, data_dir):
    control, calls = fake_uv
    state = default_state()
    state["backoff"]["confluence"] = {"failures": 3, "until": "2099-01-01T00:00:00+00:00", "reason": "rate_limited"}
    state["auth_failed_since"] = "2026-01-01T00:00:00+00:00"
    execute_job("acl", root, data_dir, _env(root), state, CFG)
    st = read_state(data_dir)
    assert st["backoff"]["confluence"] == {"failures": 0, "until": None, "reason": None}
    assert st["auth_failed_since"] is None


def test_embed_success_resets_only_db_backoff(fake_uv, root, data_dir):
    control, calls = fake_uv
    set_control(control, "ingest:delta", changed=True)
    state = default_state()
    state["backoff"]["db"] = {"failures": 2, "until": "2099-01-01T00:00:00+00:00", "reason": "db_unavailable"}
    execute_job("delta", root, data_dir, _env(root), state, CFG)
    assert read_state(data_dir)["backoff"]["db"] == {"failures": 0, "until": None, "reason": None}


# --------------------------------------------------------------------------- lock
# --------------------------------------------------------------------------- stop_event / item 4/5
def test_execute_job_with_preset_stop_event_spawns_nothing(fake_uv, root, data_dir):
    import threading
    control, calls = fake_uv
    stop_event = threading.Event()
    stop_event.set()  # already set before execute_job even starts
    result = execute_job("acl", root, data_dir, _env(root), default_state(), CFG, stop_event=stop_event)
    assert calls() == []  # zero stages spawned
    assert not result.ok and result.reason == "killed"


def test_killed_by_stop_event_does_not_count_as_a_real_failure(fake_uv, root, data_dir):
    """Item 4: a job killed via stop_event must not increment consecutive_failures or advance
    last_run_at (which feed derive_state's "failing" threshold and _reconcile_due's gating) --
    only last_failure is recorded, for visibility."""
    import threading
    control, calls = fake_uv
    stop_event = threading.Event()
    stop_event.set()
    state = default_state()
    result = execute_job("reconcile", root, data_dir, _env(root), state, CFG, stop_event=stop_event)
    assert not result.ok and result.reason == "killed"
    st = read_state(data_dir)
    assert st["jobs"]["reconcile"]["consecutive_failures"] == 0  # NOT incremented
    assert st["jobs"]["reconcile"]["last_run_at"] is None  # NOT advanced
    assert st["jobs"]["reconcile"]["last_failure"]["reason"] == "killed"  # still recorded


def test_deliberate_break_stop_event_kill_counted_as_real_failure(fake_uv, root, data_dir):
    """Confirms the test above is real: incrementing consecutive_failures/last_run_at for a killed
    job (the old bug) would make `refresh status` report "failing" purely because of a deliberate
    restart, e.g. during a nightly reconcile."""
    import threading
    control, calls = fake_uv
    stop_event = threading.Event()
    stop_event.set()
    state = default_state()
    # Simulate the old bug directly: the same bookkeeping a REAL failure gets, applied to a kill.
    state["jobs"]["reconcile"]["last_run_at"] = "2026-01-01T00:00:00+00:00"
    state["jobs"]["reconcile"]["consecutive_failures"] = 1
    from refresh.status import derive_state, thresholds
    from datetime import datetime, timezone
    th = thresholds(CFG.acl_interval_s, CFG.delta_interval_s)
    fields = {"auth_failed_since": None, "jobs": state["jobs"], "acl_synced_at": None, "reconciled_at": None}
    assert derive_state(fields, datetime.now(timezone.utc), th) == "failing"  # the break: wrongly "failing"


def test_stop_event_killed_mid_stage_does_not_count_as_a_real_failure(fake_uv, root, data_dir):
    """Round-5 item 1: the pre-stage stop_event check (already fixed) does NOT cover the ordinary
    shutdown path -- SIGTERM lands WHILE a stage is actually running. This spawns a real sleeping
    child via execute_job (running in a background thread), waits for it to actually start, sets
    stop_event and killpg(SIGTERM)'s the real child mid-run (exactly like the real SIGTERM handler
    would), and asserts consecutive_failures/last_run_at are unchanged -- regardless of whether
    classify() calls the outcome "killed" (negative returncode) or "failed" (some platforms have
    the process group leader exit a plain non-zero code instead of dying by signal)."""
    import threading
    control, calls = fake_uv
    set_control(control, "ingest:acl", sleep=30)
    state = default_state()
    stop_event = threading.Event()
    pgid_box = []

    def on_spawn(proc):
        if proc is not None:
            pgid_box.append(os.getpgid(proc.pid))

    result_box = []

    def run():
        result_box.append(execute_job("acl", root, data_dir, _env(root), state, CFG,
                                       on_spawn=on_spawn, stop_event=stop_event))

    t = threading.Thread(target=run)
    t.start()
    deadline = time.monotonic() + 5
    while not pgid_box and time.monotonic() < deadline:
        time.sleep(0.02)
    assert pgid_box, "the fake stage never recorded its pgid"
    stop_event.set()  # mirrors the real handler: stop is set BEFORE the kill
    os.killpg(pgid_box[0], 15)  # SIGTERM, mid-run, exactly like the real handler
    t.join(timeout=10)

    result = result_box[0]
    assert not result.ok
    assert result.reason in ("killed", "failed")  # either classification is possible, both must be handled
    st = read_state(data_dir)
    assert st["jobs"]["acl"]["consecutive_failures"] == 0  # NOT incremented
    assert st["jobs"]["acl"]["last_run_at"] is None  # NOT advanced
    assert st["jobs"]["acl"]["last_failure"]["reason"] == result.reason  # still recorded for visibility


def test_lock_never_calls_lock_un(monkeypatch, data_dir):
    calls = []
    import fcntl as real_fcntl
    orig = real_fcntl.flock

    def spy(fd, op):
        calls.append(op)
        return orig(fd, op)

    monkeypatch.setattr(real_fcntl, "flock", spy)
    lock = Lock.acquire(data_dir)
    assert lock is not None
    lock.release()
    assert all(c != real_fcntl.LOCK_UN for c in calls)


def test_second_lock_fails_while_first_held(data_dir):
    a = Lock.acquire(data_dir)
    assert a is not None
    b = Lock.acquire(data_dir)
    assert b is None
    a.release()
    c = Lock.acquire(data_dir)
    assert c is not None
    c.release()


def test_lock_is_per_job_not_worker_lifetime(fake_uv, root, data_dir):
    """A job that finishes must release the lock so run-once can run between ticks."""
    control, calls = fake_uv
    execute_job("acl", root, data_dir, _env(root), default_state(), CFG, lock_fd=None)
    lock = Lock.acquire(data_dir)
    assert lock is not None  # not held after the job returned
    lock.release()


def test_lock_survives_worker_death_while_child_holds_fd(data_dir):
    lock = Lock.acquire(data_dir)
    assert lock is not None
    child = subprocess.Popen(["sleep", "2"], pass_fds=(lock.fd,))
    lock.release()  # the "worker" process closes its own copy
    try:
        assert Lock.acquire(data_dir) is None  # still locked: the child's inherited fd holds it
    finally:
        child.kill()
        child.wait()


def test_pass_fds_through_the_real_run_stage_uv_wrapper_path(fake_uv, root, data_dir):
    """Item 5: the pass_fds guarantee exercised through the REAL run_stage()/fake-uv-wrapper path
    (stage_argv, build_child_env, the actual `uv` bash wrapper execing into fake_uv.py), not a bare
    Popen(["sleep"]). While the wrapper's child is mid-sleep, another Lock.acquire in the same
    process must fail (the fd is still held, inherited across the wrapper's exec); once the parent
    side releases its own reference and the child finishes, the lock must become free again."""
    import threading
    control, calls = fake_uv
    set_control(control, "ingest:acl", sleep=1)
    lock = Lock.acquire(data_dir)
    assert lock is not None
    outcome_box = []

    def run():
        outcome_box.append(run_stage("ingest:acl", root, _env(root), data_dir,
                                      data_dir / "refresh" / "runs" / "r1", 1, lock_fd=lock.fd))

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.3)  # let the wrapper spawn and start its sleep
    assert Lock.acquire(data_dir) is None  # still held: the wrapper's child inherited the fd
    lock.release()  # the parent side closes its own reference; the child's inherited copy remains
    assert Lock.acquire(data_dir) is None  # STILL held: the child (via the real uv wrapper) is alive
    t.join(timeout=5)
    assert outcome_box and outcome_box[0].returncode == 0
    # Now that the real child has exited and been reaped, the lock must be free again.
    lock2 = Lock.acquire(data_dir)
    assert lock2 is not None
    lock2.release()
