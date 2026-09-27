"""Runs one stage CLI to completion (or timeout), under the worker's per-job lock. Builds each
child's environment from scratch (never the worker's own os.environ passed through), launches it
in its own process group so a timeout can kill the whole group, and reads back only the
stage_report.v1 it asked for."""
import json
import logging
import os
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path

from jsonschema import ValidationError
from rag_common import check

from refresh import CHILD_BASE, CHILD_KEYS, KILL_GRACE_S, MODEL_KEYS, TIMEOUTS

log = logging.getLogger("refresh")

# Stages that write a stage_report.v1 (the frozen surface: parse/extract/chunk do not).
REPORTING_STAGES = {"ingest", "embed"}
# Never forwarded to any child, even if somehow set in the worker's own process env.
ALWAYS_STRIPPED = ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")


def build_child_env(worker_env: dict, stage: str, data_dir: Path) -> dict:
    """From-scratch env for one stage child: CHILD_BASE + that stage's own keys, only if set in
    worker_env. DATA_DIR is always injected as the worker's own resolved absolute value, overriding
    whatever worker_env happens to hold. VIRTUAL_ENV and UV_PROJECT_ENVIRONMENT are always actively
    stripped (never forwarded, even if present). Never forwards INGEST_ALLOW_* or EMBED_ALLOW_EMPTY:
    those exist only as explicit run-once/CLI flags, never as env passthrough."""
    keys = set(CHILD_BASE) | set(CHILD_KEYS.get(stage, []))
    env = {k: v for k, v in worker_env.items() if k in keys}
    for stripped in ALWAYS_STRIPPED:
        env.pop(stripped, None)
    if "DATA_DIR" in keys:
        env["DATA_DIR"] = str(data_dir)
    return env


@dataclass
class StageArgv:
    cwd: Path
    argv: list[str]
    stage: str  # "ingest", "parse", "extract", "chunk", "embed" (env/timeout lookup key)
    mode: str


def stage_argv(root: Path, name: str, report_path: Path | None, *, allow_mass_delete: bool = False,
               ids: list[str] | None = None, space: str | None = None) -> StageArgv:
    """name is "ingest:acl", "embed:verify", "embed:rebuild", "parse", ... (see refresh.JOBS).
    `full` is always passed explicitly as an argv token, never a bare `ingest` with no subcommand."""
    stage, _, mode = name.partition(":")
    if stage == "ingest":
        argv = ["uv", "run", "--frozen", "--package", "rag-ingest", "python", "-m", "ingest", mode]
        if mode == "full" and allow_mass_delete:
            argv += ["--allow-mass-delete"]
        if mode == "pages":
            if ids:
                for i in ids:
                    argv += ["--id", i]
            elif space:
                argv += ["--space", space]
        if report_path:
            argv += ["--report", str(report_path)]
        return StageArgv(root, argv, "ingest", mode)
    if stage == "parse":
        return StageArgv(root, ["uv", "run", "--frozen", "--package", "rag-parse", "python", "-m", "parse"],
                          "parse", "run")
    if stage == "extract":
        return StageArgv(root, ["uv", "run", "--frozen", "--package", "rag-extract", "python", "-m", "extract"],
                          "extract", "run")
    if stage == "chunk":
        return StageArgv(root, ["uv", "run", "--frozen", "--package", "rag-chunk", "python", "-m", "rag_chunk"],
                          "chunk", "run")
    if stage == "embed":
        argv = ["uv", "run", "--frozen", "python", "-m", "embed"]
        if mode == "verify":
            argv += ["--verify"]
        elif mode == "rebuild":
            argv += ["--rebuild", "--yes-drop-table"]
        if report_path:
            argv += ["--report", str(report_path)]
        return StageArgv(root / "services" / "embed", argv, "embed", mode)
    raise ValueError(f"unknown stage {name!r}")


@dataclass
class StageOutcome:
    stage: str
    mode: str
    returncode: int | None
    timed_out: bool
    spawn_failed: bool
    report: dict | None
    report_error: str | None  # "report_missing" or "report_invalid", only when the stage requires one


def _read_report(path: Path, expect_stage: str, expect_mode: str) -> tuple[dict | None, str | None]:
    if not path.exists():
        return None, "report_missing"
    try:
        data = json.loads(path.read_text())
        check(data, "stage_report.v1")
    except (OSError, ValueError, ValidationError):
        return None, "report_invalid"
    if data.get("stage") != expect_stage or data.get("mode") != expect_mode:
        return None, "report_invalid"  # a leftover/mismatched report is never accepted as this call's own
    return data, None


def run_stage(name: str, root: Path, worker_env: dict, data_dir: Path, report_dir: Path, seq: int, *,
              allow_mass_delete: bool = False, ids: list[str] | None = None, space: str | None = None,
              lock_fd: int | None = None, timeouts: dict | None = None,
              popen=subprocess.Popen, on_spawn=None) -> StageOutcome:
    """`on_spawn`, if given, is called with the live Popen right after it starts (so a caller, e.g.
    the worker's SIGTERM handler, can record its process group id), and again with None once this
    stage has been reaped (so a signal arriving after this stage already finished does nothing)."""
    stage, _, mode = name.partition(":")
    mode = mode or "run"
    report_path = (report_dir / f"{seq:02d}-{stage}-{mode}.json").resolve() if stage in REPORTING_STAGES else None
    sa = stage_argv(root, name, report_path, allow_mass_delete=allow_mass_delete, ids=ids, space=space)
    env = build_child_env(worker_env, sa.stage, data_dir)
    timeout = (timeouts or TIMEOUTS)[sa.stage]

    kwargs = {}
    if lock_fd is not None:
        kwargs["pass_fds"] = (lock_fd,)
    try:
        proc = popen(sa.argv, cwd=str(sa.cwd), env=env, start_new_session=True, close_fds=True,
                     stdin=subprocess.DEVNULL, **kwargs)
    except OSError:
        log.error("refresh.stage stage=%s mode=%s exit=none reason=spawn_failed", sa.stage, sa.mode)
        return StageOutcome(sa.stage, sa.mode, None, False, True, None, None)

    if on_spawn is not None:
        on_spawn(proc)
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_group(proc, KILL_GRACE_S)
    finally:
        if on_spawn is not None:
            on_spawn(None)
    report, report_error = (None, None)
    if report_path is not None:
        report, report_error = _read_report(report_path, sa.stage, sa.mode)
    return StageOutcome(sa.stage, sa.mode, proc.returncode, timed_out, False, report, report_error)


def _kill_group(proc: subprocess.Popen, grace_s: float) -> None:
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=grace_s)


def classify(requested_stage: str, outcome: StageOutcome) -> tuple[bool, str]:
    """(ok, reason). reason is one of: ok, timeout, auth_failed, config_error, rate_limited,
    db_unavailable, mass_delete_refused, report_missing, report_invalid, killed, failed, spawn_failed.
    Exact precedence (architect spec): spawn_failed / timeout / exit==3 (auth_failed, wins over any
    report content) each short-circuit; only then does exit==0 vs not matter."""
    if outcome.spawn_failed:
        return False, "spawn_failed"
    if outcome.timed_out:
        return False, "timeout"
    if outcome.returncode == 3:
        return False, "auth_failed"
    requires_report = requested_stage in REPORTING_STAGES
    if outcome.returncode == 0:
        if not requires_report:
            return True, "ok"
        if outcome.report is None:
            return False, outcome.report_error or "report_missing"
        # A valid report whose own result is not "ok" contradicts exit 0: flagged as report_invalid
        # (not the report's own result value), per the architect's exact ruling.
        if outcome.report["result"] != "ok":
            return False, "report_invalid"
        return True, "ok"
    # returncode != 0 and != 3
    if outcome.report is not None and outcome.report["result"] != "ok":
        return False, outcome.report["result"]
    if outcome.returncode == 2:
        return False, "config_error"
    if outcome.returncode is not None and outcome.returncode < 0:
        return False, "killed"
    return False, "failed"
