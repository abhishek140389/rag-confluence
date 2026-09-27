"""Turns one JOBS entry into a sequence of stage runs, applying the dirty flag (rules a-d), the
quiet-delta skip, drift throttling, backoff transitions and the lag history, persisting
state.json as it goes. Also holds the (pure, testable) scheduling decision and derive_state()."""
import json
import logging
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, time as dtime, timedelta, timezone
from pathlib import Path

from refresh import CONTENT_INGEST_MODES, DRIFT_DELTA_MIN_GAP_S, JOBS
from refresh.runner import StageOutcome, classify, run_stage
from refresh.state import append_history, history_path, new_run_id, now_iso, write_state

log = logging.getLogger("refresh")

DB_BACKOFF_CAP_S = 1800
CONFLUENCE_BACKOFF_CAP_S = 3600


@dataclass
class JobResult:
    job: str
    run_id: str
    ok: bool = True
    failed_stage: str | None = None
    reason: str | None = None
    changed: bool = False
    reports: list = field(default_factory=list)
    skipped_downstream: bool = False


def _job_dir(data_dir: Path, run_id: str) -> Path:
    return data_dir / "refresh" / "runs" / run_id


def _prune_run_dirs(data_dir: Path, keep: int = 50) -> None:
    runs_dir = data_dir / "refresh" / "runs"
    if not runs_dir.is_dir():
        return
    dirs = sorted((d for d in runs_dir.iterdir() if d.is_dir()), key=lambda d: d.name)
    for d in dirs[:-keep] if len(dirs) > keep else []:
        for f in d.iterdir():
            f.unlink()
        d.rmdir()


def _set_current(state: dict, data_dir: Path, job: str, run_id: str, stage: str | None) -> None:
    state["current"] = ({"job": job, "run_id": run_id, "stage": stage, "started_at": now_iso()}
                         if stage is not None else None)
    write_state(data_dir, state)


def _apply_dirty_before_ingest_content(state: dict, mode: str, run_id: str) -> bool:
    """Rule (a): before spawning any ingest content stage (delta/pages/full), remember prior=dirty,
    then set dirty=true. Returns `prior`."""
    if mode not in CONTENT_INGEST_MODES:
        return state["dirty"]
    prior = state["dirty"]
    state["dirty"] = True
    state["dirty_since"] = state.get("dirty_since") or now_iso()
    state["dirty_run_id"] = run_id
    return prior


def _apply_backoff(state: dict, stage: str, ok: bool, reason: str, cfg: "Config", data_dir: Path) -> None:
    now = datetime.now(timezone.utc)
    if stage == "ingest":
        if reason == "auth_failed":
            from refresh.state import read_last_auth_log_at, write_last_auth_log_at
            if state["auth_failed_since"] is None:
                state["auth_failed_since"] = now.isoformat()
            last = read_last_auth_log_at(data_dir)
            if last is None or (now - datetime.fromisoformat(last)).total_seconds() >= 3600:
                log.error("refresh.auth_failed since=%s", state["auth_failed_since"])
                write_last_auth_log_at(data_dir, now.isoformat())
        elif reason == "rate_limited":
            fam = state["backoff"]["confluence"]
            fam["failures"] += 1
            seconds = min(CONFLUENCE_BACKOFF_CAP_S, 2 * cfg.acl_interval_s * 2 ** (fam["failures"] - 1))
            fam["until"] = (now + timedelta(seconds=seconds)).isoformat()
            fam["reason"] = "rate_limited"
            log.info("refresh.backoff family=confluence failures=%d until=%s reason=rate_limited",
                      fam["failures"], fam["until"])
        elif ok:
            state["backoff"]["confluence"] = {"failures": 0, "until": None, "reason": None}
            state["auth_failed_since"] = None
            from refresh.state import clear_last_auth_log_at
            clear_last_auth_log_at(data_dir)
    elif stage == "embed":
        if reason == "db_unavailable":
            fam = state["backoff"]["db"]
            fam["failures"] += 1
            seconds = min(DB_BACKOFF_CAP_S, 60 * 2 ** (fam["failures"] - 1))
            fam["until"] = (now + timedelta(seconds=seconds)).isoformat()
            fam["reason"] = "db_unavailable"
            log.info("refresh.backoff family=db failures=%d until=%s reason=db_unavailable",
                      fam["failures"], fam["until"])
        elif ok:
            state["backoff"]["db"] = {"failures": 0, "until": None, "reason": None}


def _existing_history_keys(data_dir: Path) -> set:
    path = history_path(data_dir)
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            keys.add((rec["page_id"], rec["version"]))
        except (ValueError, KeyError):
            continue
    return keys


def _record_lag(data_dir: Path, job: str, run_id: str, changed_pages: list[dict], prev_watermark: str | None,
                 overlap_s: int, finished_at: datetime) -> None:
    """Rule 13: delta and reconcile jobs only; dedupe by (page_id, version); skip on first run
    (no prior watermark) or when edited_at predates prev_watermark - overlap_s."""
    if job not in ("delta", "reconcile"):
        return
    if prev_watermark is None:
        for cp in changed_pages:
            log.info("refresh.lag_skip page_id=%s reason=first_run", cp.get("page_id"))
        return
    prev_dt = datetime.fromisoformat(prev_watermark)
    cutoff = prev_dt - timedelta(seconds=overlap_s)
    seen = _existing_history_keys(data_dir)
    for cp in changed_pages:
        pid, version, edited_at = cp.get("page_id"), cp.get("version"), cp.get("edited_at")
        if not (pid and version is not None and edited_at):
            continue
        if (pid, version) in seen:
            continue
        edited_dt = datetime.fromisoformat(edited_at)
        if edited_dt < cutoff:
            log.info("refresh.lag_skip page_id=%s reason=predates_watermark", pid)
            continue
        lag_s = (finished_at - edited_dt).total_seconds()
        if lag_s < 0:
            lag_s = 0.0
        append_history(data_dir, {"page_id": pid, "version": version, "edited_at": edited_at,
                                   "lag_s": lag_s, "job": job, "run_id": run_id,
                                   "finished_at": finished_at.isoformat()})
        seen.add((pid, version))
        log.info("refresh.lag page_id=%s version=%s lag_s=%.0f", pid, version, lag_s)


def execute_job(job: str, root: Path, data_dir: Path, worker_env: dict, state: dict, cfg: "Config", *,
                 allow_mass_delete: bool = False, ids: list[str] | None = None, space: str | None = None,
                 lock_fd: int | None = None, timeouts: dict | None = None,
                 popen=subprocess.Popen, on_spawn=None, clear_pending_delta: bool = False,
                 stop_event=None) -> JobResult:
    """`state` must be a copy this call owns exclusively (freshly read under the lock by the
    caller): every mutation this function makes is persisted here, atomically with everything else
    it writes, so no other write path may read-modify-write the same state.json concurrently while
    a job is in flight (see run_once/Lock: the lock is held for exactly this call's duration).
    `clear_pending_delta`: pass True when running the delta job so the drift flag is cleared as
    part of THIS job's own persisted state, not by a separate, possibly-stale write elsewhere.
    `stop_event`: checked before every stage; if set (a SIGTERM/SIGINT arrived), the job stops
    without spawning the next stage and is recorded as a failure (reason "interrupted"), so a
    shutdown never silently looks like success and never spawns a stage that outlives the parent
    with no timeout supervision."""
    if job not in JOBS:
        raise ValueError(f"unknown job {job!r}")
    run_id = new_run_id(job)
    report_dir = _job_dir(data_dir, run_id)
    report_dir.mkdir(parents=True, exist_ok=False)  # a run_id collision must fail loudly, never mix reports
    job_started = datetime.now(timezone.utc)
    log.info("refresh.job start job=%s run_id=%s", job, run_id)
    result = JobResult(job, run_id)
    overlap_s = int(worker_env.get("INGEST_DELTA_OVERLAP_S") or 600)
    prev_watermark = state.get("content_watermark")
    content_report = None  # the ingest content-stage report (delta/full), for content_watermark/lag

    if clear_pending_delta and state.get("pending_delta"):
        state["pending_delta"] = False
        write_state(data_dir, state)

    for seq, name in enumerate(JOBS[job], 1):
        if stop_event is not None and stop_event.is_set():
            # An operator-initiated stop (worker shutting down) is NOT a real failure: it must not
            # count toward consecutive_failures (derive_state's "failing" threshold) or advance
            # last_run_at (which feeds _reconcile_due's catch-up/same-day gating). Restarting the
            # stack during a nightly reconcile must not make `refresh status` report "failing" for
            # up to 24h, nor make reconcile think it already "attempted" today. last_failure is
            # still recorded (for operator visibility/debugging), just not the counters.
            stage_about_to_run = name.split(":")[0]
            result.ok, result.failed_stage, result.reason = False, stage_about_to_run, "killed"
            j = state["jobs"][job]
            j["last_failure"] = {"at": now_iso(), "run_id": run_id, "stage": stage_about_to_run, "reason": "killed"}
            _set_current(state, data_dir, job, run_id, None)
            write_state(data_dir, state)
            log.error("refresh.failed job=%s run_id=%s stage=%s reason=killed", job, run_id, stage_about_to_run)
            return result
        stage, _, mode = name.partition(":")
        mode = mode or "run"
        prior_dirty = None
        if stage == "ingest":
            prior_dirty = _apply_dirty_before_ingest_content(state, mode, run_id)
            write_state(data_dir, state)  # persisted BEFORE the stage spawns
        _set_current(state, data_dir, job, run_id, stage)

        outcome = run_stage(name, root, worker_env, data_dir, report_dir, seq, allow_mass_delete=allow_mass_delete,
                             ids=ids, space=space, lock_fd=lock_fd, timeouts=timeouts, popen=popen,
                             on_spawn=on_spawn)
        ok, reason = classify(stage, outcome)
        exit_code = outcome.returncode
        log.info("refresh.stage job=%s run_id=%s stage=%s mode=%s exit=%s reason=%s",
                  job, run_id, stage, mode, exit_code, reason)
        # A stage killed by an operator-initiated stop (SIGTERM -> killpg -> the stage exits with a
        # negative returncode or, on some platforms, a plain non-zero exit) is not a real ingest/db
        # failure signal: it must not feed the confluence/db backoff counters, same reasoning as
        # not counting it toward consecutive_failures below.
        killed_by_stop = stop_event is not None and stop_event.is_set()
        if not killed_by_stop:
            _apply_backoff(state, stage, ok, reason, cfg, data_dir)

        if outcome.report is not None:
            result.reports.append(outcome.report)
            if outcome.report.get("changed"):
                result.changed = True
            if stage == "ingest" and mode in ("delta", "full"):
                content_report = outcome.report
            if stage == "ingest" and ok:
                drift_pages = outcome.report.get("drift_pages", 0) or 0
                is_reconcile_first_acl = job in ("reconcile", "rebuild") and seq == 1
                if drift_pages and not is_reconcile_first_acl:
                    last = state.get("last_drift_delta_at")
                    gap = (datetime.now(timezone.utc) - datetime.fromisoformat(last)).total_seconds() if last else None
                    if gap is None or gap >= DRIFT_DELTA_MIN_GAP_S:
                        state["pending_delta"] = True
                        state["last_drift_delta_at"] = now_iso()
                        log.info("refresh.drift pages=%d action=delta", drift_pages)
                    else:
                        log.info("refresh.drift pages=%d action=throttled", drift_pages)

        if not ok:
            result.ok, result.failed_stage, result.reason = False, stage, reason
            j = state["jobs"][job]
            failure = {"at": now_iso(), "run_id": run_id, "stage": stage, "reason": reason}
            if exit_code is not None:
                failure["exit_code"] = exit_code
            # An operator-initiated stop killing a stage MID-RUN (SIGTERM -> killpg -> the stage
            # exits, however classify() labels it: "killed" via a negative returncode, or "failed"
            # if the process group leader happened to exit 143 instead) is handled the same way as
            # the pre-stage stop_event check above: not a real failure, so it must not count toward
            # consecutive_failures (derive_state's "failing" threshold) or advance last_run_at
            # (_reconcile_due's gating). Only last_failure is recorded, for visibility.
            if not killed_by_stop:
                j["last_run_at"] = now_iso()
                j["consecutive_failures"] += 1
            j["last_failure"] = failure
            _set_current(state, data_dir, job, run_id, None)
            write_state(data_dir, state)
            log.error("refresh.failed job=%s run_id=%s stage=%s reason=%s", job, run_id, stage, reason)
            return result

        # Rule (c): dirty is cleared only right after embed exits 0 with a valid ok report, in the
        # SAME job. A later failure of the closing acl must not re-set it.
        if stage == "embed":
            state["dirty"] = False
            state["dirty_since"] = None
            state["dirty_run_id"] = None
            write_state(data_dir, state)

        # Rule (b): a quiet, clean delta (prior was NOT already dirty) skips downstream entirely.
        # `_apply_dirty_before_ingest_content` unconditionally set dirty=true just above (before
        # this ingest call spawned) because it cannot know in advance whether the call will report
        # changed=false; now that we know it did, and prior was false (guaranteed by this branch's
        # own condition), restore dirty to exactly what it was before this job started, rather than
        # leaving it stuck true forever. Leaving it true was a real bug: every subsequent quiet
        # delta at steady state would then run the full downstream pipeline (including the model
        # load) for no reason, and index_status.dirty would lie.
        if job == "delta" and stage == "ingest" and mode == "delta":
            changed = bool(outcome.report and outcome.report.get("changed"))
            if not changed and not prior_dirty:
                state["dirty"], state["dirty_since"], state["dirty_run_id"] = prior_dirty, None, None
                write_state(data_dir, state)
                log.info("refresh.skip reason=unchanged job=delta")
                result.skipped_downstream = True
                break

    if result.ok:
        finished_at = datetime.now(timezone.utc)
        j = state["jobs"][job]
        j["last_run_at"] = j["last_ok_at"] = finished_at.isoformat()
        j["consecutive_failures"] = 0
        j["last_failure"] = None
        for r in result.reports:
            key = f"{r['stage']}_{r['mode']}"
            state["counts"][key] = {"run_id": run_id, "finished_at": r["finished_at"], "values": r["counts"]}
        if job in ("delta", "reconcile", "rebuild") and content_report is not None:
            state["content_watermark"] = content_report["started_at"]
        if job in ("reconcile", "rebuild"):
            state["reconciled_at"] = finished_at.isoformat()
        if content_report is not None:
            _record_lag(data_dir, job, run_id, content_report.get("changed_pages", []), prev_watermark,
                        overlap_s, finished_at)
        _set_current(state, data_dir, job, run_id, None)
        write_state(data_dir, state)
        log.info("refresh.done job=%s run_id=%s s=%.0f changed=%s", job, run_id,
                  (finished_at - job_started).total_seconds(), result.changed)
        if job == "reconcile":
            from refresh.state import trim_history
            trim_history(data_dir)
    _prune_run_dirs(data_dir)
    return result


# ---------------------------------------------------------------------------
# Scheduling decision (pure: no sleeping, no subprocesses; the worker loop calls this every tick)
# ---------------------------------------------------------------------------

@dataclass
class Config:
    acl_interval_s: int = 300
    delta_interval_s: int = 300
    delta_offset_s: int = 150
    reconcile_at: str = "03:00"
    slo_p95_s: int = 600


def _parse_hhmm(s: str) -> dtime:
    h, m = s.split(":")
    return dtime(int(h), int(m))


def today_at_local(now: datetime, at: dtime) -> datetime:
    """`now` (any timezone-aware instant, normally UTC) converted to HOST LOCAL wall-clock time,
    with today's date and `at`'s hour:minute, then converted back so it's directly comparable to
    `now`. REFRESH_RECONCILE_AT is documented (and validated) as host local time: comparing it
    against a UTC `now.replace(hour=..., minute=...)` (the previous implementation) silently
    compared it against UTC wall-clock time instead, which is wrong everywhere except UTC+0."""
    local_now = now.astimezone()
    local_today_at = local_now.replace(hour=at.hour, minute=at.minute, second=0, microsecond=0)
    return local_today_at.astimezone(now.tzinfo or timezone.utc)


def _next_daily(now: datetime, at: dtime) -> datetime:
    candidate = today_at_local(now, at)
    if candidate <= now:
        candidate += timedelta(days=1)
    return candidate


def next_grid_after(prev: datetime | None, interval_s: int, now: datetime, offset_s: int = 0,
                     started_at: datetime | None = None) -> datetime:
    """Next FUTURE grid point after `prev` (or after `started_at + offset_s` if never run). A
    missed grid point runs once when next checked, then jumps forward to the next future point (no
    catch-up burst). A backward clock jump that would strand next_run_at more than one interval in
    the future resets it to now + interval."""
    if prev is None:
        base = (started_at or now) + timedelta(seconds=offset_s)
        if base <= now:
            return now
        if (base - now).total_seconds() > interval_s:
            # A backward clock jump between `started_at` being recorded and now would otherwise
            # strand this job for the full size of the jump (base was computed from the OLD,
            # pre-jump clock): cap it the same way the `prev is not None` branch below does.
            return now + timedelta(seconds=interval_s)
        return base
    nxt = prev + timedelta(seconds=interval_s)
    if nxt <= now:
        return now  # due now (was missed or is exactly due); caller treats "<=now" as due
    if (nxt - now).total_seconds() > interval_s:
        return now + timedelta(seconds=interval_s)  # clock jumped backward: don't strand it
    return nxt


def due_jobs(state: dict, now: datetime, cfg: Config, *, drift_pending: bool = False,
             pending_reindex: bool = False, started_at: datetime | None = None,
             startup_acl_done: bool = True) -> list[str]:
    """Priority: startup acl > acl (its own grid) > reindex (spool non-empty) > delta (drift_pending
    flag OR its own grid) > reconcile (daily schedule or 24h catch-up). auth_failed or an active
    backoff blocks every Confluence job (everything here talks to Confluence via ingest, except that
    a db backoff still allows acl to run: acl never touches embed/Postgres). `drift_pending` (the
    caller passes state["pending_delta"]) triggers DELTA specifically, not acl again."""
    if state.get("auth_failed_since"):
        return []
    confluence_blocked = _family_blocked(state, "confluence", now)
    db_blocked = _family_blocked(state, "db", now)
    due = []
    if not startup_acl_done:
        return ["acl"]
    if not confluence_blocked:
        acl = state["jobs"].get("acl", {})
        last = _parse_ts(acl.get("last_run_at"))
        nxt = next_grid_after(last, cfg.acl_interval_s, now, started_at=started_at)
        if nxt <= now:
            due.append("acl")
    if pending_reindex and not confluence_blocked and not db_blocked:
        due.append("reindex")
    if not confluence_blocked and not db_blocked:
        delta = state["jobs"].get("delta", {})
        last = _parse_ts(delta.get("last_run_at"))
        nxt = next_grid_after(last, cfg.delta_interval_s, now, offset_s=cfg.delta_offset_s, started_at=started_at)
        if drift_pending or nxt <= now:
            due.append("delta")
    if not confluence_blocked and not db_blocked and _reconcile_due(state, now, cfg):
        due.append("reconcile")
    return due


def _family_blocked(state: dict, family: str, now: datetime) -> bool:
    until = state.get("backoff", {}).get(family, {}).get("until")
    return bool(until and datetime.fromisoformat(until) > now)


def _parse_ts(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


def _reconcile_due(state: dict, now: datetime, cfg: Config) -> bool:
    """At most one reconcile ATTEMPT (catch-up or scheduled) per 24h window since the last attempt,
    successful or not. Gating the 24h catch-up on `reconciled_at` alone (the last SUCCESS) was a
    real bug: a persistently failing reconcile (poison page, mass_delete_refused) never advances
    `reconciled_at`, so the old check fired again on every single tick forever once 24h had passed
    since the last success, hammering Confluence continuously. Gating on `last_run_at` (the last
    attempt) instead means a failed reconcile is never retried until the next scheduled time or a
    worker restart, matching the "no retry within the same day" rule exactly."""
    last_run_at = state["jobs"].get("reconcile", {}).get("last_run_at")
    if last_run_at is None:
        return True  # never attempted at all
    if (now - datetime.fromisoformat(last_run_at)).total_seconds() >= 86400:
        return True  # 24h catch-up since the last ATTEMPT, independent of success or daily clock time
    reconciled_at = state.get("reconciled_at")
    if reconciled_at is None:
        return False  # attempted recently and failed: wait for the next scheduled slot below
    at = _parse_hhmm(cfg.reconcile_at)
    today_at = today_at_local(now, at)
    if now < today_at:
        return False
    return datetime.fromisoformat(last_run_at) < today_at
