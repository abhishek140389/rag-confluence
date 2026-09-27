"""refresh: the worker that keeps the index fresh. `serve` runs the scheduler forever; `run-once`,
`reindex`, `status` and `rebuild` are for operators and gate tests. See the README for recovery
steps and `../../.agents/index-freshness-and-access/brief.md` for the design."""
import argparse
import json
import logging
import os
import re
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from rag_common import http as h

from refresh import BASE_KEYS, DEFAULT_PORT, EXIT_CONFIG, EXIT_FAILED, EXIT_OK, REFRESH_DEFAULTS
from refresh import REINDEX_POLL_S, WORKER_KEYS, WORKER_PREFIXES, root_dir
from refresh import data_dir as _data_dir
from refresh.orchestrator import Config, due_jobs, execute_job
from refresh.state import (
    Lock, clear_last_auth_log_at, clear_lock_busy_since, mark_lock_busy_since, mark_requests_done,
    pending_requests, prune_spool_terminal_dirs, read_last_auth_log_at, read_lock_busy_since,
    read_state, reject_request, request_done_result, sweep_stray_spool_tmp, write_last_auth_log_at,
    write_request, write_state,
)
from refresh.status import build_index_status, page_rows, slo_report

log = logging.getLogger("refresh")


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")


def worker_env(env: dict | None = None) -> dict:
    """The worker's own from-scratch env (B1 refresh row, plus the base keys every stage child
    needs, e.g. PATH): never LANGSMITH_* or AWS_*. This is what build_child_env further filters
    per stage, so it must be a superset of everything any child is allowed to see."""
    src = os.environ if env is None else env
    keys = set(WORKER_KEYS) | set(BASE_KEYS)
    out = {k: v for k, v in src.items() if k in keys}
    for k, v in src.items():
        if any(k.startswith(p) for p in WORKER_PREFIXES):
            out[k] = v
    return out


def refresh_config() -> Config:
    """Reads REFRESH_* from the environment, validated once. Raises ValueError on a bad value."""
    raw = {}
    for key, (default, caster) in REFRESH_DEFAULTS.items():
        val = os.environ.get(key)
        try:
            raw[key] = caster(val) if val not in (None, "") else default
        except ValueError:
            raise ValueError(f"{key} must be a valid {caster.__name__}") from None
    if raw["REFRESH_ACL_INTERVAL_S"] < 1 or raw["REFRESH_DELTA_INTERVAL_S"] < 1 or raw["REFRESH_SLO_P95_S"] < 1:
        raise ValueError("REFRESH_ACL_INTERVAL_S, REFRESH_DELTA_INTERVAL_S and REFRESH_SLO_P95_S must be >= 1")
    if not (0 <= raw["REFRESH_DELTA_OFFSET_S"] < raw["REFRESH_DELTA_INTERVAL_S"]):
        raise ValueError("REFRESH_DELTA_OFFSET_S must be 0 <= x < REFRESH_DELTA_INTERVAL_S")
    if not re.fullmatch(r"([01][0-9]|2[0-3]):[0-5][0-9]", raw["REFRESH_RECONCILE_AT"]):
        raise ValueError("REFRESH_RECONCILE_AT must be HH:MM, 00:00 to 23:59 (24h, host local time)")
    return Config(acl_interval_s=raw["REFRESH_ACL_INTERVAL_S"], delta_interval_s=raw["REFRESH_DELTA_INTERVAL_S"],
                  delta_offset_s=raw["REFRESH_DELTA_OFFSET_S"], reconcile_at=raw["REFRESH_RECONCILE_AT"],
                  slo_p95_s=raw["REFRESH_SLO_P95_S"])


class _SpaceIdMissing(Exception):
    pass


def _require_space_id() -> str:
    space_id = os.environ.get("CONFLUENCE_SPACE_ID", "")
    if not re.fullmatch(r"[0-9]+", space_id):
        raise _SpaceIdMissing("CONFLUENCE_SPACE_ID must be set to a numeric space id")
    return space_id


def run_once(job: str, root: Path, data_dir: Path, cfg: Config, *, allow_mass_delete: bool = False,
             ids: list[str] | None = None, space: str | None = None, on_spawn=None,
             clear_pending_delta: bool = False, stop_event=None) -> tuple[int, "object"]:
    """Acquires the per-job lock, runs the job, releases it. Returns (exit_code, JobResult|None):
    result is None only when the lock was busy (nothing was attempted at all)."""
    lock = Lock.acquire(data_dir)
    if lock is None:
        log.info("refresh.skip reason=locked job=%s", job)
        # lock_busy_since lives in its own file (never state.json): see state.py's comment. This
        # write never touches, and can never be clobbered by, the lock holder's own state.json writes.
        # Note: there is a narrow, low-impact unlocked race here (a losing process can write a
        # stale timestamp just after a fresh holder cleared the file), which could cause an
        # occasional spurious refresh.lock_stuck ERROR during a legitimate long-running job. Left
        # as-is rather than over-engineered: worst case is one extra log line, never lost data.
        busy_since = read_lock_busy_since(data_dir)
        now = datetime.now(timezone.utc)
        if busy_since is None:
            mark_lock_busy_since(data_dir, now.isoformat())
        else:
            try:
                stuck_for = (now - datetime.fromisoformat(busy_since)).total_seconds()
            except (ValueError, TypeError):
                # ValueError: not a valid ISO string at all. TypeError: a naive (no-timezone) ISO
                # string parses fine via fromisoformat but then raises on `now - naive` (mixing
                # aware and naive datetimes). Either way: treat as "no timestamp recorded", not a
                # crash (this escaping used to cause refresh.tick_failed spam / a run-once crash).
                stuck_for = 0
                mark_lock_busy_since(data_dir, now.isoformat())
            if stuck_for >= 300:
                log.error("refresh.lock_stuck since=%s", busy_since)
        return EXIT_FAILED, None
    try:
        clear_lock_busy_since(data_dir)
        state = read_state(data_dir)
        result = execute_job(job, root, data_dir, worker_env(), state, cfg, allow_mass_delete=allow_mass_delete,
                              ids=ids, space=space, lock_fd=lock.fd, on_spawn=on_spawn,
                              clear_pending_delta=clear_pending_delta, stop_event=stop_event)
        return (EXIT_OK if result.ok else EXIT_FAILED), result
    finally:
        lock.release()


def _do_reindex(args, root: Path, data_dir: Path, cfg: Config) -> int:
    if sum([bool(args.page), bool(args.space)]) != 1:
        print("reindex needs --page ID (repeatable) or --space ID (not both)", file=sys.stderr)
        return EXIT_CONFIG
    if args.page:
        for pid in args.page:
            if not re.fullmatch(r"[0-9]+", pid):
                print(f"--page must be numeric: {pid!r}", file=sys.stderr)
                return EXIT_CONFIG
        if len(set(args.page)) > 100:
            print("reindex accepts at most 100 unique --page ids per invocation", file=sys.stderr)
            return EXIT_CONFIG
    if args.space and args.space != os.environ.get("CONFLUENCE_SPACE_ID"):
        print("--space must equal the configured CONFLUENCE_SPACE_ID", file=sys.stderr)
        return EXIT_CONFIG

    if args.inline:
        ec, _ = run_once("reindex", root, data_dir, cfg, ids=args.page, space=args.space)
        return ec

    kind = "space" if args.space else "pages"
    _, request_id = write_request(data_dir, kind, ids=args.page, space_id=args.space)
    if not args.wait:
        return EXIT_OK
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        done = request_done_result(data_dir, request_id)
        if done is not None:
            if done["result"] == "auth_failed":
                return 3
            return EXIT_OK if done["result"] == "ok" else EXIT_FAILED
        time.sleep(1)
    return EXIT_FAILED  # timeout


def _valid_spool_record(r: dict, configured_space_id: str | None) -> bool:
    """Validated BEFORE anything in it reaches a subprocess argv or bookkeeping: must be a dict
    (guards a top-level JSON array or scalar), a request_id matching write_request()'s own format
    (uuid4().hex: 32 lowercase hex chars -- rejecting anything else closes a path-traversal hole,
    since mark_requests_done() uses request_id as a bare filename fragment under done/), kind in
    {pages, space}, and for kind=pages a list of at most 100 unique numeric-id strings (never an
    int, never null); for kind=space the space_id must equal the worker's own configured
    CONFLUENCE_SPACE_ID."""
    if not isinstance(r, dict):
        return False
    request_id = r.get("request_id")
    if not (isinstance(request_id, str) and re.fullmatch(r"[0-9a-f]{32}", request_id)):
        return False
    kind = r.get("kind")
    if kind == "pages":
        ids = r.get("ids")
        if not isinstance(ids, list) or not ids or len(ids) > 100:
            return False
        return all(isinstance(i, str) and re.fullmatch(r"[0-9]+", i) for i in ids)
    if kind == "space":
        space_id = r.get("space_id")
        return isinstance(space_id, str) and space_id == configured_space_id
    return False


def _select_reindex_batch(valid: list[dict]) -> tuple[list[str], list[dict]]:
    """Consumes whole requests IN ORDER (oldest spool file first), always taking at least the
    first one even if it alone is the full 100 (an individual request is already capped at 100 ids
    at write time), adding more requests only while the running total stays at or under 100. This
    guarantees every tick makes forward progress and every request is eventually consumed: the old
    "sorted union of all ids, then slice [:100]" approach could pick 100 ids that belonged to no
    single complete request, consuming NOTHING and re-hitting Confluence with the same non-progress
    batch forever whenever two requests' ids didn't happen to sort-interleave into one batch."""
    seen: set[str] = set()
    consumed: list[dict] = []
    for i, r in enumerate(valid):
        candidate = seen | set(r.get("ids", []))
        if i > 0 and len(candidate) > 100:
            break
        seen = candidate
        consumed.append(r)
    return sorted(seen, key=int), consumed


def _run_pending_reindex(root: Path, data_dir: Path, cfg: Config, on_spawn=None) -> bool:
    """Returns True if a reindex job was actually attempted (lock acquired), False if there was
    nothing to do or the lock was busy. The caller (scheduler_tick) uses this to decide whether the
    tick made real progress or should let serve()'s loop sleep instead of spinning."""
    reqs = pending_requests(data_dir)
    if not reqs:
        return False
    configured_space_id = os.environ.get("CONFLUENCE_SPACE_ID")
    valid = []
    for r in reqs:
        if not _valid_spool_record(r, configured_space_id):
            log.info("refresh.reindex_rejected file=%s", r["_path"].name)
            reject_request(data_dir, r["_path"])
            continue
        valid.append(r)
    if not valid:
        return False
    space_reqs = [r for r in valid if r["kind"] == "space"]
    if space_reqs:
        # A space request wins outright and consumes ALL current requests (space and pages alike).
        consumed = valid
        space_id = space_reqs[0].get("space_id")
        ec, result = run_once("reindex", root, data_dir, cfg, space=space_id, on_spawn=on_spawn)
    else:
        batch, consumed = _select_reindex_batch(valid)
        ec, result = run_once("reindex", root, data_dir, cfg, ids=batch, on_spawn=on_spawn)
    if result is None:
        # The lock was busy: nothing was attempted at all. Leave every request file in place
        # untouched for the next poll, rather than marking real, un-run work as "failed".
        return False
    run_id = result.run_id
    outcome = "ok" if ec == EXIT_OK else ("auth_failed" if result.reason == "auth_failed" else "failed")
    mark_requests_done(data_dir, [r["request_id"] for r in consumed], run_id, outcome)
    for r in consumed:
        r["_path"].unlink(missing_ok=True)
    prune_spool_terminal_dirs(data_dir)
    return True


def _build_status_or_log(data_dir: Path, cfg: Config) -> dict:
    """A wrong/leftover field in state.json must never crash silently: log the exact reason, once,
    before letting the ValidationError propagate (the CLI exits non-zero; the HTTP route's own
    generic 500 handling in rag_common.http still applies for `GET /status`)."""
    from jsonschema import ValidationError
    try:
        return build_index_status(data_dir, cfg)
    except ValidationError as e:
        where = "/".join(str(p) for p in e.absolute_path) or "(root)"
        log.error("refresh.status_invalid error=%s violates %s", where, e.validator)
        raise


def _status_cmd(args, data_dir: Path, cfg: Config) -> int:
    if sum([args.pages, args.json, args.slo]) > 1:
        print("--pages, --json and --slo are mutually exclusive", file=sys.stderr)
        return EXIT_CONFIG
    if args.slo:
        line, ec = slo_report(data_dir, args.days, cfg.slo_p95_s)
        print(line)
        return ec
    body = _build_status_or_log(data_dir, cfg)
    if args.json:
        print(json.dumps(body))
    elif args.pages:
        th = body["thresholds"]
        for row in page_rows(data_dir, th["acl_stale_s"]):
            print(f"{row['page_id']} confluence_version={row.get('confluence_version', '-')} "
                  f"indexed_version={row.get('indexed_version', '-')} access={row['access']} "
                  f"change_age_s={row.get('age_s', '-')}" + (" stale" if row.get("stale") else ""))
    else:
        print(f"state: {body['state']}")
        for name, j in body["jobs"].items():
            print(f"  {name}: last_ok_at={j.get('last_ok_at')} last_run_at={j.get('last_run_at')} "
                  f"consecutive_failures={j['consecutive_failures']} last_failure={j.get('last_failure')}")
        print(f"content_watermark={body.get('content_watermark')} acl_synced_at={body.get('acl_synced_at')} "
              f"reconciled_at={body.get('reconciled_at')}")
        print(f"lag: {body['lag']}")
    if body["state"] == "auth_failed":
        return 3
    return EXIT_OK if body["state"] == "ok" else EXIT_FAILED


def _log_blocked_once(state: dict, blocked_logged: dict, data_dir: Path) -> None:
    reason = "auth_failed" if state.get("auth_failed_since") else (
        "backoff" if (state["backoff"]["confluence"]["until"] or state["backoff"]["db"]["until"]) else None)
    if reason and blocked_logged["reason"] != reason:
        log.info("refresh.skip reason=%s job=all", reason)
    blocked_logged["reason"] = reason
    # The hourly repeated ERROR must fire even while auth_failed blocks EVERY job (due_jobs()
    # returns [] in that state, so no ingest step ever runs again to trigger it from
    # _apply_backoff): the scheduler loop itself re-logs it here, on the same once-per-hour cadence,
    # using the same dedicated file (never a state.json read-modify-write from this unlocked path).
    if state.get("auth_failed_since"):
        now = datetime.now(timezone.utc)
        last = read_last_auth_log_at(data_dir)
        if last is None or (now - datetime.fromisoformat(last)).total_seconds() >= 3600:
            log.error("refresh.auth_failed since=%s", state["auth_failed_since"])
            write_last_auth_log_at(data_dir, now.isoformat())


def scheduler_tick(root: Path, data_dir: Path, cfg: Config, started_at: datetime, blocked_logged: dict, *,
                    on_spawn=None, stop_event=None) -> bool:
    """Runs at most ONE job (the highest-priority due one), against a state read FRESH right here,
    then returns. The caller (serve()'s loop) calls this again immediately (re-reading state fresh
    again) as long as something is still due, and only sleeps once nothing is. This is deliberate:
    state must never be read once per tick and then written back later based on that stale copy --
    an earlier job in the same tick (or a concurrent lock holder) may have already persisted its
    own results in the meantime, and a stale write-back would silently revert them (dirty, backoff,
    auth_failed_since, job bookkeeping). A module-level function (not a closure inside serve()) so
    it can be exercised directly by tests, against the real scheduling code, not a hand-rolled copy.
    Returns True if a job was actually run (so the caller should check again immediately), False if
    nothing was due (so the caller should sleep)."""
    now = datetime.now(timezone.utc)
    state = read_state(data_dir)
    _log_blocked_once(state, blocked_logged, data_dir)
    reqs = pending_requests(data_dir)
    due = due_jobs(state, now, cfg, drift_pending=state.get("pending_delta", False),
                   pending_reindex=bool(reqs), started_at=started_at, startup_acl_done=True)
    if not due:
        return False
    job = due[0]  # highest priority; the NEXT call re-reads state fresh again (see above)
    if job == "reindex":
        attempted = _run_pending_reindex(root, data_dir, cfg, on_spawn=on_spawn)
    else:
        _ec, result = run_once(job, root, data_dir, cfg, on_spawn=on_spawn, clear_pending_delta=(job == "delta"),
                                stop_event=stop_event)
        attempted = result is not None  # None means the lock was busy: nothing was attempted
    sweep_stray_spool_tmp(data_dir)
    # Only report progress (so the caller checks again immediately) when a job was ACTUALLY
    # attempted. A busy lock means nothing ran at all: returning True here would spin serve()'s
    # loop at ~100% CPU logging refresh.skip reason=locked forever instead of sleeping, exactly on
    # the operator workflow the README recommends (running `refresh run-once` while the worker is
    # up) and whenever a restarted worker finds an orphaned stage child still holding the lock fd.
    return attempted


def try_startup_sweep(data_dir: Path) -> bool:
    """A SINGLE non-blocking attempt at the once-only startup sweep/clear (sweep_tmp on
    data/refresh and its run dirs; clear auth_failed_since and both backoff families). Returns
    True on success. Never gives up on its own: if the lock is busy, the caller (serve()'s loop)
    calls this again every tick until it succeeds -- at THIS process's first successful
    acquisition, however many ticks that takes, not only if it happens to succeed within some
    initial window (a lock busy for longer than an arbitrary startup deadline used to mean
    auth_failed/backoff from a previous crash could survive the documented recovery restart
    forever). A module-level function so it is directly testable against the real Lock, not a
    hand-rolled copy."""
    lock = Lock.acquire(data_dir)
    if lock is None:
        return False
    try:
        from rag_common import sweep_tmp
        sweep_tmp(data_dir / "refresh")
        runs_dir = data_dir / "refresh" / "runs"
        if runs_dir.is_dir():
            for d in runs_dir.iterdir():
                if d.is_dir():
                    sweep_tmp(d)
        state = read_state(data_dir)
        state["auth_failed_since"] = None
        state["backoff"] = {"confluence": {"failures": 0, "until": None, "reason": None},
                             "db": {"failures": 0, "until": None, "reason": None}}
        write_state(data_dir, state)
        clear_last_auth_log_at(data_dir)
        return True
    finally:
        lock.release()


def kill_current_stage_with_retry(current_pgid: list, scheduler_thread, overall_deadline_s: float = 20,
                                   poll_s: float = 1, killpg=os.killpg) -> None:
    """Kills whatever process group `current_pgid[0]` names, retrying every `poll_s` seconds until
    `scheduler_thread` (anything with `.is_alive()`/`.join(timeout)`) finishes or the overall
    deadline passes, then sends a final SIGKILL to whatever is current. A single one-shot
    "kill whatever pgid we saw right now, then give up" can miss a stage that Popen() only starts
    AFTER execute_job()'s stop_event check already passed (a narrow, unavoidable race), leaving it
    orphaned with no timeout supervision -- retrying catches a pgid that only appears on a later
    pass. A module-level function (not inlined in serve()'s _term closure) so it is directly
    testable against a real spawned process, not a hand-rolled copy of the logic."""
    deadline = time.monotonic() + overall_deadline_s
    while scheduler_thread is not None and scheduler_thread.is_alive() and time.monotonic() < deadline:
        pgid = current_pgid[0]
        if pgid is not None:
            try:
                killpg(pgid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                # PermissionError: on some platforms, signalling a process group whose
                # leader has already exited (but not yet been reaped) is refused rather than
                # raising ProcessLookupError; either way there is nothing left to kill.
                pass
        scheduler_thread.join(timeout=poll_s)
    if scheduler_thread is not None and scheduler_thread.is_alive():
        # The retry loop gave up at the overall deadline with the scheduler thread still running:
        # the operator gets no other signal that a child may be orphaned once this process exits.
        log.error("refresh.shutdown_timeout pgid=%s", current_pgid[0] or "unknown")
    pgid = current_pgid[0]
    if pgid is not None:
        try:
            killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def serve(port: int, root: Path, data_dir: Path, cfg: Config) -> int:
    log.info("refresh.start")
    stop = threading.Event()
    started_at = datetime.now(timezone.utc)
    current_pgid: list[int | None] = [None]
    scheduler_thread: threading.Thread | None = None

    def on_spawn(proc) -> None:
        if proc is None:
            current_pgid[0] = None
        else:
            try:
                current_pgid[0] = os.getpgid(proc.pid)
            except ProcessLookupError:
                current_pgid[0] = None

    def status_handler(_req: dict) -> dict:
        return _build_status_or_log(data_dir, cfg)

    routes = {"GET /status": h.Route(None, "index_status.v1", status_handler)}
    server = h.make_server(routes, port=port, service="refresh")

    def _term(signum, frame):
        # (1) stop the scheduler from starting a new job.
        stop.set()
        # (2) kill the currently running (or about-to-run) stage's process group; see
        # kill_current_stage_with_retry's docstring for why this must retry, not check once.
        kill_current_stage_with_retry(current_pgid, scheduler_thread)
        # server.shutdown() would deadlock here: it blocks until serve_forever() (running on THIS
        # same main thread, merely interrupted to run this handler) notices and exits its loop,
        # which can never happen while we are still inside this handler. os._exit() below tears
        # down the whole process, socket included, so no explicit server shutdown is needed.
        code = 130 if signum == signal.SIGINT else 143
        os._exit(code)

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)

    startup_cleared = {"done": False}
    blocked_logged = {"reason": None}

    def loop():
        startup_cleared["done"] = try_startup_sweep(data_dir)
        if not startup_cleared["done"]:
            log.info("refresh.skip reason=locked job=startup_sweep")
        # First job on start: acl, unconditionally, before anything else. /health already answers
        # (serve_forever runs on the main thread, independent of this one).
        if not stop.is_set():
            run_once("acl", root, data_dir, cfg, on_spawn=on_spawn, stop_event=stop)
        while not stop.is_set():
            if not startup_cleared["done"]:
                startup_cleared["done"] = try_startup_sweep(data_dir)  # retried every tick until it succeeds once
            try:
                progressed = scheduler_tick(root, data_dir, cfg, started_at, blocked_logged,
                                            on_spawn=on_spawn, stop_event=stop)
            except Exception as e:  # noqa: BLE001 - a bad tick must never kill the scheduler thread
                # Type name only, never str(e) or the traceback body: a spool file's own content
                # (attacker-controlled, since it lands on disk before any validation runs) or a
                # driver error could otherwise leak into the log.
                log.error("refresh.tick_failed error=%s", type(e).__name__)
                progressed = False
            if not progressed:
                stop.wait(REINDEX_POLL_S)

    scheduler_thread = threading.Thread(target=loop, daemon=True)
    scheduler_thread.start()
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return EXIT_OK


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="refresh")
    p.add_argument("--root", help="repo root (default: RAG_ROOT or parents[4] of this file)")
    sub = p.add_subparsers(dest="cmd", required=True)

    srv = sub.add_parser("serve")
    srv.add_argument("--port", type=int, default=None)

    ro = sub.add_parser("run-once")
    # Frozen CLI surface: reindex is its own subcommand (spool/coalescing semantics differ from a
    # bare job run), and rebuild is its own subcommand requiring --yes-drop-table. Neither is
    # reachable here: `run-once --job rebuild` must never be able to drop the vector table without
    # that confirmation.
    ro.add_argument("--job", required=True, choices=("acl", "delta", "reconcile"))
    ro.add_argument("--allow-mass-delete", action="store_true")

    ri = sub.add_parser("reindex")
    ri.add_argument("--page", action="append")
    ri.add_argument("--space")
    ri.add_argument("--wait", action="store_true")
    ri.add_argument("--inline", action="store_true")

    st = sub.add_parser("status")
    st.add_argument("--pages", action="store_true")
    st.add_argument("--json", action="store_true")
    st.add_argument("--slo", action="store_true")
    st.add_argument("--days", type=int, default=7)

    rb = sub.add_parser("rebuild")
    rb.add_argument("--yes-drop-table", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    args = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    root = root_dir(args.root)
    data_dir = _data_dir()

    try:
        cfg = refresh_config()
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return EXIT_CONFIG

    try:
        if args.cmd == "status":
            return _status_cmd(args, data_dir, cfg)
        _require_space_id()
        if args.cmd == "serve":
            port = args.port or DEFAULT_PORT
            return serve(port, root, data_dir, cfg)
        if args.cmd == "run-once":
            if args.allow_mass_delete and args.job != "reconcile":
                print("--allow-mass-delete is only reachable via run-once --job reconcile", file=sys.stderr)
                return EXIT_CONFIG
            ec, _ = run_once(args.job, root, data_dir, cfg, allow_mass_delete=args.allow_mass_delete)
            return ec
        if args.cmd == "reindex":
            if not args.page and not args.space:
                print("reindex needs --page ID (repeatable) or --space ID", file=sys.stderr)
                return EXIT_CONFIG
            return _do_reindex(args, root, data_dir, cfg)
        if args.cmd == "rebuild":
            if not args.yes_drop_table:
                print("refresh rebuild needs --yes-drop-table to confirm (refusing: nothing dropped)", file=sys.stderr)
                return EXIT_CONFIG
            # allow_mass_delete=False: mass-delete is reachable only via
            # `run-once --job reconcile --allow-mass-delete`, never implicitly through rebuild.
            # rebuild's `ingest full` step still runs the normal (non-mass-delete) guard.
            ec, _ = run_once("rebuild", root, data_dir, cfg, allow_mass_delete=False)
            if ec == EXIT_OK:
                print("restart retrieve")
            return ec
    except (ValueError, _SpaceIdMissing) as e:
        print(str(e), file=sys.stderr)
        return EXIT_CONFIG
    return EXIT_CONFIG


if __name__ == "__main__":
    raise SystemExit(main())
