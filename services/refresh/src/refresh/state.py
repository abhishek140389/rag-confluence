"""data/refresh/ bookkeeping: the worker lock (acquired per job, never for the worker's whole
lifetime), state.json (job history + dirty flag + backoff; internal, NOT a contract), the reindex
spool, and the lag history used by `status --slo`. Every write goes through rag_common.write_atomic,
so a crash never leaves a half-written file."""
import fcntl
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from rag_common import write_atomic

from refresh import JOB_NAMES

STATE_VERSION = 1


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def refresh_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "refresh"


def lock_path(data_dir: Path) -> Path:
    return refresh_dir(data_dir) / ".lock"


class Lock:
    """fcntl.flock(LOCK_EX|LOCK_NB) on <DATA_DIR>/refresh/.lock, acquired PER JOB (not for the
    worker's whole lifetime): the scheduler loop, `run-once`, `reindex --inline` and `rebuild` all
    acquire it at job start and release it at job end, so a `run-once` invocation can always run
    between two scheduler ticks. `fd` is a raw file descriptor, meant to be passed to every stage
    child via Popen(pass_fds=(fd,)): the lock is then held until the LAST holder of that fd closes
    it, worker or child, so a worker that dies mid-stage still blocks a second worker from starting
    a conflicting job while the child runs. We never call fcntl.flock(fd, LOCK_UN) anywhere: that
    would release the lock for a child that still shares the same fd. release() must only be called
    AFTER any child holding the fd has been reaped (killpg finished, proc.wait() returned).
    """

    def __init__(self, fd: int, path: Path):
        self.fd = fd
        self.path = path

    @classmethod
    def acquire(cls, data_dir: Path) -> "Lock | None":
        path = lock_path(data_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0)
        fd = os.open(path, flags, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return None
        return cls(fd, path)

    def release(self) -> None:
        """Closes the fd. This is the only way this module releases the lock (see the class
        docstring): never fcntl.flock(fd, LOCK_UN)."""
        try:
            os.close(self.fd)
        except OSError:
            pass


def default_state() -> dict:
    return {
        "v": STATE_VERSION,
        "dirty": False,
        "dirty_since": None,
        "dirty_run_id": None,
        "auth_failed_since": None,
        "backoff": {
            "confluence": {"failures": 0, "until": None, "reason": None},
            "db": {"failures": 0, "until": None, "reason": None},
        },
        "pending_delta": False,
        "last_drift_delta_at": None,
        "current": None,
        # Not part of the literal internal-state spec text, but needed so index_status.v1's
        # advancing fields (content_watermark, reconciled_at, counts) survive a restart: this
        # process is the only writer/reader of state.json, so storing them here (rather than
        # inventing a second internal file) is the smallest addition consistent with "internal
        # only, write_atomic, NOT a contract".
        "content_watermark": None,
        "reconciled_at": None,
        "counts": {},
        "jobs": {
            name: {"last_run_at": None, "last_ok_at": None, "next_run_at": None,
                   "consecutive_failures": 0, "last_failure": None}
            for name in JOB_NAMES
        },
    }


def read_state(data_dir: Path) -> dict:
    path = refresh_dir(data_dir) / "state.json"
    if not path.exists():
        return default_state()
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return default_state()
    base = default_state()
    for k, v in data.items():
        if k == "jobs" and isinstance(v, dict):
            base["jobs"].update(v)
        elif k == "backoff" and isinstance(v, dict):
            base["backoff"].update(v)
        else:
            base[k] = v
    return base


def write_state(data_dir: Path, state: dict) -> None:
    write_atomic(refresh_dir(data_dir) / "state.json", json.dumps(state))


# ---------------------------------------------------------------------------
# Lock-busy bookkeeping lives in its OWN small file, deliberately never inside state.json: a
# process that loses the lock race writes here WITHOUT holding the lock, so if this bookkeeping
# shared state.json with the actual lock holder's own writes, the two could race and the loser's
# unlocked read-modify-write could clobber whatever the holder just persisted (or vice versa). A
# tiny dedicated file makes that class of corruption structurally impossible.
# ---------------------------------------------------------------------------

def _lock_busy_path(data_dir: Path) -> Path:
    return refresh_dir(data_dir) / "lock_busy_since.txt"


def read_lock_busy_since(data_dir: Path) -> str | None:
    path = _lock_busy_path(data_dir)
    if not path.exists():
        return None
    try:
        text = path.read_text().strip()
        return text or None
    except OSError:
        return None


def mark_lock_busy_since(data_dir: Path, when: str) -> None:
    write_atomic(_lock_busy_path(data_dir), when)


def clear_lock_busy_since(data_dir: Path) -> None:
    _lock_busy_path(data_dir).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# The hourly auth_failed re-log timestamp lives in its own file for the same reason as
# lock_busy_since above: it must be updatable from the scheduler loop (which does not hold the
# lock, since nothing is running) WITHOUT a read-modify-write of the shared state.json that a
# concurrent job (or the lock holder) could clobber or be clobbered by.
# ---------------------------------------------------------------------------

def _last_auth_log_path(data_dir: Path) -> Path:
    return refresh_dir(data_dir) / "last_auth_log_at.txt"


def read_last_auth_log_at(data_dir: Path) -> str | None:
    path = _last_auth_log_path(data_dir)
    if not path.exists():
        return None
    try:
        text = path.read_text().strip()
        return text or None
    except OSError:
        return None


def write_last_auth_log_at(data_dir: Path, when: str) -> None:
    write_atomic(_last_auth_log_path(data_dir), when)


def clear_last_auth_log_at(data_dir: Path) -> None:
    """Called wherever auth_failed_since is set back to None: a new auth failure within an hour
    of a previous, now-resolved one must log its own ERROR on re-entry, not stay silent because
    the old timestamp is still sitting there from before recovery."""
    _last_auth_log_path(data_dir).unlink(missing_ok=True)


def new_run_id(job: str) -> str:
    """<UTC %Y%m%dT%H%M%SZ>-<job>-<6 hex chars> (matches index_status.v1's run_id pattern)."""
    return f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{job}-{uuid.uuid4().hex[:6]}"


# ---------------------------------------------------------------------------
# Reindex spool: <DATA_DIR>/refresh/requests/<time_ns>-<pid>-<6hex>.json, written WITHOUT the lock
# (the CLI never blocks on the worker). requests/done/<request_id>.json and requests/rejected/ hold
# terminal outcomes; both are pruned (>24h) by the worker under the lock.
# ---------------------------------------------------------------------------

def spool_dir(data_dir: Path) -> Path:
    return refresh_dir(data_dir) / "requests"


def done_dir(data_dir: Path) -> Path:
    return spool_dir(data_dir) / "done"


def rejected_dir(data_dir: Path) -> Path:
    return spool_dir(data_dir) / "rejected"


def write_request(data_dir: Path, kind: str, *, ids: list[str] | None = None, space_id: str | None = None,
                   origin: str = "cli") -> tuple[Path, str]:
    """kind is 'pages' or 'space'. Returns (path, request_id). Never coalesces at write time (the
    worker coalesces at read time, per the spool's coalescing rule); a name collision is
    astronomically unlikely (time_ns + pid + 6 hex) but if it ever happened this would just
    overwrite that one file, which is harmless (same semantics, same or later requested_at)."""
    d = spool_dir(data_dir)
    request_id = uuid.uuid4().hex
    name = f"{time.time_ns()}-{os.getpid()}-{uuid.uuid4().hex[:6]}.json"
    path = d / name
    body = {"v": 1, "kind": kind, "requested_at": now_iso(), "request_id": request_id, "origin": origin}
    if kind == "pages":
        body["ids"] = sorted(set(ids or []))
    else:
        body["space_id"] = space_id
    write_atomic(path, json.dumps(body))
    return path, request_id


def pending_requests(data_dir: Path) -> list[dict]:
    d = spool_dir(data_dir)
    if not d.is_dir():
        return []
    out = []
    for f in sorted(d.glob("[0-9]*.json")):
        try:
            data = json.loads(f.read_text())
            record = {**data, "_path": f} if isinstance(data, dict) else {"_path": f, "_malformed": True}
        except (OSError, ValueError, TypeError):
            # TypeError: `**data` on a non-mapping top-level JSON value (e.g. a bare array or a
            # scalar) raises TypeError, not ValueError; a malformed spool file must never crash the
            # scheduler loop, only ever get rejected by the caller's own validation.
            record = {"_path": f, "_malformed": True}
        out.append(record)
    return out


def reject_request(data_dir: Path, path: Path) -> None:
    d = rejected_dir(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    path.rename(d / path.name)


def mark_requests_done(data_dir: Path, request_ids: list[str], run_id: str, result: str) -> None:
    d = done_dir(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    for rid in request_ids:
        write_atomic(d / f"{rid}.json", json.dumps(
            {"request_id": rid, "run_id": run_id, "result": result, "finished_at": now_iso()}
        ))


def request_done_result(data_dir: Path, request_id: str) -> dict | None:
    path = done_dir(data_dir) / f"{request_id}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def prune_spool_terminal_dirs(data_dir: Path, older_than_s: float = 86400) -> None:
    cutoff = time.time() - older_than_s
    for d in (done_dir(data_dir), rejected_dir(data_dir)):
        if not d.is_dir():
            continue
        for f in d.iterdir():
            try:
                if f.stat().st_mtime < cutoff:
                    f.unlink()
            except OSError:
                pass


def sweep_stray_spool_tmp(data_dir: Path, older_than_s: float = 3600) -> int:
    """requests/ is never touched by rag_common.sweep_tmp (the CLI writes there without the lock):
    the worker removes its own stray *.tmp files older than older_than_s instead."""
    d = spool_dir(data_dir)
    if not d.is_dir():
        return 0
    removed, cutoff = 0, time.time() - older_than_s
    for f in d.glob("*.tmp"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
                removed += 1
        except OSError:
            pass
    return removed


# ---------------------------------------------------------------------------
# Lag history: one line per changed page, read back by `status --slo` and `status --pages`.
# ---------------------------------------------------------------------------

def history_path(data_dir: Path) -> Path:
    return refresh_dir(data_dir) / "history.jsonl"


def append_history(data_dir: Path, rec: dict) -> None:
    path = history_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def read_history(data_dir: Path, days: int) -> list[dict]:
    path = history_path(data_dir)
    if not path.exists():
        return []
    cutoff = time.time() - days * 86400
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            when = datetime.fromisoformat(rec["edited_at"])
        except (ValueError, KeyError):
            continue
        if when.timestamp() >= cutoff:
            out.append(rec)
    return out


def trim_history(data_dir: Path, days: int = 35) -> None:
    """Routine maintenance the reconcile job (only) performs: drop lines older than `days`."""
    path = history_path(data_dir)
    if not path.exists():
        return
    cutoff = time.time() - days * 86400
    kept = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            when = datetime.fromisoformat(rec["edited_at"])
        except (ValueError, KeyError):
            continue
        if when.timestamp() >= cutoff:
            kept.append(line)
    write_atomic(path, "".join(line + "\n" for line in kept))
