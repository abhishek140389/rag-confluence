"""Builds index_status.v1 from state.json (internal) plus data/acl/acl.json's own synced_at
(never cached by refresh) and history.jsonl, and the `status --slo`/`--pages` reports. Reads only
contract artefacts: never _state.json, _crawl.json, _drift.json, the embed manifest or
_failed.jsonl, and never Postgres."""
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

from rag_common import check, load_jsonl
from rag_common.acl import OPEN, allowed_pages

from refresh.state import read_history, read_state


def acl_synced_at(data_dir: Path) -> str | None:
    """Re-read fresh from data/acl/acl.json on every call: refresh never caches this itself."""
    path = data_dir / "acl" / "acl.json"
    try:
        return json.loads(path.read_text()).get("synced_at")
    except (OSError, ValueError, KeyError):
        return None


def thresholds(acl_interval_s: int, delta_interval_s: int) -> dict:
    return {"acl_stale_s": 3 * acl_interval_s, "delta_stale_s": 3 * delta_interval_s,
            "reconcile_stale_s": 93600}  # fixed 26h, not derived from REFRESH_RECONCILE_AT


def derive_state(status_fields: dict, now: datetime, th: dict) -> str:
    """Pure function, exact precedence: auth_failed > failing > stale > ok."""
    if status_fields.get("auth_failed_since"):
        return "auth_failed"
    jobs = status_fields["jobs"]
    if (jobs.get("acl", {}).get("consecutive_failures", 0) >= 2
            or jobs.get("delta", {}).get("consecutive_failures", 0) >= 2
            or jobs.get("reconcile", {}).get("consecutive_failures", 0) >= 1):
        return "failing"
    synced = status_fields.get("acl_synced_at")
    if synced is None or (now - datetime.fromisoformat(synced)).total_seconds() > th["acl_stale_s"]:
        return "stale"
    delta_ok = jobs.get("delta", {}).get("last_ok_at")
    if delta_ok is None or (now - datetime.fromisoformat(delta_ok)).total_seconds() > th["delta_stale_s"]:
        return "stale"
    reconciled = status_fields.get("reconciled_at")
    if reconciled is None or (now - datetime.fromisoformat(reconciled)).total_seconds() > th["reconcile_stale_s"]:
        return "stale"
    return "ok"


def _omit_none(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}


def _job_body(j: dict, next_run_at: str | None) -> dict:
    out = {"consecutive_failures": j.get("consecutive_failures", 0)}
    for k in ("last_run_at", "last_ok_at"):
        if j.get(k) is not None:
            out[k] = j[k]
    if next_run_at is not None:
        out["next_run_at"] = next_run_at
    if j.get("last_failure") is not None:
        out["last_failure"] = j["last_failure"]
    return out


def _next_run_at(state: dict, now: datetime, cfg) -> dict[str, str | None]:
    """acl and delta have a grid; reindex and rebuild never do (spool/human-only); reconcile's own
    clock-time schedule is reported too. Omitted entirely while auth_failed (nothing is scheduled)."""
    from refresh.orchestrator import next_grid_after, today_at_local, _parse_hhmm
    if state.get("auth_failed_since"):
        return {}
    out: dict[str, str | None] = {}
    for name, interval, offset in (("acl", cfg.acl_interval_s, 0), ("delta", cfg.delta_interval_s, cfg.delta_offset_s)):
        last = state["jobs"].get(name, {}).get("last_run_at")
        if last is None:
            continue  # never run yet: unknown until the worker actually starts (omitted, not null)
        nxt = next_grid_after(datetime.fromisoformat(last), interval, now, offset_s=offset)
        out[name] = nxt.isoformat()
    at = _parse_hhmm(cfg.reconcile_at)
    today_at = today_at_local(now, at)
    out["reconcile"] = (today_at if today_at > now else today_at + timedelta(days=1)).isoformat()
    return out


def build_index_status(data_dir: Path, cfg, *, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    state = read_state(data_dir)
    th = thresholds(cfg.acl_interval_s, cfg.delta_interval_s)
    fields = {"jobs": state["jobs"], "auth_failed_since": state.get("auth_failed_since"),
              "acl_synced_at": acl_synced_at(data_dir), "reconciled_at": state.get("reconciled_at")}
    lag_rows = read_history(data_dir, days=7)
    lag = _lag_block(lag_rows, 7, cfg.slo_p95_s)
    next_runs = _next_run_at(state, now, cfg)
    body = _omit_none({
        "schema_version": 1,
        "generated_at": now.isoformat(),
        "state": derive_state(fields, now, th),
        "dirty": state["dirty"],
        "reindex_pending": _reindex_pending(data_dir),
        "content_watermark": state.get("content_watermark"),
        "acl_synced_at": fields["acl_synced_at"],
        "reconciled_at": state.get("reconciled_at"),
        "auth_failed_since": state.get("auth_failed_since"),
        "current": state.get("current"),
        "jobs": {name: _job_body(j, next_runs.get(name)) for name, j in state["jobs"].items()},
        "backoff": {
            "confluence": _omit_none(state["backoff"]["confluence"]),
            "db": _omit_none(state["backoff"]["db"]),
        },
        "thresholds": th,
        "lag": lag,
        "counts": state.get("counts", {}),
    })
    check(body, "index_status.v1")
    return body


def _reindex_pending(data_dir: Path) -> int:
    from refresh.state import pending_requests
    return len(pending_requests(data_dir))


def _nearest_rank(sorted_values: list[float], p: float) -> float:
    idx = max(0, math.ceil(p * len(sorted_values)) - 1)
    return sorted_values[min(idx, len(sorted_values) - 1)]


def _lag_block(rows: list[dict], window_days: int, target_p95_s: int) -> dict:
    lags = sorted(r["lag_s"] for r in rows)
    out = {"window_days": window_days, "pages": len(lags), "target_p95_s": target_p95_s}
    if lags:
        out["p50_s"] = int(round(_nearest_rank(lags, 0.5)))
        out["p95_s"] = int(round(_nearest_rank(lags, 0.95)))
        out["max_s"] = int(round(lags[-1]))
    return out


def slo_report(data_dir: Path, days: int, threshold_s: int) -> tuple[str, int]:
    rows = read_history(data_dir, days)
    lags = sorted(r["lag_s"] for r in rows)
    if not lags:
        return "eval freshness p50_s=- p95_s=- max_s=- pages=0 NODATA", 0
    p50, p95, mx = _nearest_rank(lags, 0.5), _nearest_rank(lags, 0.95), lags[-1]
    passed = p95 <= threshold_s
    line = (f"eval freshness p50_s={p50:.0f} p95_s={p95:.0f} max_s={mx:.0f} "
            f"pages={len(lags)} {'PASS' if passed else 'FAIL'}")
    return line, (0 if passed else 1)


def page_rows(data_dir: Path, acl_stale_s: int) -> list[dict]:
    """One row per page id: union of the acl snapshot and data/chunks/*.jsonl. Loaded with a very
    long max_age (this is a read-only diagnostic view, not the live serving path), but flagged
    `stale` in the row if the snapshot's own synced_at is in fact older than acl_stale_s."""
    from rag_common.acl import AclUnavailable, load_snapshot
    acl_path = data_dir / "acl" / "acl.json"
    try:
        snap = load_snapshot(acl_path, 10 * 365 * 86400)  # a diagnostic view: never fails closed on age
    except AclUnavailable:
        snap = None
    allowed = allowed_pages(OPEN, snap) if snap else frozenset()
    snap_pages = snap.data["pages"] if snap else {}

    indexed: dict[str, int] = {}
    chunks_dir = data_dir / "chunks"
    if chunks_dir.is_dir():
        for f in sorted(chunks_dir.glob("[0-9]*.jsonl")):
            for c in load_jsonl(f, "chunk.v1"):
                pid, version = c["page_id"], c["version"]
                if version > indexed.get(pid, 0):
                    indexed[pid] = version

    stale = False
    if snap is not None:
        synced = snap.data.get("synced_at")
        if synced:
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(synced)).total_seconds()
            stale = age > acl_stale_s

    rows = []
    for pid in sorted(set(snap_pages) | set(indexed), key=lambda x: int(x)):
        page = snap_pages.get(pid)
        access = "absent" if page is None else ("open" if pid in allowed else "restricted")
        row = {"page_id": pid, "access": access}
        if page is not None:
            row["confluence_version"] = page["version"]
        if pid in indexed:
            row["indexed_version"] = indexed[pid]
        if stale:
            row["stale"] = True
        rows.append(row)
    return rows
