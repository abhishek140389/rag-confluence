import argparse
import hashlib
import json
import logging
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from rag_common import ValidationError, check, sweep_tmp, write_atomic

from .client import AuthFailed, ConfluenceClient, NotFound, OffSiteLink, parse_ts
from .sync import (
    AclUnreadable, MassDeleteRefused, PersonalSpaceRefused, _load_state, check_delete_guards, load_crawl, load_drift,
    newest, now_iso, refetch_pages, sync, sync_acl, sync_attachments, sync_pages_attachments,
)

# Exit codes shared by every stage CLI (contracts/stage_report.v1 description).
EXIT = {"ok": 0, "failed": 1, "rate_limited": 1, "db_unavailable": 1, "mass_delete_refused": 1, "auth_failed": 3,
        "config_error": 2}  # config_error is internal: the report says "failed" (the contract has no such result)


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    # httpx logs every request URL at INFO, including the signed, time-limited download URL a
    # redirect exposes in its query string. Never let that reach the log (decision 9).
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


log = logging.getLogger("ingest")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ingest", description="Confluence -> data/raw/")
    sub = p.add_subparsers(dest="mode", required=True)
    full = sub.add_parser("full", help="list everything, fetch what changed, delete what is gone (default)")
    full.add_argument("--report", type=Path, help="write a stage_report.v1 here")
    full.add_argument(
        "--allow-mass-delete", action="store_true",
        help="this run only: allow deleting more than max(3, 20%%) of the known pages or attachments",
    )
    acl = sub.add_parser("acl", help="permission and version snapshot: data/acl/acl.json, drift in data/raw/_drift.json")
    acl.add_argument("--report", type=Path)
    delta = sub.add_parser("delta", help="fetch what changed since the cursor (data/raw/_crawl.json); never deletes by absence")
    delta.add_argument("--report", type=Path)
    pages = sub.add_parser("pages", help="targeted re-index of page ids (or the whole configured space), with confirmed deletes")
    pages.add_argument("--report", type=Path)
    target = pages.add_mutually_exclusive_group(required=True)
    target.add_argument("--id", action="append", dest="ids")
    target.add_argument("--space")
    return p


def _report(
    path: Path, mode: str, result: str, started: str, counts: dict, changed_pages: list, drift_pages: int | None = None,
) -> None:
    """Ids and counts only, never a title or an email (stage_report.v1). `changed` means data/raw changed,
    which `acl` never does: its signal to the worker is drift_pages."""
    changed = any(counts.get(k) for k in (
        "pages_changed", "pages_deleted", "attachments_downloaded",
        "attachments_rewritten", "attachments_removed",
    ))
    report = {
        "schema_version": 1, "stage": "ingest", "mode": mode, "result": result,
        "started_at": started, "finished_at": now_iso(), "changed": changed,
        "counts": counts, "changed_pages": changed_pages,
    }
    if result == "config_error":
        report["result"] = "failed"
    if drift_pages is not None:
        report["drift_pages"] = drift_pages
    check(report, "stage_report.v1")
    write_atomic(path, json.dumps(report))


def _run_full(client: ConfluenceClient, data_dir: Path, space_id: str | None, allow: bool, counts: dict, changed_pages: list) -> None:
    client.canary(space_id)  # 401, 403 or 404 raises AuthFailed before anything is read or removed
    raw = data_dir / "raw"
    for d in (raw, raw / "attachments"):
        if d.is_dir():
            sweep_tmp(d)
    # Both listings first (no bodies, no downloads), then the guards, then any write: a refused run
    # leaves data/raw byte-identical and fetches nothing. A listing failure also fails before any write.
    page_listing = list(client.list_page_versions(space_id))
    att_listing = list(client.list_attachments())
    counts.update(
        pages_listed=len(page_listing),
        attachments_listed=sum(1 for a in att_listing if a.get("status") == "current"),
    )
    check_delete_guards(data_dir, page_listing, att_listing, space_id, allow)
    pages = sync(client, data_dir, space_id, allow, page_listing)
    counts.update(
        pages_changed=len(pages.changed), pages_deleted=len(pages.deleted),
        pages_unchanged=pages.unchanged, pages_gone_404=len(pages.gone_404),
    )
    changed_pages.extend(pages.changed_pages)
    known = {pid: meta["space_id"] for pid, meta in _load_state(raw / "_state.json").items()}
    att = sync_attachments(client, data_dir, known, space_id, allow, att_listing)
    counts.update(
        attachments_kept=att.kept, attachments_downloaded=att.downloaded,
        attachments_unchanged=att.unchanged, attachments_rewritten=att.rewritten,
        attachments_download_failed=att.download_failed,
        attachments_deleted=len(att.deleted), attachments_removed=att.removed,
    )


def _att_counts(counts: dict, att) -> None:
    counts.update(
        attachments_kept=att.kept, attachments_downloaded=att.downloaded,
        attachments_unchanged=att.unchanged, attachments_rewritten=att.rewritten,
        attachments_download_failed=att.download_failed,
        attachments_deleted=len(att.deleted), attachments_removed=att.removed,
        attachments_unconfirmed=att.unconfirmed,
    )


def _run_delta(
    client: ConfluenceClient, data_dir: Path, space_id: str, overlap_s: int, counts: dict, changed_pages: list,
) -> None:
    client.canary(space_id)
    raw = data_dir / "raw"
    for d in (raw, raw / "attachments"):
        if d.is_dir():
            sweep_tmp(d)
    crawl = load_crawl(raw / "_crawl.json")
    cutoffs = {
        k: when - timedelta(seconds=overlap_s) if (when := parse_ts(crawl[k])) else None
        for k in ("pages_cursor", "attachments_cursor")
    }
    # Both listings first (bounded by the cursor), then any write. Nothing here is a full listing unless there is
    # no cursor, and even then nothing is deleted for being absent: only by-id evidence deletes.
    page_items = list(client.list_pages_modified(space_id, cutoffs["pages_cursor"]))
    att_items = list(client.list_attachments_modified(cutoffs["attachments_cursor"]))
    pages = sync(client, data_dir, space_id, listing=page_items, prune=False)
    # Drift ids: re-checked, but an id already settled under the same drift file (same sha256) is skipped, so a
    # page that stays flagged does not cost calls on every run. A fresh `ingest acl` that changes the file
    # changes the hash and re-checks everything once. Unresolved ids (unconfirmed) are never settled.
    drift_bytes = (raw / "_drift.json").read_bytes() if (raw / "_drift.json").exists() else b""
    sha = hashlib.sha256(drift_bytes).hexdigest() if drift_bytes else None
    all_drift = load_drift(raw / "_drift.json")
    done = set(crawl["drift_ok"]) if sha and sha == crawl["drift_sha256"] else set()
    handled = set(pages.changed) | set(pages.deleted) | set(pages.gone_404)  # the loader already dealt with these
    drift_ids = [p for p in all_drift if p not in handled and p not in done]
    drift, outcomes = refetch_pages(client, data_dir, space_id, drift_ids, force=False)
    alive = [p for p, o in outcomes.items() if o in ("stored", "current")]
    settled = {p for p, o in outcomes.items() if o != "unconfirmed"} | (handled & set(all_drift)) | (done & set(all_drift))
    att = sync_pages_attachments(client, data_dir, space_id, sorted(set(pages.changed) | set(alive)), att_items)
    changed_pages.extend(pages.changed_pages + drift.changed_pages)
    counts.update(
        pages_candidates=len(page_items), pages_changed=len(pages.changed) + len(drift.changed),
        pages_deleted=len(pages.deleted) + len(drift.deleted), pages_unchanged=pages.unchanged,
        pages_gone_404=len(pages.gone_404) + len(drift.gone_404), pages_unconfirmed=drift.unconfirmed,
        drift_checked=len(drift_ids), attachments_candidates=len(att_items),
    )
    _att_counts(counts, att)
    when = parse_ts(crawl["pages_cursor"])
    age = int((datetime.now(timezone.utc) - when).total_seconds()) if when else 0
    if age < 0:
        log.warning("ingest.delta cursor_age_negative age_s=%d", age)  # the counts field cannot go below 0
    counts["cursor_age_s"] = max(0, age)
    log.info(
        "ingest.delta candidates=%d changed=%d unchanged=%d drift=%d cursor_age_s=%d",
        counts["pages_candidates"] + counts["attachments_candidates"],
        counts["pages_changed"] + att.downloaded + att.rewritten + att.removed,
        counts["pages_unchanged"] + att.unchanged, len(drift_ids), counts["cursor_age_s"],
    )
    # Last, and only now: any failure above leaves the old cursor, so the next run re-reads the same window.
    # An attachment whose download failed (kept, retried next run) holds the attachments cursor just below its
    # own createdAt, so the next window still contains it.
    stamp = {str(a["id"]): parse_ts((a.get("version") or {}).get("createdAt")) for a in att_items}
    failed = [stamp[i] for i in att.failed_ids if stamp.get(i)]
    cap = min(failed) - timedelta(milliseconds=1) if failed else None
    new = {"pages_cursor": newest(page_items, crawl["pages_cursor"]),
           "attachments_cursor": newest(att_items, crawl["attachments_cursor"], cap),
           "drift_sha256": sha, "drift_ok": sorted(settled) if sha else []}
    if new != crawl:
        write_atomic(raw / "_crawl.json", json.dumps(new))


def _run_pages(
    client: ConfluenceClient, data_dir: Path, space_id: str, ids: list[str] | None, counts: dict, changed_pages: list,
) -> None:
    client.canary(space_id)
    raw = data_dir / "raw"
    for d in (raw, raw / "attachments"):
        if d.is_dir():
            sweep_tmp(d)
    if ids is None:  # --space: every current page of the configured space, bodies forced, no set-difference deletes
        ids = sorted({str(m["id"]) for m in client.list_page_versions(space_id) if re.fullmatch(r"[0-9]+", str(m["id"]))})
    pages, outcomes = refetch_pages(client, data_dir, space_id, ids, force=True)
    att = sync_pages_attachments(client, data_dir, space_id, [p for p, o in outcomes.items() if o in ("stored", "current")])
    changed_pages.extend(pages.changed_pages)
    counts.update(
        pages_requested=len(ids), pages_changed=len(pages.changed), pages_deleted=len(pages.deleted),
        pages_gone_404=len(pages.gone_404), pages_unconfirmed=pages.unconfirmed,
    )
    _att_counts(counts, att)
    log.info("ingest.pages requested=%d changed=%d deleted=%d unconfirmed=%d",
             len(ids), len(pages.changed), len(pages.deleted), pages.unconfirmed)


def _run_acl(client: ConfluenceClient, data_dir: Path, space_id: str, counts: dict) -> int:
    client.canary(space_id)  # 401, 403 or 404 raises AuthFailed before anything is read or written
    acl_dir = data_dir / "acl"
    if acl_dir.is_dir():
        sweep_tmp(acl_dir)
    res = sync_acl(client, data_dir, space_id)
    counts.update(
        pages=res.pages, open=res.open, restricted=res.restricted, missing=res.missing, changed=res.changed,
        ancestor_mismatch=res.ancestor_mismatch,

        **{f"drift_{k}": len(v) for k, v in res.drift.items()},
    )
    return len(res.drift_pages)


def main(argv: list[str] | None = None, client: ConfluenceClient | None = None) -> int:
    _configure_logging()
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv.insert(0, "full")  # bare `python -m ingest [--report P] [--allow-mass-delete]` is `full`
    args = _parser().parse_args(argv)
    if args.mode != "full" and not os.environ.get("CONFLUENCE_SPACE_ID"):
        print(f"ingest {args.mode} needs CONFLUENCE_SPACE_ID (it never touches the whole site)", file=sys.stderr)
        return 2
    overlap_s = 600
    if args.mode == "delta":
        try:
            overlap_s = int(os.environ.get("INGEST_DELTA_OVERLAP_S", "600"))
            if overlap_s < 0:
                raise ValueError
        except ValueError:
            print("INGEST_DELTA_OVERLAP_S must be a whole number of seconds, 0 or more", file=sys.stderr)
            return 2
    if args.mode == "pages":
        if args.space is not None and args.space != os.environ["CONFLUENCE_SPACE_ID"]:
            print("ingest pages --space must equal the configured CONFLUENCE_SPACE_ID", file=sys.stderr)
            return 2
        if any(not re.fullmatch(r"[0-9]+", i) for i in args.ids or []):
            print("ingest pages --id must be a numeric page id", file=sys.stderr)
            return 2
    if client is None:
        try:
            client = ConfluenceClient(
                os.environ["CONFLUENCE_BASE_URL"],
                os.environ["CONFLUENCE_EMAIL"],
                os.environ["CONFLUENCE_API_TOKEN"],
            )
        except KeyError as e:
            print(f"missing env var {e}; see .env.example", file=sys.stderr)
            return 2
    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    space_id = os.environ.get("CONFLUENCE_SPACE_ID") or None
    started, result = now_iso(), "failed"
    counts: dict[str, int] = {}
    changed_pages: list[dict] = []
    drift_pages: int | None = None
    try:
        if args.mode == "acl":
            drift_pages = _run_acl(client, data_dir, space_id, counts)
        elif args.mode == "delta":
            _run_delta(client, data_dir, space_id, overlap_s, counts, changed_pages)
        elif args.mode == "pages":
            _run_pages(client, data_dir, space_id, sorted(set(args.ids)) if args.ids else None, counts, changed_pages)
        else:
            _run_full(client, data_dir, space_id, args.allow_mass_delete, counts, changed_pages)
        # A targeted re-index that could not prove a page's state did not do what was asked: exit 1.
        result = "failed" if args.mode == "pages" and counts.get("pages_unconfirmed") else "ok"
    except PersonalSpaceRefused as e:
        print(e, file=sys.stderr)
        result = "config_error"
    except ValidationError:
        log.error("ingest.failed error=contract_violation")  # never the message: it quotes the data
    except AuthFailed as e:
        log.error("ingest.auth_failed status=%d", e.status_code)
        result = "auth_failed"
    except MassDeleteRefused as e:
        log.error("ingest.mass_delete_refused kind=%s wanted=%d allowed=%d", e.kind, e.wanted, e.allowed)
        result = "mass_delete_refused"
    except httpx.HTTPStatusError as e:
        # Status only: httpx's own message embeds the request URL.
        log.error("ingest.failed status=%d", e.response.status_code)
        result = "rate_limited" if e.response.status_code == 429 else "failed"
    except (httpx.HTTPError, NotFound, OffSiteLink, AclUnreadable) as e:
        log.error("ingest.failed error=%s", type(e).__name__)
    finally:
        client.close()
        if args.mode == "acl":
            log.info(
                "acl pages=%d open=%d restricted=%d missing=%d changed=%d ancestor_mismatch=%d drift_pages=%d status=%s",
                *(counts.get(k, 0) for k in ("pages", "open", "restricted", "missing", "changed", "ancestor_mismatch")),
                drift_pages or 0, result,
            )
        if args.report:
            try:
                _report(args.report, args.mode, result, started, counts, changed_pages, drift_pages)
            except Exception:
                log.exception("ingest.report_failed")
                result = "failed" if result == "ok" else result
    return EXIT[result]


if __name__ == "__main__":
    raise SystemExit(main())
