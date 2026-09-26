import argparse
import json
import logging
import os
import sys
from pathlib import Path

import httpx
from rag_common import ValidationError, check, sweep_tmp, write_atomic

from .client import AuthFailed, ConfluenceClient, NotFound, OffSiteLink
from .sync import (
    AclUnreadable, MassDeleteRefused, PersonalSpaceRefused, _load_state, check_delete_guards, now_iso, sync, sync_acl,
    sync_attachments,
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
    delta = sub.add_parser("delta", help="not implemented yet")
    delta.add_argument("--report", type=Path)
    pages = sub.add_parser("pages", help="not implemented yet")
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


def _run_acl(client: ConfluenceClient, data_dir: Path, space_id: str, counts: dict) -> int:
    client.canary(space_id)  # 401, 403 or 404 raises AuthFailed before anything is read or written
    acl_dir = data_dir / "acl"
    if acl_dir.is_dir():
        sweep_tmp(acl_dir)
    res = sync_acl(client, data_dir, space_id)
    counts.update(
        pages=res.pages, open=res.open, restricted=res.restricted, missing=res.missing, changed=res.changed,
        **{f"drift_{k}": len(v) for k, v in res.drift.items()},
    )
    return len(res.drift_pages)


def main(argv: list[str] | None = None, client: ConfluenceClient | None = None) -> int:
    _configure_logging()
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv.insert(0, "full")  # bare `python -m ingest [--report P] [--allow-mass-delete]` is `full`
    args = _parser().parse_args(argv)
    if args.mode not in ("full", "acl"):
        print(f"ingest {args.mode}: not implemented yet", file=sys.stderr)
        return 2
    if args.mode == "acl" and not os.environ.get("CONFLUENCE_SPACE_ID"):
        print("ingest acl needs CONFLUENCE_SPACE_ID (it never syncs the whole site)", file=sys.stderr)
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
        else:
            _run_full(client, data_dir, space_id, args.allow_mass_delete, counts, changed_pages)
        result = "ok"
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
                "acl pages=%d open=%d restricted=%d missing=%d changed=%d drift_pages=%d status=%s",
                *(counts.get(k, 0) for k in ("pages", "open", "restricted", "missing", "changed")),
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
