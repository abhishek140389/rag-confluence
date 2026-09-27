#!/usr/bin/env python3
"""Fake `uv`, installed on PATH by the `fake_uv` fixture so the gate suite never spawns a real
`uv run ... ingest|parse|extract|rag_chunk|embed`. Understands only the shapes refresh's stage
table produces:
  uv run --frozen --package rag-<x> python -m <module> [<mode>] [--report PATH] [--id ID]...
      [--space ID] [--allow-mass-delete]
  uv run --frozen python -m embed [--report PATH] [--verify] [--rebuild --yes-drop-table]

Behaviour for one call is looked up in $FAKE_CONTROL_DIR/<module>:<mode>.json (mode is "full" for
bare ingest/embed calls with no subcommand token, or "run" for embed with neither --verify nor
--rebuild). Missing control file: exit 0, changed=false, valid "ok" report if one was asked for.
Every call is appended to $FAKE_CONTROL_DIR/calls.jsonl (module, mode, argv, cwd, sorted env) so
tests can assert on ordering, env allowlisting and repeat counts.
"""
import json
import os
import sys
import time
from pathlib import Path


def main() -> int:
    argv = sys.argv[1:]
    control_dir = Path(os.environ["FAKE_CONTROL_DIR"])
    assert argv[:2] == ["run", "--frozen"], f"unexpected uv invocation: {argv}"
    rest = argv[2:]
    if rest[0] == "--package":
        rest = rest[2:]
    assert rest[:2] == ["python", "-m"], f"unexpected uv invocation: {argv}"
    module = rest[2]
    tail = rest[3:]

    mode = None
    report = None
    ids: list[str] = []
    space = None
    allow_mass_delete = False
    verify = rebuild = yes_drop = False
    i = 0
    while i < len(tail):
        tok = tail[i]
        if tok == "--report":
            i += 1
            report = tail[i]
        elif tok == "--id":
            i += 1
            ids.append(tail[i])
        elif tok == "--space":
            i += 1
            space = tail[i]
        elif tok == "--allow-mass-delete":
            allow_mass_delete = True
        elif tok == "--verify":
            verify = True
        elif tok == "--rebuild":
            rebuild = True
        elif tok == "--yes-drop-table":
            yes_drop = True
        elif not tok.startswith("-") and mode is None:
            mode = tok
        i += 1

    if module == "ingest" and mode is None:
        mode = "full"
    elif module == "embed":
        mode = "rebuild" if rebuild else ("verify" if verify else "run")
    elif mode is None:  # parse, extract, chunk: no subcommand, no report; "run" is just the key label
        mode = "run"

    key = f"{module}:{mode}"
    control_path = control_dir / f"{key}.json"
    control = {}
    if control_path.exists():
        control = json.loads(control_path.read_text())

    call_log = control_dir / "calls.jsonl"
    with open(call_log, "a") as f:
        f.write(json.dumps({
            "module": module, "mode": mode, "argv": argv, "cwd": os.getcwd(),
            "env": dict(sorted(os.environ.items())), "ids": ids, "space": space,
            "allow_mass_delete": allow_mass_delete, "yes_drop_table": yes_drop,
        }) + "\n")

    sleep_s = control.get("sleep", 0)
    if sleep_s:
        # Written BEFORE the sleep, unconditionally, so a test asserting real process termination
        # (not just "the parent exited quickly") can confirm this PID is actually gone afterward.
        (control_dir / "last_pid.txt").write_text(str(os.getpid()))
        time.sleep(sleep_s)

    if report and control.get("report", "ok") != "skip":
        kind = control.get("report", "ok")
        if kind == "missing":
            pass
        elif kind == "invalid":
            Path(report).parent.mkdir(parents=True, exist_ok=True)
            Path(report).write_text("{not json")
        else:
            stage = "ingest" if module == "ingest" else "embed"
            report_mode = mode if module == "ingest" else ("verify" if verify else ("rebuild" if rebuild else "run"))
            body = {
                "schema_version": 1, "stage": stage, "mode": report_mode,
                "result": control.get("result", "ok"),
                "started_at": "2026-01-01T00:00:00Z", "finished_at": "2026-01-01T00:00:01Z",
                "changed": control.get("changed", False), "counts": control.get("counts", {}),
            }
            if module == "ingest" and mode == "acl":
                body["drift_pages"] = control.get("drift_pages", 0)
            if "changed_pages" in control:
                body["changed_pages"] = control["changed_pages"]
            elif module == "ingest":
                body["changed_pages"] = []
            Path(report).parent.mkdir(parents=True, exist_ok=True)
            Path(report).write_text(json.dumps(body))

    return control.get("exit", 0)


if __name__ == "__main__":
    raise SystemExit(main())
