import json
import os
import sys
from pathlib import Path

import pytest

FAKE_UV = Path(__file__).with_name("fake_uv.py")


@pytest.fixture
def fake_uv(tmp_path, monkeypatch):
    """Puts a fake `uv` on PATH (never spawns the real ingest/parse/extract/rag_chunk/embed), plus a
    fake `docker` (unused here, kept for parity with local_stack.sh's fixture) and a control dir.
    Returns (control_dir, calls) where calls() re-reads calls.jsonl fresh each time."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    control = tmp_path / "control"
    control.mkdir()
    wrapper = bin_ / "uv"
    # FAKE_CONTROL_DIR is baked into the wrapper script itself (not passed through the environment):
    # refresh's real env allowlist would otherwise have to grow a test-only key just to reach it.
    wrapper.write_text(f"#!/bin/bash\nexport FAKE_CONTROL_DIR={control}\nexec {sys.executable} {FAKE_UV} \"$@\"\n")
    wrapper.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}:/usr/bin:/bin")

    def calls() -> list[dict]:
        path = control / "calls.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    return control, calls


def set_control(control_dir: Path, key: str, **kw) -> None:
    (control_dir / f"{key}.json").write_text(json.dumps(kw))


@pytest.fixture
def root(tmp_path):
    """A fake repo root: only the directories refresh's stage table cd's into need to exist."""
    (tmp_path / "services" / "embed").mkdir(parents=True)
    return tmp_path


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    return d
