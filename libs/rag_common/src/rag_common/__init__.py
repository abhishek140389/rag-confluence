"""Helpers every pipeline stage needs: contract validation, JSONL reading, atomic writes, pruning stale output."""
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError  # ValidationError re-exported: callers catch it around check()


_UMASK = os.umask(0)  # os.umask can only be read by setting it; read once at import (it is process-global)
os.umask(_UMASK)


def contracts_dir() -> Path:
    """RAG_CONTRACTS_DIR if set, else contracts bundled in the wheel, else the repo's contracts/."""
    if env := os.environ.get("RAG_CONTRACTS_DIR"):
        return Path(env)
    bundled = Path(__file__).parent / "contracts"
    return bundled if bundled.is_dir() else Path(__file__).resolve().parents[4] / "contracts"


@lru_cache
def _validator(directory: Path, name: str) -> Draft202012Validator:
    schema = json.loads((directory / f"{name}.schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def check(record: dict, name: str) -> None:
    """Raise jsonschema.ValidationError if record breaks contract `name`, e.g. "raw_page.v1"."""
    _validator(contracts_dir(), name).validate(record)


def load_jsonl(path: Path, contract: str) -> list[dict]:
    """One JSON object per line, blank lines skipped, each checked against the contract.
    Errors are ValueError and name the file and line."""
    records = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            check(record, contract)
        except (ValueError, ValidationError) as e:
            raise ValueError(f"{path.name} line {n}: {getattr(e, 'message', e)}") from e
        records.append(record)
    return records


def write_atomic(path: Path, data: str | bytes) -> None:
    """Write via a unique temp file in the same folder (`.<name>.<random>.tmp`), then swap in. A crash never
    leaves a half-written file, and concurrent writers to one path never share a temp file (a fixed temp
    name let one writer's swap remove the other's). Creates the folder if needed. Text is written as UTF-8,
    bytes (e.g. downloaded attachment content) as they are, so a bytes write round-trips exactly. The file mode
    is `0o666 & ~umask` (the umask as it was at import), what a plain open() would give, not mkstemp's 0600."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data if isinstance(data, bytes) else data.encode("utf-8"))
            os.fchmod(f.fileno(), 0o666 & ~_UMASK)  # mkstemp makes 0600; on the open handle, not by path
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def sweep_tmp(directory: Path) -> int:
    """Delete stray `*.tmp` files (left by a crash between write and swap) directly inside `directory`.
    Each stage calls this on its own output folders at start. Returns how many were removed.
    Precondition: only call when no other writer can be active in that directory (U9's worker serializes jobs);
    a live writer's temp file would be deleted before its swap."""
    removed = 0
    for f in directory.glob("*.tmp"):
        f.unlink(missing_ok=True)
        removed += 1
    return removed


def prune(out_dir: Path, live: set[str], pattern: str = "*.json") -> int:
    """Delete files matching pattern whose name is not in `live`. Returns how many were removed."""
    removed = 0
    for f in out_dir.glob(pattern):
        if f.name not in live:
            f.unlink()
            removed += 1
    return removed
