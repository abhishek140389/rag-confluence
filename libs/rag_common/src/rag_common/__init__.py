"""Helpers every pipeline stage needs: contract validation, atomic writes, pruning stale output."""
import json
import os
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator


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


def write_atomic(path: Path, text: str) -> None:
    """Write via a temp file in the same folder, then swap in. A crash never leaves a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    try:
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def prune(out_dir: Path, live: set[str], pattern: str = "*.json") -> int:
    """Delete files matching pattern whose name is not in `live`. Returns how many were removed."""
    removed = 0
    for f in out_dir.glob(pattern):
        if f.name not in live:
            f.unlink()
            removed += 1
    return removed
