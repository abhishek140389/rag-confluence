"""Helpers every pipeline stage needs: contract validation, JSONL reading, atomic writes, pruning stale output."""
import json
import os
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError  # ValidationError re-exported: callers catch it around check()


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
    """Write via a temp file in the same folder, then swap in. A crash never leaves a half-written file.
    Creates the folder if needed. Text is written in text mode, bytes (e.g. downloaded attachment
    content) in binary mode, so a bytes write round-trips exactly with no encoding step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if isinstance(data, bytes):
        tmp.write_bytes(data)
    else:
        tmp.write_text(data)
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
