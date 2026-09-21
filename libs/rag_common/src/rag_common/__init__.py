"""Helpers every pipeline stage needs: contract validation and pruning stale output."""
import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

CONTRACTS = Path(__file__).resolve().parents[4] / "contracts"


@lru_cache
def _validator(name: str) -> Draft202012Validator:
    schema = json.loads((CONTRACTS / f"{name}.schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def check(record: dict, name: str) -> None:
    """Raise jsonschema.ValidationError if record breaks contract `name`, e.g. "raw_page.v1"."""
    _validator(name).validate(record)


def prune(out_dir: Path, live: set[str], pattern: str = "*.json") -> int:
    """Delete files matching pattern whose name is not in `live`. Returns how many were removed."""
    removed = 0
    for f in out_dir.glob(pattern):
        if f.name not in live:
            f.unlink()
            removed += 1
    return removed
