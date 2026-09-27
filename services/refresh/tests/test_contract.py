import ast
import copy
import json
from pathlib import Path

import pytest
from jsonschema import ValidationError
from rag_common import check

SRC = Path(__file__).resolve().parents[1] / "src" / "refresh"
SCHEMA_PATH = Path(__file__).resolve().parents[3] / "contracts" / "index_status.v1.schema.json"

GOOD = {
    "schema_version": 1, "generated_at": "2026-01-01T00:00:00Z", "state": "ok",
    "dirty": False, "reindex_pending": 0,
    "jobs": {name: {"consecutive_failures": 0} for name in ("acl", "delta", "reindex", "reconcile", "rebuild")},
    "backoff": {"confluence": {"failures": 0}, "db": {"failures": 0}},
    "thresholds": {"acl_stale_s": 900, "delta_stale_s": 900, "reconcile_stale_s": 93600},
    "lag": {"window_days": 7, "pages": 0, "target_p95_s": 600},
    "counts": {},
}


def test_good_example_validates():
    check(GOOD, "index_status.v1")


def test_schema_has_no_embedding_model_field():
    schema = json.loads(SCHEMA_PATH.read_text())
    assert "embedding_model" not in schema["properties"]
    bad = copy.deepcopy(GOOD)
    bad["embedding_model"] = None
    with pytest.raises(ValidationError):
        check(bad, "index_status.v1")


def test_deliberate_break_would_have_allowed_embedding_model():
    """Confirms the schema test above is real: temporarily rewrites the REAL contract file on disk
    (adding embedding_model back), clears rag_common's schema cache, and calls the REAL check()
    used by every caller in this codebase -- not a copy validated in memory. Restores the original
    file and cache afterward."""
    import rag_common
    original = SCHEMA_PATH.read_text()
    schema = json.loads(original)
    schema["properties"]["embedding_model"] = {"type": ["string", "null"]}
    try:
        SCHEMA_PATH.write_text(json.dumps(schema))
        rag_common._validator.cache_clear()
        check({**GOOD, "embedding_model": None}, "index_status.v1")  # would not raise: the break
    finally:
        SCHEMA_PATH.write_text(original)
        rag_common._validator.cache_clear()
    # Restored: the real contract (and the real check()) reject it again.
    with pytest.raises(ValidationError):
        check({**GOOD, "embedding_model": None}, "index_status.v1")


@pytest.mark.parametrize("mutate", [
    lambda d: d.pop("schema_version"),
    lambda d: d.__setitem__("state", "bogus"),
    lambda d: d["jobs"]["acl"].update({"last_failure": {"stage": "ingest"}}),  # missing at/run_id/reason
    lambda d: d.__setitem__("extra_field", 1),
    lambda d: d["counts"].__setitem__("ingest_bogus", {"run_id": "x", "finished_at": "2026-01-01T00:00:00Z", "values": {}}),
    lambda d: d.__setitem__("current", {"job": "acl", "run_id": "bad-run-id", "started_at": "2026-01-01T00:00:00Z"}),
    lambda d: d["jobs"]["acl"].update({"last_ok_at": None}),  # ts $ref rejects null (omit instead)
])
def test_negative_examples_rejected(mutate):
    bad = copy.deepcopy(GOOD)
    mutate(bad)
    with pytest.raises(ValidationError):
        check(bad, "index_status.v1")


def test_run_id_pattern_accepts_only_the_five_job_names():
    good = copy.deepcopy(GOOD)
    good["current"] = {"job": "delta", "run_id": "20260101T000000Z-delta-abc123", "started_at": "2026-01-01T00:00:00Z"}
    check(good, "index_status.v1")
    bad = copy.deepcopy(good)
    bad["current"]["run_id"] = "20260101T000000Z-notajob-abc123"
    with pytest.raises(ValidationError):
        check(bad, "index_status.v1")


def test_counts_keys_are_ids_only_no_titles():
    good = copy.deepcopy(GOOD)
    good["counts"]["ingest_acl"] = {"run_id": "20260101T000000Z-acl-abc123",
                                     "finished_at": "2026-01-01T00:00:00Z", "values": {"pages": 3}}
    check(good, "index_status.v1")
    bad = copy.deepcopy(good)
    bad["counts"]["ingest_acl"]["values"]["Title"] = 1  # uppercase rejected by the pattern
    with pytest.raises(ValidationError):
        check(bad, "index_status.v1")


# --------------------------------------------------------------------------- AST boundary scan
FORBIDDEN_MODULES = {"ingest", "embed", "parse", "extract", "rag_chunk", "rag_store", "retrieve"}
FORBIDDEN_LITERALS = {"_state.json", "_crawl.json", "_drift.json", "manifest.json", "_failed.jsonl"}


def _imported_names(tree: ast.AST) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def _string_literals(tree: ast.AST) -> set[str]:
    return {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


@pytest.mark.parametrize("path", sorted(SRC.rglob("*.py")))
def test_refresh_never_imports_pipeline_internals(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    imported = _imported_names(tree)
    hit = imported & FORBIDDEN_MODULES
    assert not hit, f"{path} imports forbidden module(s): {hit}"


@pytest.mark.parametrize("path", sorted(SRC.rglob("*.py")))
def test_refresh_never_names_internal_pipeline_files(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    literals = _string_literals(tree)
    hit = literals & FORBIDDEN_LITERALS
    assert not hit, f"{path} references forbidden internal filename(s): {hit}"


def test_deliberate_break_ast_scan_catches_a_forbidden_import(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("import ingest\n")
    tree = ast.parse(bad.read_text())
    assert _imported_names(tree) & FORBIDDEN_MODULES == {"ingest"}
