import json

import pytest
from jsonschema import Draft202012Validator, ValidationError

from rag_common import CONTRACTS, check, prune


def test_every_contract_is_a_valid_json_schema():
    files = sorted(CONTRACTS.glob("*.schema.json"))
    assert len(files) >= 3
    for f in files:
        Draft202012Validator.check_schema(json.loads(f.read_text()))


def test_check_accepts_good_and_rejects_bad_record():
    good = {"schema_version": 1, "id": "1", "title": "T", "space_id": "9", "version": 1,
            "url": "u", "body_storage": "<p>x</p>"}
    check(good, "raw_page.v1")
    with pytest.raises(ValidationError):
        check({**good, "version": 0}, "raw_page.v1")


def test_prune_removes_only_stale_files_matching_pattern(tmp_path):
    for n in ("1.jsonl", "2.jsonl", "keep.txt"):
        (tmp_path / n).write_text("x")
    assert prune(tmp_path, {"1.jsonl"}, "*.jsonl") == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["1.jsonl", "keep.txt"]
