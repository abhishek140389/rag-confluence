"""Pure logic only (no Postgres, no model). rag_store has no venv of its own that is cheap to build,
so run these from a service that installs it: cd services/retrieve && uv run pytest ../../libs/rag_store/tests"""
import pytest

from rag_store import _already_exists, _create


class PgError(Exception):
    def __init__(self, sqlstate=None, orig=None, msg="boom"):
        super().__init__(msg)
        self.sqlstate, self.orig = sqlstate, orig


def test_already_exists_is_decided_by_the_postgres_error_code_found_anywhere_in_the_chain():
    assert _already_exists(PgError("42P07"))  # duplicate table or index
    assert _already_exists(PgError(orig=PgError("42710")))  # wrapped, like SQLAlchemy does
    try:
        raise PgError(msg="outer") from PgError("42P06")
    except PgError as e:
        assert _already_exists(e)


def test_other_failures_are_not_mistaken_for_already_exists_even_if_the_text_says_so():
    assert not _already_exists(PgError("42501", msg="permission denied; relation already exists"))
    assert not _already_exists(Exception("relation already exists"))  # right words, no error code
    assert not _already_exists(PgError(orig=PgError("08006")))  # connection failure


def test_create_returns_true_on_success_false_on_duplicate_and_raises_otherwise():
    assert _create(lambda: None) is True

    def duplicate():
        raise PgError("42P07")

    def broken():
        raise PgError("42501", msg="already exists somewhere in this text")

    assert _create(duplicate) is False
    with pytest.raises(PgError):
        _create(broken)
