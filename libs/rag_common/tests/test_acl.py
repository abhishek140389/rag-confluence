"""acl.py: the shared read rule. All ids are invented. Scenario numbers refer to the permissions brief table."""
import copy
import json
from datetime import datetime, timedelta, timezone

import pytest

from rag_common import check
from rag_common.acl import (OPEN, AclUnavailable, Principal, Snapshot, allowed_pages, can_read, load_snapshot,
                            page_version, parse_principal, principal_ref)

NOW = datetime(2030, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
OWNER, ALICE, BOB = "account:test-owner", "account:test-alice", "account:test-bob"
ALL = {"type": "access-class", "id": "ALL_LICENSED_USERS"}


def u(i):
    return {"type": "user", "id": i}


def g(i):
    return {"type": "group", "id": i}


def page(levels=(), version=3, space="9"):
    return {"space_id": space, "version": version, "restrictions_hash": "h1", "read_levels": [list(x) for x in levels]}


def snap(pages, readers=(ALL,), groups=None, synced_at=NOW):
    return {"schema_version": 1, "synced_at": synced_at.isoformat().replace("+00:00", "Z"),
            "scope": {"space_ids": ["9"]}, "spaces": {"9": {"type": "collaboration", "readers": list(readers)}},
            "pages": pages, "groups": groups or {}}


def S(*a, **k):
    return Snapshot(snap(*a, **k))


P = lambda s: parse_principal(s)  # noqa: E731


def test_fixture_is_contract_valid():
    check(snap({"1001": page([[u("test-owner")], [g("grp-a")]])}, groups={"grp-a": {"members": ["test-alice"]}}),
          "acl_snapshot.v1")


def test_open_page_open_principal_allowed():  # row 1 baseline
    assert can_read(OPEN, "1001", S({"1001": page()}))


def test_direct_user_restriction():  # rows 1, 3
    s = S({"1001": page([[u("test-owner")]])})
    assert not can_read(OPEN, "1001", s)
    assert can_read(P(OWNER), "1001", s)
    assert not can_read(P(ALICE), "1001", s)


def test_ancestor_restriction_denies_child_to_open():  # rows 5, 6
    # an open page contributes no level, so the single level here is the restricted ancestor's
    s = S({"1002": page([[u("test-owner")]])})
    assert not can_read(OPEN, "1002", s)
    assert can_read(P(OWNER), "1002", s)


def test_page_level_and_ancestor_level_both_required():
    # level 1 is the page's own restriction [owner, alice], level 2 the ancestor's [owner]
    s = S({"1002": page([[u("test-owner"), u("test-alice")], [u("test-owner")]])})
    assert can_read(P(OWNER), "1002", s)
    assert not can_read(P(ALICE), "1002", s)  # passes the page level, fails the ancestor level


def _and_levels():
    return S({"1003": page([[u("test-owner"), u("test-alice")], [u("test-owner"), u("test-bob")]])})


def test_two_levels_account_in_only_one_is_denied():
    s = _and_levels()
    assert can_read(P(OWNER), "1003", s)  # in both levels
    assert not can_read(P(ALICE), "1003", s)  # only level 1
    assert not can_read(P(BOB), "1003", s)  # only level 2


def _or_across_levels(principal, page_id, snapshot):
    """The deliberately broken rule (AND flipped to OR across levels), reimplemented here so nothing is mutated."""
    p = snapshot.data["pages"][page_id]
    levels = p["read_levels"]
    return any(any(e["id"] == principal.account_id for e in level) for level in levels)


def test_and_to_or_break_is_caught():
    """Guards the guard: the two-level scenario must tell AND from OR. Under OR, Alice and Bob would be
    allowed; the real evaluator denies them. If someone flips AND to OR in acl.py, the test above fails
    and so does this one, because it pins the real result against the broken rule's result."""
    s = _and_levels()
    for who in (ALICE, BOB):
        principal = P(who)
        assert _or_across_levels(principal, "1003", s) is True
        assert can_read(principal, "1003", s) is False


def test_group_level_member_allowed_nonmember_denied():  # row 14
    s = S({"1004": page([[g("grp-a")]])}, groups={"grp-a": {"members": ["test-alice"]}})
    assert can_read(P(ALICE), "1004", s)
    assert not can_read(P(BOB), "1004", s)
    assert not can_read(OPEN, "1004", s)


def test_member_removed_in_newer_snapshot_is_denied():  # row 15
    pages = {"1004": page([[g("grp-a")]])}
    old = S(pages, groups={"grp-a": {"members": ["test-alice", "test-bob"]}})
    new = S(pages, groups={"grp-a": {"members": ["test-alice"]}})
    assert can_read(P(BOB), "1004", old)
    assert not can_read(P(BOB), "1004", new)


def test_group_not_in_groups_map_grants_nothing():
    assert not can_read(P(ALICE), "1004", S({"1004": page([[g("grp-missing")]])}))


@pytest.mark.parametrize("who", [OPEN, P(OWNER)])
def test_page_absent_from_snapshot_denied_even_to_owner(who):  # rows 11, 28
    s = S({"1001": page()})
    assert not can_read(who, "9999", s)
    assert "9999" not in allowed_pages(who, s)


def test_space_readers_without_licensed_class_or_account_denied():  # row 1 with space gate
    s = S({"1001": page()}, readers=[u("test-someone-else")])
    assert not can_read(OPEN, "1001", s)
    assert not can_read(P(OWNER), "1001", s)
    assert can_read(P("account:test-someone-else"), "1001", s)


def test_space_group_reader_and_missing_space():
    s = S({"1001": page()}, readers=[g("grp-a")], groups={"grp-a": {"members": ["test-alice"]}})
    assert can_read(P(ALICE), "1001", s) and not can_read(P(BOB), "1001", s)
    data = snap({"1001": page()})
    data["spaces"] = {}
    assert not can_read(OPEN, "1001", Snapshot(data))


@pytest.mark.parametrize("reader", [{"type": "access-class", "id": "ANONYMOUS"}, {"type": "role", "id": "role-1"},
                                    {"type": "access-class", "id": "ALL_PRODUCT_ADMINS"},
                                    {"type": "weird", "id": "x"}])  # rows 16, 17
def test_unknown_principal_type_or_class_grants_nothing(reader):
    s = S({"1001": page()}, readers=[reader])
    assert not can_read(OPEN, "1001", s)
    assert not can_read(P(OWNER), "1001", s)


def test_unknown_type_in_a_level_grants_nothing():
    data = snap({"1001": page([[{"type": "role", "id": "test-owner"}]])})
    assert not can_read(P(OWNER), "1001", Snapshot(data))


def test_empty_level_denies():  # fail closed: a level nobody can match
    assert not can_read(P(OWNER), "1001", Snapshot(snap({"1001": page([[]])})))


def test_guest_with_only_licensed_class_denied():  # row 16
    guest = Principal("test-guest", licensed=True, guest=True)
    s = S({"1001": page()})
    assert not can_read(guest, "1001", s)
    named = S({"1001": page()}, readers=[u("test-guest")])
    assert can_read(guest, "1001", named)  # an explicit space permission names the guest


def test_unlicensed_principal_denied_by_licensed_class():
    assert not can_read(Principal("test-x", licensed=False), "1001", S({"1001": page()}))


def test_allowed_pages_and_attachment_style_lookup():  # row 13: attachment chunks use the parent page id
    s = S({"1001": page(), "1002": page([[u("test-owner")]])})
    assert allowed_pages(OPEN, s) == frozenset({"1001"})
    assert allowed_pages(P(OWNER), s) == frozenset({"1001", "1002"})


def test_page_version():
    s = S({"1001": page(version=7)})
    assert page_version(s, "1001") == 7 and page_version(s, "1002") is None


# principal parsing and pseudonym

def test_parse_principal():
    assert parse_principal("open") == OPEN
    assert parse_principal("account:712020:abc-1_x") == Principal("712020:abc-1_x")
    for bad in ("", "OPEN", "account:", "account:a@b.com", "account:a b", "account:x\n", "acct:x", "open "):
        with pytest.raises(ValueError):
            parse_principal(bad)


def test_principal_ref_never_contains_account_id():
    p = P(OWNER)
    ref = principal_ref(p, "k1")
    assert len(ref) == 12 and p.account_id not in ref and ref != p.account_id
    assert ref == principal_ref(p, b"k1")  # stable
    assert ref != principal_ref(p, "k2")  # keyed
    assert ref != principal_ref(P(ALICE), "k1")
    assert principal_ref(OPEN, "k1") == "open"
    with pytest.raises(ValueError):
        principal_ref(p, "")


# load_snapshot

def write(tmp_path, data):
    f = tmp_path / "acl.json"
    f.write_text(json.dumps(data))
    return f


def test_load_snapshot_ok(tmp_path):
    s = load_snapshot(write(tmp_path, snap({"1001": page()})), 3600, NOW + timedelta(seconds=10))
    assert can_read(OPEN, "1001", s)


def test_load_snapshot_missing(tmp_path):
    with pytest.raises(AclUnavailable) as e:
        load_snapshot(tmp_path / "nope.json", 3600, NOW)
    assert e.value.reason == "missing"


def test_stale_snapshot(tmp_path):
    f = write(tmp_path, snap({}))
    load_snapshot(f, 3600, NOW + timedelta(seconds=3600))  # exactly max age is still fresh
    with pytest.raises(AclUnavailable) as e:
        load_snapshot(f, 3600, NOW + timedelta(seconds=3601))
    assert e.value.reason == "stale"


def test_future_dated_snapshot(tmp_path):
    f = write(tmp_path, snap({}, synced_at=NOW + timedelta(hours=1)))
    with pytest.raises(AclUnavailable) as e:
        load_snapshot(f, 3600, NOW)
    assert e.value.reason == "future"


def test_future_skew_boundary(tmp_path):
    f = write(tmp_path, snap({}))
    load_snapshot(f, 3600, NOW - timedelta(seconds=60))  # synced_at is now + 60s: tolerated skew
    with pytest.raises(AclUnavailable) as e:
        load_snapshot(f, 3600, NOW - timedelta(seconds=61))
    assert e.value.reason == "future"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), 0, -1, -3600.0])
def test_load_snapshot_rejects_bad_max_age(tmp_path, bad):
    with pytest.raises(ValueError) as e:
        load_snapshot(write(tmp_path, snap({})), bad, NOW)
    assert not isinstance(e.value, AclUnavailable)


def test_load_snapshot_rejects_naive_now(tmp_path):
    with pytest.raises(ValueError) as e:
        load_snapshot(write(tmp_path, snap({})), 3600, datetime(2030, 1, 1, 12, 0, 0))
    assert not isinstance(e.value, AclUnavailable) and "aware" in str(e.value)


def test_invalid_snapshots(tmp_path):
    for content in ("not json", "[]", json.dumps({**snap({}), "extra": 1}),
                    json.dumps({k: v for k, v in snap({}).items() if k != "groups"})):
        f = tmp_path / "acl.json"
        f.write_text(content)
        with pytest.raises(AclUnavailable) as e:
            load_snapshot(f, 3600, NOW)
        assert e.value.reason == "invalid"


def test_acl_unavailable_is_value_error_and_hides_content(tmp_path):
    assert issubclass(AclUnavailable, ValueError)
    f = tmp_path / "acl.json"
    f.write_text(json.dumps({**snap({}), "sentinel-title": "SECRETTITLE"}))
    with pytest.raises(ValueError) as e:
        load_snapshot(f, 3600, NOW)
    assert "SECRETTITLE" not in str(e.value)


def test_snapshot_input_is_not_mutated_by_evaluation():
    data = snap({"1001": page([[u("test-owner")]])})
    before = copy.deepcopy(data)
    allowed_pages(P(OWNER), Snapshot(data))
    assert data == before
