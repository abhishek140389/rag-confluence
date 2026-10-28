"""Gate tests for `ingest acl`: the snapshot, drift, fail-closed behaviour and what may never be stored.
A fake Confluence behind httpx.MockTransport, tmp dirs, no network. All ids, names, emails and tokens
here are invented."""
import json
from datetime import datetime, timezone
from urllib.parse import quote

import httpx
import pytest
from rag_common import check
from rag_common.acl import OPEN, Principal, can_read, load_snapshot

from ingest.__main__ import main
from ingest.client import ConfluenceClient

SITE = "https://x.atlassian.net"
EMAIL, TOKEN = "sentinel.person@example.invalid", "TOKEN_SENTINEL_0000"
TITLE, DISPLAY, PUBLIC, GNAME = "SENTINEL_TITLE_ALPHA", "SENTINEL_DISPLAY", "SENTINEL_PUBLIC", "SENTINEL_GROUPNAME"
USER_EMAIL = "someone.else@example.invalid"
OWNER, OTHER, MEMBER = "test-owner", "test-other", "test-member"
GROUP = "grp-0001"
LEAKS = (TITLE, DISPLAY, PUBLIC, GNAME, USER_EMAIL, "example.invalid", TOKEN, "@")


def restr(users=(), groups=()):
    """A v1 read restriction object as the API returns it, with the personal fields a careless copy would leak."""
    return {"read": {"operation": "read", "restrictions": {
        "user": {"results": [{"type": "known", "accountId": u, "email": USER_EMAIL, "displayName": DISPLAY,
                              "publicName": PUBLIC} for u in users], "size": len(users)},
        "group": {"results": [{"type": "group", "name": GNAME, "id": g} for g in groups], "size": len(groups)},
    }}}


def restr_raw(users, groups=(), **extra):
    """A read restriction object whose entries are used verbatim (bad ones included). `extra` goes on `user`."""
    return {"read": {"operation": "read", "restrictions": {
        "user": {"results": list(users), "size": len(users), **extra},
        "group": {"results": list(groups), "size": len(groups)}}}}


class Fake:
    """Serves the v1 and v2 endpoints `ingest acl` uses. Knobs are plain attributes; `requests` records full URLs."""

    def __init__(self):
        self.pages: dict[str, dict] = {}
        self.atts: dict[str, dict] = {}
        self.space_type = "collaboration"
        self.canary = 200
        self.space_script: list[int] = []  # statuses for the next GETs of the space (canary, get_space, ...)
        self.fail: dict[str, int] = {}  # path fragment -> status
        self.page_size = 100
        self.v2_size = 250
        self.readers = [
            {"principal": {"type": "access-class", "id": "ALL_LICENSED_USERS"}, "operation": {"key": "read", "targetType": "space"}},
            {"principal": {"type": "user", "id": "test-admin"}, "operation": {"key": "administer", "targetType": "space"}},
            {"principal": {"type": "access-class", "id": "ANONYMOUS"}, "operation": {"key": "read", "targetType": "space"}},
        ]
        self.groups = {GROUP: [MEMBER]}
        self.requests: list[str] = []

    def add(self, pid, version=1, ancestors=(), users=(), groups=(), cql=True, status="current", cql_shape=None,
            space="KEYA", raw=None):
        """`raw`: a ready-made read restriction object served by BOTH the CQL and the per-page read."""
        self.pages[pid] = {"version": version, "ancestors": list(ancestors), "users": list(users), "groups": list(groups),
                           "cql": cql, "status": status, "shape": cql_shape, "space": space, "raw": raw}

    def client(self):
        return ConfluenceClient(SITE, EMAIL, TOKEN, transport=httpx.MockTransport(self.handle), sleep=lambda s: None)

    def _item(self, pid):
        p = self.pages[pid]
        item = {"id": pid, "type": "page", "status": p["status"], "title": f"{TITLE}_{pid}", "version": {"number": p["version"], "by": {"email": USER_EMAIL}},
                "space": {"key": p["space"], "name": TITLE},
                "ancestors": p.get("raw_ancestors") or [{"id": a, "type": "page", "title": TITLE} for a in p["ancestors"]]}
        if p["shape"] != "missing":
            item["restrictions"] = p["raw"] or restr(p["users"], p["groups"])
        return item

    def handle(self, req: httpx.Request) -> httpx.Response:
        path = req.url.path
        self.requests.append(str(req.url))
        for frag, status in self.fail.items():
            if frag in path:
                return httpx.Response(status, json={})
        if path == "/wiki/api/v2/spaces/9":
            status = self.space_script.pop(0) if self.space_script else self.canary
            if status != 200:
                return httpx.Response(status, json={})
            return httpx.Response(200, json={"id": "9", "key": "KEYA", "type": self.space_type, "name": TITLE})
        if path == "/wiki/api/v2/spaces/9/permissions":
            return httpx.Response(200, json={"results": self.readers, "_links": {}})
        if path == "/wiki/rest/api/content/search":
            assert 'space="KEYA"' in req.url.params["cql"] and "draft" not in str(req.url)
            ids = [i for i, p in self.pages.items() if p["cql"]]
            start = int(req.url.params.get("start", 0))
            chunk = ids[start:start + self.page_size]
            links = {}
            if start + self.page_size < len(ids):
                # v1 links carry no /wiki context path; the client must add it
                links["next"] = f"/rest/api/content/search?cql={quote(req.url.params['cql'])}&limit={self.page_size}&start={start + self.page_size}"
            return httpx.Response(200, json={"results": [self._item(i) for i in chunk], "_links": links})
        if path == "/wiki/rest/api/group/member":
            gid = req.url.params["groupId"]
            if gid not in self.groups:
                return httpx.Response(404, json={})
            return httpx.Response(200, json={"results": [{"accountId": m, "email": USER_EMAIL, "displayName": DISPLAY} if m != "NOID" else {"email": USER_EMAIL} for m in self.groups[gid]]})
        if path == "/wiki/api/v2/attachments":
            return httpx.Response(200, json={"results": [
                {"id": a, "pageId": pg, "status": "current", "title": TITLE} for a, pg in self.atts.items()], "_links": {}})
        if path.startswith("/wiki/api/v2/pages/") and path.endswith("/ancestors"):
            pid = path.split("/")[5]
            if pid not in self.pages:
                return httpx.Response(404, json={})
            p = self.pages[pid]
            if "v2_raw" in p:
                return httpx.Response(200, json=p["v2_raw"])
            chain = [{"id": a, "type": "page"} for a in p["ancestors"]]
            start = int(req.url.params.get("start", 0))
            links = {}
            if start + self.v2_size < len(chain):
                links["next"] = f"/wiki/api/v2/pages/{pid}/ancestors?limit=250&start={start + self.v2_size}"
            return httpx.Response(200, json={"results": chain[start:start + self.v2_size], "_links": links})
        if path.startswith("/wiki/rest/api/content/"):
            rest = path[len("/wiki/rest/api/content/"):]
            pid = rest.split("/")[0]
            if pid not in self.pages:
                return httpx.Response(404, json={})
            p = self.pages[pid]
            if rest.endswith("/restriction"):
                return httpx.Response(200, json={"results": [
                    {"operation": "update", "restrictions": restr(["test-editor"])["read"]["restrictions"]},
                    {"operation": "read", "restrictions": (p["raw"] or restr(p["users"], p["groups"]))["read"]["restrictions"]},
                ], "restrictionsHash": "abc123"})
            return httpx.Response(200, json={
                "id": pid, "status": p["status"], "title": TITLE, "space": {"key": p["space"]},
                "version": {"number": p["version"]}, "ancestors": p.get("raw_ancestors") or [{"id": a} for a in p["ancestors"]]})
        raise AssertionError(f"unexpected request {path}")


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "9")


def run(fake, *argv):
    return main(["acl", *argv], client=fake.client())


def acl_path(tmp_path):
    return tmp_path / "acl" / "acl.json"


def snap(tmp_path):
    return json.loads(acl_path(tmp_path).read_text())


def drift(tmp_path):
    return json.loads((tmp_path / "raw" / "_drift.json").read_text())["page_ids"]


def seed_state(tmp_path, **pages):
    """What `ingest full` left behind: {page_id: version}. Titles in the state are sentinels too."""
    (tmp_path / "raw").mkdir(exist_ok=True)
    (tmp_path / "raw" / "_state.json").write_text(json.dumps(
        {pid: {"version": v, "space_id": "9", "title": TITLE} for pid, v in pages.items()}))


def standard():
    f = Fake()
    f.add("1001")  # open
    f.add("1002", users=[OWNER])  # owner only
    f.add("1003", ancestors=["1002"])  # open page under the restricted one
    f.add("1004", groups=[GROUP])
    return f


# --- the produced snapshot

def test_snapshot_validates_and_round_trips_through_the_evaluator(tmp_path, caplog):
    caplog.set_level("INFO", logger="ingest")
    report = tmp_path / "r" / "acl.json"
    assert run(standard(), "--report", str(report)) == 0
    s = snap(tmp_path)
    check(s, "acl_snapshot.v1")
    loaded = load_snapshot(acl_path(tmp_path), 300, now=datetime.now(timezone.utc))
    owner, other, member = Principal(OWNER), Principal(OTHER), Principal(MEMBER)
    for pid in ("1002", "1003"):  # 1003 inherits the restriction from its ancestor
        assert can_read(owner, pid, loaded) and not can_read(other, pid, loaded) and not can_read(OPEN, pid, loaded)
    for pid in ("1001",):
        assert all(can_read(p, pid, loaded) for p in (owner, other, OPEN, member))
    assert can_read(member, "1004", loaded) and not can_read(other, "1004", loaded) and not can_read(OPEN, "1004", loaded)
    assert not can_read(owner, "9999", loaded)  # absent from the snapshot: denied to everyone
    assert s["groups"] == {GROUP: {"members": [MEMBER]}}
    assert s["scope"] == {"space_ids": ["9"]}
    # read/space only ("administer" dropped); ANONYMOUS is kept faithfully and grants nothing in the evaluator
    assert [r["id"] for r in s["spaces"]["9"]["readers"]] == ["ALL_LICENSED_USERS", "ANONYMOUS"]
    assert "acl pages=4 open=1 restricted=3 missing=0 changed=0 ancestor_mismatch=0 drift_pages=4 status=ok" in caplog.text  # nothing in state yet: all new
    rep = json.loads(report.read_text())
    check(rep, "stage_report.v1")
    assert (rep["stage"], rep["mode"], rep["result"], rep["changed"], rep["drift_pages"]) == ("ingest", "acl", "ok", False, 4)


def test_nothing_personal_is_stored_anywhere(tmp_path):
    f = standard()
    f.add("1005", users=[OWNER, OTHER], cql_shape="missing", cql=False)  # exercises the per-page path too
    seed_state(tmp_path, **{"1005": 1})
    report = tmp_path / "r.json"
    assert run(f, "--report", str(report)) == 0
    for text in (acl_path(tmp_path).read_text(), (tmp_path / "raw" / "_drift.json").read_text(), report.read_text()):
        for leak in LEAKS:
            assert leak not in text
    ids = json.dumps(snap(tmp_path))
    assert OWNER in ids  # accountIds are the point


def test_acl_written_atomically_leaves_no_temp_and_sweeps_a_stray_one(tmp_path):
    (tmp_path / "acl").mkdir()
    (tmp_path / "acl" / ".acl.json.old.tmp").write_text("junk")
    assert run(standard()) == 0
    assert sorted(p.name for p in (tmp_path / "acl").iterdir()) == ["acl.json"]


# --- restrictions, ancestors, fallback

def test_restriction_change_with_the_same_version_counts_as_changed_and_is_not_drift(tmp_path):
    f = standard()
    seed_state(tmp_path, **{"1001": 1, "1002": 1, "1003": 1, "1004": 1})
    assert run(f) == 0
    before = snap(tmp_path)["pages"]["1001"]["restrictions_hash"]
    f.pages["1001"]["users"] = [OWNER]  # restricted after the fact, version untouched
    report = tmp_path / "r.json"
    assert run(f, "--report", str(report)) == 0
    s = snap(tmp_path)
    assert s["pages"]["1001"]["version"] == 1 and s["pages"]["1001"]["restrictions_hash"] != before
    assert s["pages"]["1001"]["read_levels"] == [[{"type": "user", "id": OWNER}]]
    rep = json.loads(report.read_text())
    assert rep["counts"]["changed"] == 1 and rep["drift_pages"] == 0  # a filter matter, no re-embed needed


def test_unchanged_restrictions_report_changed_zero(tmp_path):
    f = standard()
    assert run(f) == 0
    report = tmp_path / "r.json"
    assert run(f, "--report", str(report)) == 0
    assert json.loads(report.read_text())["counts"]["changed"] == 0


def test_moving_a_page_under_a_restricted_ancestor_gives_new_levels(tmp_path):
    f = standard()
    f.add("1006", ancestors=["1001"])
    assert run(f) == 0
    assert snap(tmp_path)["pages"]["1006"]["read_levels"] == []
    f.pages["1006"]["ancestors"] = ["1002"]
    report = tmp_path / "r.json"
    assert run(f, "--report", str(report)) == 0
    assert snap(tmp_path)["pages"]["1006"]["read_levels"] == [[{"type": "user", "id": OWNER}]]
    assert json.loads(report.read_text())["counts"]["changed"] == 1


def test_and_across_levels_a_restricted_page_under_a_restricted_ancestor(tmp_path):
    f = standard()
    f.add("1007", ancestors=["1002"], users=[OTHER])
    assert run(f) == 0
    levels = snap(tmp_path)["pages"]["1007"]["read_levels"]
    assert levels == [[{"type": "user", "id": OWNER}], [{"type": "user", "id": OTHER}]]
    loaded = load_snapshot(acl_path(tmp_path), 300)
    assert not can_read(Principal(OWNER), "1007", loaded) and not can_read(Principal(OTHER), "1007", loaded)


def test_unresolvable_ancestor_omits_the_page(tmp_path):
    f = standard()
    f.add("1008", ancestors=["7777"])  # 7777 is neither in the CQL result nor readable per page: 404
    report = tmp_path / "r.json"
    assert run(f, "--report", str(report)) == 0
    assert "1008" not in snap(tmp_path)["pages"]
    assert json.loads(report.read_text())["counts"]["missing"] == 1


def test_page_missing_from_cql_is_read_per_page_and_kept(tmp_path):
    f = standard()
    f.add("1005", users=[OWNER], cql=False)  # the search index has not caught up
    seed_state(tmp_path, **{"1005": 1})
    assert run(f) == 0
    assert snap(tmp_path)["pages"]["1005"]["read_levels"] == [[{"type": "user", "id": OWNER}]]  # the read op, not update
    assert any("/content/1005/restriction" in u for u in f.requests)


@pytest.mark.parametrize("shape", ["missing", "truncated"])
def test_untrustworthy_cql_restrictions_fall_back_to_the_per_page_read(tmp_path, shape):
    f = standard()
    f.pages["1002"]["shape"] = shape
    orig = f._item

    def item(pid):
        it = orig(pid)
        if pid == "1002" and shape == "truncated":
            u = it["restrictions"]["read"]["restrictions"]["user"]
            u["limit"] = u["size"] = len(u["results"])  # real API: size is the returned count; a full page may be cut off
        return it
    f._item = item
    assert run(f) == 0
    assert snap(tmp_path)["pages"]["1002"]["read_levels"] == [[{"type": "user", "id": OWNER}]]
    assert any("/content/1002/restriction" in u for u in f.requests)


def test_a_restriction_that_cannot_be_read_never_becomes_open(tmp_path):
    f = standard()
    f.pages["1002"]["shape"] = "missing"
    f.fail["/content/1002/restriction"] = 404
    report = tmp_path / "r.json"
    assert run(f, "--report", str(report)) == 0
    assert "1002" not in snap(tmp_path)["pages"] and "1003" not in snap(tmp_path)["pages"]  # 1003 has 1002 above it
    assert json.loads(report.read_text())["counts"]["missing"] == 2


def test_pagination_follows_v1_links_without_the_wiki_prefix_being_lost(tmp_path):
    f = standard()
    f.page_size = 1
    assert run(f) == 0
    assert set(snap(tmp_path)["pages"]) == {"1001", "1002", "1003", "1004"}


# --- fail closed

@pytest.mark.parametrize("fragment,status,result", [
    ("/content/search", 500, "failed"), ("/content/search", 429, "rate_limited"),
    ("/permissions", 500, "failed"), ("/group/member", 500, "failed"), ("/attachments", 500, "failed"),
])
def test_acl_read_error_writes_nothing_and_leaves_the_old_file_byte_identical(tmp_path, fragment, status, result):
    f = standard()
    assert run(f) == 0
    old_acl, old_drift = acl_path(tmp_path).read_bytes(), (tmp_path / "raw" / "_drift.json").read_bytes()
    f.pages["1001"]["users"] = [OWNER]  # the new state the failed run must not publish
    f.fail[fragment] = status
    report = tmp_path / "r.json"
    assert run(f, "--report", str(report)) == 1
    assert acl_path(tmp_path).read_bytes() == old_acl
    assert (tmp_path / "raw" / "_drift.json").read_bytes() == old_drift
    assert sorted(p.name for p in (tmp_path / "acl").iterdir()) == ["acl.json"]
    rep = json.loads(report.read_text())
    check(rep, "stage_report.v1")
    assert rep["result"] == result


def test_first_run_failure_creates_no_file(tmp_path):
    f = standard()
    f.fail["/content/search"] = 500
    assert run(f) == 1
    assert not (tmp_path / "acl").exists() and not (tmp_path / "raw" / "_drift.json").exists()


@pytest.mark.parametrize("status", [401, 403, 404])
def test_failed_canary_exits_3_touches_nothing_and_reads_nothing(tmp_path, status):
    f = standard()
    f.canary = status
    report = tmp_path / "r.json"
    assert run(f, "--report", str(report)) == 3
    assert not (tmp_path / "acl").exists() and not (tmp_path / "raw").exists()
    assert not any("/content/" in u or "/permissions" in u for u in f.requests)
    assert json.loads(report.read_text())["result"] == "auth_failed"


def test_mid_run_401_exits_3_and_keeps_the_old_file(tmp_path):
    f = standard()
    assert run(f) == 0
    old = acl_path(tmp_path).read_bytes()
    f.fail["/content/search"] = 401
    assert run(f) == 3 and acl_path(tmp_path).read_bytes() == old


def test_403_on_one_page_with_a_passing_canary_omits_only_that_page(tmp_path):
    f = standard()
    f.add("1005", cql=False)
    seed_state(tmp_path, **{"1005": 1})
    f.fail["/content/1005"] = 403
    assert run(f) == 0
    assert "1005" not in snap(tmp_path)["pages"] and "1001" in snap(tmp_path)["pages"]
    assert "1005" in drift(tmp_path)


def test_403_on_one_page_with_a_failing_canary_aborts_with_exit_3(tmp_path):
    f = standard()
    f.add("1005", cql=False)
    seed_state(tmp_path, **{"1005": 1})
    f.fail["/content/1005"] = 403
    f.space_script = [200, 200, 401]  # canary, get_space pass; the re-check after the page 403 fails
    assert run(f) == 3
    assert not acl_path(tmp_path).exists()


def test_403_on_the_per_page_restriction_read_with_a_failing_canary_aborts(tmp_path):
    f = standard()
    f.pages["1002"]["shape"] = "missing"  # forces the per-page restriction read
    f.fail["/content/1002/restriction"] = 403
    f.space_script = [200, 200, 401]
    assert run(f) == 3 and not acl_path(tmp_path).exists()


def test_personal_space_is_refused_before_anything_is_read(tmp_path):
    f = standard()
    f.space_type = "personal"
    report = tmp_path / "r.json"
    assert run(f, "--report", str(report)) == 2
    assert not (tmp_path / "acl").exists() and not any("/content/" in u for u in f.requests)
    check(json.loads(report.read_text()), "stage_report.v1")


def test_no_space_configured_exits_2_without_a_request(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("CONFLUENCE_SPACE_ID")
    f = standard()
    assert run(f) == 2 and f.requests == []
    assert "CONFLUENCE_SPACE_ID" in capsys.readouterr().err


def test_status_draft_is_never_requested(tmp_path):
    f = standard()
    f.add("1005", cql=False)
    seed_state(tmp_path, **{"1005": 1})
    assert run(f) == 0
    assert f.requests and not any("draft" in u for u in f.requests)


def test_a_snapshot_that_breaks_the_contract_is_never_written(tmp_path, caplog):
    f = standard()
    f.space_type = "Bad Type!"  # the contract pattern rejects it
    assert run(f) == 1
    assert not acl_path(tmp_path).exists()
    assert "Bad Type" not in caplog.text and "error=contract_violation" in caplog.text


# --- drift

def test_trashed_page_is_absent_and_flagged(tmp_path):
    f = standard()
    f.add("1005", status="trashed", cql=False)
    seed_state(tmp_path, **{"1001": 1, "1002": 1, "1003": 1, "1004": 1, "1005": 1})
    assert run(f) == 0
    assert "1005" not in snap(tmp_path)["pages"] and drift(tmp_path) == ["1005"]


def test_trashed_page_the_search_index_still_lists_is_absent_and_flagged(tmp_path):
    f = standard()
    f.add("1005", status="trashed")
    seed_state(tmp_path, **{"1001": 1, "1002": 1, "1003": 1, "1004": 1, "1005": 1})
    assert run(f) == 0
    assert "1005" not in snap(tmp_path)["pages"] and drift(tmp_path) == ["1005"]


def test_deleted_page_is_absent_and_flagged(tmp_path):
    seed_state(tmp_path, **{"1001": 1, "1002": 1, "1003": 1, "1004": 1, "1099": 1})  # 1099: 404 everywhere
    assert run(standard()) == 0
    assert drift(tmp_path) == ["1099"]


def test_restored_page_is_drift_new(tmp_path):
    f = standard()
    seed_state(tmp_path, **{"1001": 1, "1002": 1, "1003": 1})  # 1004 was trashed and removed from state, now back
    report = tmp_path / "r.json"
    assert run(f, "--report", str(report)) == 0
    assert drift(tmp_path) == ["1004"]
    rep = json.loads(report.read_text())
    assert rep["drift_pages"] == 1 and rep["counts"]["drift_new"] == 1


def test_vanished_attachment_is_drift_on_its_parent_page(tmp_path):
    f = standard()
    f.atts = {"att2": "1001"}
    seed_state(tmp_path, **{"1001": 1, "1002": 1, "1003": 1, "1004": 1})
    (tmp_path / "raw" / "attachments").mkdir()
    (tmp_path / "raw" / "attachments" / "_state.json").write_text(json.dumps({
        "att1": {"version": 1, "page_id": "1002", "sha256": "x", "space_id": "9", "title": TITLE},
        "att2": {"version": 1, "page_id": "1001", "sha256": "x", "space_id": "9", "title": TITLE},
    }))
    assert run(f) == 0
    assert drift(tmp_path) == ["1002"]


def test_an_empty_attachment_listing_is_not_read_as_everything_vanished(tmp_path):
    seed_state(tmp_path, **{"1001": 1, "1002": 1, "1003": 1, "1004": 1})
    (tmp_path / "raw" / "attachments").mkdir()
    (tmp_path / "raw" / "attachments" / "_state.json").write_text(json.dumps(
        {"att1": {"version": 1, "page_id": "1002", "sha256": "x", "space_id": "9", "title": TITLE}}))
    assert run(standard()) == 0
    assert drift(tmp_path) == []


def test_version_mismatch_between_snapshot_and_state_is_drift(tmp_path):
    f = standard()
    f.pages["1001"]["version"] = 3
    seed_state(tmp_path, **{"1001": 2, "1002": 1, "1003": 1, "1004": 1})
    report = tmp_path / "r.json"
    assert run(f, "--report", str(report)) == 0
    assert drift(tmp_path) == ["1001"] and snap(tmp_path)["pages"]["1001"]["version"] == 3
    assert json.loads(report.read_text())["counts"]["drift_version_mismatch"] == 1


def test_a_corrupt_previous_snapshot_is_treated_as_none(tmp_path):
    (tmp_path / "acl").mkdir()
    acl_path(tmp_path).write_text("{not json")
    assert run(standard()) == 0
    check(snap(tmp_path), "acl_snapshot.v1")


# --- review fixes

BAD_ENTRIES = [{"email": USER_EMAIL, "displayName": DISPLAY}, {"accountId": None}, {"accountId": "has space@x"}, "junk", {"accountId": 7}]


@pytest.mark.parametrize("bad", BAD_ENTRIES)
def test_a_level_with_only_unnameable_entries_is_never_open(tmp_path, bad):
    f = standard()
    f.add("1005", raw=restr_raw([bad]))  # restricted to someone we cannot name, in the CQL and per-page read alike
    assert run(f) == 0
    s = snap(tmp_path)
    assert "1005" not in s["pages"]
    loaded = load_snapshot(acl_path(tmp_path), 300)
    assert not can_read(OPEN, "1005", loaded) and not can_read(Principal(OWNER), "1005", loaded)


@pytest.mark.parametrize("bad", BAD_ENTRIES)
def test_one_bad_and_one_good_entry_keeps_only_the_good_one(tmp_path, bad):
    f = standard()
    f.add("1005", raw=restr_raw([bad, {"accountId": OWNER, "email": USER_EMAIL}]))
    assert run(f) == 0
    assert snap(tmp_path)["pages"]["1005"]["read_levels"] == [[{"type": "user", "id": OWNER}]]


def test_a_list_truncated_only_by_a_next_link_is_not_trusted(tmp_path):
    f = standard()
    f.add("1005", raw=restr_raw([{"accountId": OWNER}], _links={"next": "/rest/api/x?start=1"}))
    assert run(f) == 0
    assert "1005" not in snap(tmp_path)["pages"]  # the per-page read is truncated the same way: omitted, not open


def test_a_full_page_of_users_is_not_trusted_even_when_size_equals_the_count(tmp_path):
    f = standard()
    f.add("1005", raw=restr_raw([{"accountId": OWNER}], limit=1))
    assert run(f) == 0
    assert "1005" not in snap(tmp_path)["pages"]


def test_a_cql_item_from_another_space_is_not_recorded_with_this_spaces_readers(tmp_path):
    f = standard()
    f.add("1010", space="OTHER")
    seed_state(tmp_path, **{"1001": 1, "1002": 1, "1003": 1, "1004": 1, "1010": 1})
    assert run(f) == 0
    assert "1010" not in snap(tmp_path)["pages"] and "1010" in drift(tmp_path)
    assert any("/content/1010" in u for u in f.requests)  # went through get_content, which enforces the space


def test_a_cql_item_from_another_space_that_ingest_does_not_know_is_simply_absent(tmp_path):
    f = standard()
    f.add("1010", space="OTHER")
    assert run(f) == 0
    assert "1010" not in snap(tmp_path)["pages"]


@pytest.mark.parametrize("bad", [None, "1002", {"type": "page"}, {"id": 1002}])
def test_an_ancestor_entry_we_cannot_name_omits_the_page_and_counts_it_missing(tmp_path, bad):
    f = standard()
    f.add("1005")
    f.pages["1005"]["raw_ancestors"] = [{"id": "1001"}, bad]
    report = tmp_path / "r.json"
    assert run(f, "--report", str(report)) == 0
    assert "1005" not in snap(tmp_path)["pages"]
    assert json.loads(report.read_text())["counts"]["missing"] == 1


def test_group_member_ids_that_are_missing_null_or_malformed_are_skipped(tmp_path):
    f = standard()
    f.groups[GROUP] = [MEMBER, "NOID", "bad id@x"]
    orig = f.handle

    def handle(req):
        r = orig(req)
        if req.url.path == "/wiki/rest/api/group/member":
            body = r.json()
            body["results"].append({"accountId": None})
            return httpx.Response(200, json=body)
        return r
    f.handle = handle
    assert run(f) == 0
    assert snap(tmp_path)["groups"][GROUP]["members"] == [MEMBER]


def test_403_on_group_members_with_a_passing_canary_fails_with_exit_1_not_auth_failed(tmp_path):
    f = standard()
    f.fail["/group/member"] = 403
    report = tmp_path / "r.json"
    assert run(f, "--report", str(report)) == 1
    assert json.loads(report.read_text())["result"] == "failed" and not acl_path(tmp_path).exists()


def test_403_on_group_members_with_a_failing_canary_exits_3(tmp_path):
    f = standard()
    f.fail["/group/member"] = 403
    f.space_script = [200, 200, 401]
    assert run(f) == 3 and not acl_path(tmp_path).exists()


@pytest.mark.parametrize("nxt", ["https://evil.example/wiki/rest/api/content/search?start=1", "//evil.example/x", "http://x.atlassian.net/wiki/x"])
def test_a_pagination_link_leaving_the_site_is_refused_and_never_requested(tmp_path, nxt):
    f = standard()
    orig = f.handle

    def handle(req):
        if req.url.path == "/wiki/rest/api/content/search":
            return httpx.Response(200, json={"results": [], "_links": {"next": nxt}})
        return orig(req)
    f.handle = handle
    assert run(f) == 1
    assert not acl_path(tmp_path).exists()
    assert not any("evil.example" in u for u in f.requests)
    assert not any(u.startswith("http://") for u in f.requests)


# --- v1 vs v2 ancestor guard (a Cloud folder v1 omits could hide a restriction: fail closed)

def v2(f, pid, results, **extra):
    f.pages[pid]["v2_raw"] = {"results": results, **extra}


def guarded():
    f = standard()
    f.add("1010", ancestors=["1002"])
    return f


def test_matching_v1_and_v2_chains_keep_the_page_with_unchanged_levels(tmp_path, caplog):
    caplog.set_level("INFO", logger="ingest")
    f = guarded()
    v2(f, "1010", [{"id": "1002", "type": "page"}])
    assert run(f) == 0
    s = snap(tmp_path)
    assert s["pages"]["1010"]["read_levels"] == s["pages"]["1003"]["read_levels"] != []
    assert "ancestor_mismatch=0" in caplog.text
    assert any("/pages/1010/ancestors" in u for u in f.requests)


def test_v2_extra_ancestor_omits_the_page_and_counts_it(tmp_path, caplog):
    caplog.set_level("INFO", logger="ingest")
    f = guarded()
    v2(f, "1010", [{"id": "1002", "type": "page"}, {"id": "9999", "type": "page"}])
    assert run(f) == 0
    assert "1010" not in snap(tmp_path)["pages"] and "1001" in snap(tmp_path)["pages"]
    assert "missing=1 changed=0 ancestor_mismatch=1" in caplog.text
    assert "acl.ancestor_mismatch page=1010" in caplog.text and TITLE not in caplog.text


def test_v2_with_a_different_id_of_the_same_length_omits_the_page(tmp_path):
    f = guarded()
    v2(f, "1010", [{"id": "9999", "type": "page"}])
    assert run(f) == 0 and "1010" not in snap(tmp_path)["pages"]


def test_v2_missing_an_ancestor_v1_has_omits_the_page(tmp_path):
    f = guarded()
    v2(f, "1010", [])
    assert run(f) == 0 and "1010" not in snap(tmp_path)["pages"]


def test_same_ids_but_a_folder_type_omits_the_page(tmp_path, caplog):
    caplog.set_level("INFO", logger="ingest")
    f = guarded()
    v2(f, "1010", [{"id": "1002", "type": "folder"}])
    assert run(f) == 0
    assert "1010" not in snap(tmp_path)["pages"]
    assert "ancestor_mismatch=1" in caplog.text


def test_v2_not_found_omits_the_page_without_counting_a_mismatch(tmp_path, caplog):
    caplog.set_level("INFO", logger="ingest")
    f = guarded()
    f.fail["/pages/1010/ancestors"] = 404
    assert run(f) == 0
    assert "1010" not in snap(tmp_path)["pages"]
    assert "missing=1 changed=0 ancestor_mismatch=0" in caplog.text


def test_v2_403_with_a_passing_canary_omits_only_that_page(tmp_path):
    f = guarded()
    f.fail["/pages/1010/ancestors"] = 403
    assert run(f) == 0
    assert "1010" not in snap(tmp_path)["pages"] and "1001" in snap(tmp_path)["pages"]


def test_v2_403_with_a_failing_canary_aborts_with_exit_3(tmp_path):
    f = guarded()
    f.fail["/pages/1010/ancestors"] = 403
    f.space_script = [200, 200, 401]  # canary, get_space pass; the re-check after the v2 403 fails
    assert run(f) == 3
    assert not acl_path(tmp_path).exists()


# The real v2 ancestors endpoint sends no `_links.next` (checked live 2026-10-28), so this covers the
# defensive `_pages` path only, in case the API starts paginating.
def test_v2_ancestors_paginated_over_two_pages_are_merged(tmp_path):
    f = standard()
    f.add("1011", ancestors=["1001", "1002"])
    f.v2_size = 1
    assert run(f) == 0
    assert "1011" in snap(tmp_path)["pages"]
    assert sum("/pages/1011/ancestors" in u for u in f.requests) == 2


@pytest.mark.parametrize("payload", [
    {"nope": []},
    {"results": "x"},
    {"results": [{"type": "page"}]},
    {"results": ["1002"]},
    {"results": [{"id": 1002, "type": "page"}]},
])
def test_malformed_v2_payload_omits_the_page_and_counts_it(tmp_path, payload, caplog):
    caplog.set_level("INFO", logger="ingest")
    f = guarded()
    f.pages["1010"]["v2_raw"] = payload
    assert run(f) == 0
    assert "1010" not in snap(tmp_path)["pages"]
    assert "ancestor_mismatch=1" in caplog.text


def test_the_report_carries_ancestor_mismatch(tmp_path):
    f = guarded()
    v2(f, "1010", [])
    rep = tmp_path / "r.json"
    assert run(f, "--report", str(rep)) == 0
    assert json.loads(rep.read_text())["counts"]["ancestor_mismatch"] == 1
