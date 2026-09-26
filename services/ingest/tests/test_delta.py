"""Gate tests for `ingest delta` and `ingest pages`: cursor, early stop, no delete by absence, the
confirmed-delete rule, drift ids, attachment listings and the stage report. A fake Confluence behind
httpx.MockTransport, tmp dirs, no network. All ids, titles, emails and tokens here are invented."""
import json
import os
import re

import httpx
import pytest
from rag_common import check

from ingest.__main__ import main
from ingest.client import ConfluenceClient, parse_ts
from ingest.sync import newest

SITE = "https://x.atlassian.net"
EMAIL, TOKEN = "sentinel.person@example.invalid", "TOKEN_SENTINEL_0000"
TITLE = "SENTINEL_TITLE_ALPHA"
PDF = "application/pdf"
PAGE_GET = re.compile(r"/wiki/api/v2/pages/[0-9]+$")


def T(n: int) -> str:
    """A server timestamp n minutes into an invented morning, UTC with a Z suffix like the live API."""
    return f"2026-03-01T{10 + n // 60:02d}:{n % 60:02d}:00.000Z"


class Fake:
    """Serves the v2 endpoints delta and pages use. Listings are sorted newest first and paginated;
    every request is recorded (`requests` = paths, `urls` = full urls)."""

    def __init__(self, pages=0, atts=0):
        self.pages: dict[str, dict] = {}
        self.atts: dict[str, dict] = {}
        self.canary = [200]
        self.list_status = self.attlist_status = 0
        self.page_status: dict[str, int] = {}
        self.malformed: set[str] = set()
        self.att_status: dict[str, int] = {}
        self.download_status: dict[str, int] = {}
        self.head_first: list[dict] = []  # items forced to the head of the page listing, out of order
        self.page_size = 100
        self.requests: list[str] = []
        self.urls: list[str] = []
        self.clock = 0
        for n in range(pages):
            self.add_page(str(101 + n))
        for n in range(atts):
            self.add_att(f"att{n + 1}", "101")

    def tick(self) -> str:
        self.clock += 1
        return T(self.clock)

    def add_page(self, pid, version=1, space="9", status="current", created=None):
        self.pages[pid] = {"title": f"{TITLE}_{pid}", "version": version, "space": space, "status": status,
                           "created": created or self.tick()}

    def edit(self, pid):
        self.pages[pid]["version"] += 1
        self.pages[pid]["created"] = self.tick()

    def add_att(self, aid, page, version=1, status="current", created=None):
        self.atts[aid] = {"page": page, "version": version, "status": status, "title": f"{aid}.pdf",
                          "created": created or self.tick()}

    def client(self) -> ConfluenceClient:
        return ConfluenceClient(SITE, EMAIL, TOKEN, transport=httpx.MockTransport(self.handle), sleep=lambda s: None)

    def _listing(self, req, items, path):
        items = sorted(items, key=lambda x: parse_ts(x["version"]["createdAt"]), reverse=True)
        if path.endswith("/pages") and self.head_first:
            items = self.head_first + [i for i in items if i["id"] not in {h["id"] for h in self.head_first}]
        start = int(req.url.params.get("cursor", 0))
        chunk = items[start:start + self.page_size]
        more = start + self.page_size < len(items)
        return httpx.Response(200, json={
            "results": chunk, "_links": {"next": f"{path}?cursor={start + self.page_size}"} if more else {}})

    def _att(self, aid, a):
        return {"id": aid, "pageId": a["page"], "version": {"number": a["version"], "createdAt": a["created"]},
                "mediaType": PDF, "fileSize": 10, "title": a["title"], "status": a["status"],
                "_links": {"download": f"/download/attachments/{a['page']}/{aid}"}}

    def handle(self, req: httpx.Request) -> httpx.Response:
        path = req.url.path
        self.requests.append(path)
        self.urls.append(str(req.url))
        if path.startswith("/wiki/api/v2/spaces"):
            status = self.canary.pop(0) if len(self.canary) > 1 else self.canary[0]
            return httpx.Response(status, json={})
        if path == "/wiki/api/v2/pages":
            if self.list_status:
                return httpx.Response(self.list_status, json={})
            return self._listing(req, [
                {"id": i, "title": p["title"], "spaceId": p["space"],
                 "version": {"number": p["version"], "createdAt": p["created"]}}
                for i, p in self.pages.items() if p["status"] == "current" and p["space"] == "9"], path)
        m = re.fullmatch(r"/wiki/api/v2/pages/([0-9]+)/attachments", path)
        if m:
            return httpx.Response(200, json={"results": [
                self._att(i, a) for i, a in self.atts.items() if a["page"] == m.group(1) and a["status"] == "current"],
                "_links": {}})
        if path.startswith("/wiki/api/v2/pages/"):
            pid = path.rsplit("/", 1)[1]
            if self.page_status.get(pid):
                return httpx.Response(self.page_status[pid], json={})
            if pid in self.malformed:
                return httpx.Response(200, content=b"<html>not json</html>")
            p = self.pages[pid]
            return httpx.Response(200, json={
                "id": pid, "title": p["title"], "spaceId": p["space"], "status": p["status"],
                "version": {"number": p["version"], "createdAt": p["created"]},
                "body": {"storage": {"value": f"<p>{pid} v{p['version']}</p>"}},
                "_links": {"webui": f"/spaces/S/pages/{pid}"}})
        if path.startswith("/wiki/api/v2/attachments/"):
            aid = path.rsplit("/", 1)[1]
            if self.att_status.get(aid):
                return httpx.Response(self.att_status[aid], json={})
            if aid not in self.atts:
                return httpx.Response(404, json={})
            return httpx.Response(200, json=self._att(aid, self.atts[aid]))
        if path == "/wiki/api/v2/attachments":
            if self.attlist_status:
                return httpx.Response(self.attlist_status, json={})
            return self._listing(req, [self._att(i, a) for i, a in self.atts.items()], path)
        if path.startswith("/wiki/download/attachments/"):
            if self.download_status.get(path.rsplit("/", 1)[1]):
                return httpx.Response(self.download_status[path.rsplit("/", 1)[1]], json={})
            return httpx.Response(200, content=f"bytes of {path.rsplit('/', 1)[1]}".encode())
        raise AssertionError(f"unexpected request {path}")

    def gets(self) -> list[str]:
        return [r for r in self.requests if PAGE_GET.fullmatch(r)]

    def downloads(self) -> list[str]:
        return [r for r in self.requests if r.startswith("/wiki/download/")]

    def listings(self, name) -> int:
        return sum(1 for u in self.urls if u.split("?")[0].endswith(f"/wiki/api/v2/{name}"))


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "9")
    monkeypatch.delenv("INGEST_DELTA_OVERLAP_S", raising=False)


def run(fake, *argv):
    return main(list(argv), client=fake.client())


def raw(tmp_path):
    return tmp_path / "raw"


def crawl_path(tmp_path):
    return raw(tmp_path) / "_crawl.json"


def crawl(tmp_path):
    return json.loads(crawl_path(tmp_path).read_text())


def tombstones(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def page_files(tmp_path):
    return {p.name: p.read_bytes() for p in sorted(raw(tmp_path).glob("[0-9]*.json"))}


def att_files(tmp_path):
    return {p.name for p in (raw(tmp_path) / "attachments").glob("att*")}


def seeded(tmp_path, pages=11, atts=0, setup=None):
    """A fake already ingested by `full`, and a first delta that sets the cursor."""
    fake = Fake(pages, atts)
    if setup:
        setup(fake)
    assert run(fake, "full") == 0
    assert run(fake, "delta") == 0
    assert crawl_path(tmp_path).exists()
    fake.requests.clear()
    fake.urls.clear()
    return fake


def report_of(path):
    data = json.loads(path.read_text())
    check(data, "stage_report.v1")
    return data


# --- never deletes by absence

def test_delta_never_deletes_a_page_or_attachment_that_is_only_absent_from_the_listing(tmp_path):
    fake = seeded(tmp_path, pages=11, atts=2)
    before, before_atts = page_files(tmp_path), att_files(tmp_path)
    for pid in ("101", "102", "103", "104", "105"):  # five of 11: far past the guard, and still nothing goes
        del fake.pages[pid]
    del fake.atts["att1"]
    fake.edit("110")
    assert run(fake, "delta") == 0
    after = page_files(tmp_path)
    assert set(after) == set(before)
    assert att_files(tmp_path) == before_atts
    assert not (raw(tmp_path) / "_deleted.jsonl").exists()
    assert not (raw(tmp_path) / "attachments" / "_deleted.jsonl").exists()


def test_no_cursor_gives_a_full_listing_and_still_no_deletes(tmp_path):
    fake = Fake(6, atts=1)
    assert run(fake, "full") == 0
    before = page_files(tmp_path)
    del fake.pages["101"]
    fake.page_size = 2
    fake.requests.clear(), fake.urls.clear()
    report = tmp_path / "r.json"
    assert not crawl_path(tmp_path).exists()
    assert run(fake, "delta", "--report", str(report)) == 0
    assert fake.listings("pages") == 3  # 5 pages at 2 per page: no early stop without a cursor
    assert report_of(report)["counts"]["pages_candidates"] == 5
    assert set(page_files(tmp_path)) == set(before)  # 101 is absent from the listing, and kept
    assert not (raw(tmp_path) / "_deleted.jsonl").exists()
    assert crawl(tmp_path)["pages_cursor"] == max(p["created"] for p in fake.pages.values())


# --- cost and early stop

def test_no_change_delta_makes_at_most_three_calls_and_reports_unchanged(tmp_path):
    fake = seeded(tmp_path, pages=11, atts=3)
    report = tmp_path / "r.json"
    assert run(fake, "delta", "--report", str(report)) == 0
    assert len(fake.requests) <= 3, fake.requests
    assert fake.requests[0].startswith("/wiki/api/v2/spaces")
    data = report_of(report)
    assert data["mode"] == "delta" and data["changed"] is False and data["changed_pages"] == []
    assert fake.gets() == [] and fake.downloads() == []


def test_early_stop_does_not_request_later_pages(tmp_path, monkeypatch):
    fake = seeded(tmp_path, pages=6)
    monkeypatch.setenv("INGEST_DELTA_OVERLAP_S", "0")
    fake.page_size = 2
    assert run(fake, "delta") == 0
    assert fake.listings("pages") == 2  # page 2 is all older than the cursor, so page 3 is never requested
    fake.edit("103")
    fake.requests.clear(), fake.urls.clear()
    assert run(fake, "delta") == 0
    assert fake.listings("pages") == 2 and fake.gets() == ["/wiki/api/v2/pages/103"]  # of 3 pages of listing


def test_overlap_item_with_the_same_version_is_not_refetched(tmp_path):
    fake = seeded(tmp_path, pages=11, atts=2)
    assert run(fake, "delta") == 0
    assert fake.listings("pages") == 1
    assert fake.gets() == [] and fake.downloads() == []  # the whole window was re-read, none of it refetched


def test_utc_comparison_survives_mixed_offsets(tmp_path, monkeypatch):
    monkeypatch.setenv("INGEST_DELTA_OVERLAP_S", "0")
    fake = Fake(3)
    assert run(fake, "full") == 0
    # 12:00+02:00 is 10:00Z; the page edited at 10:30Z is newer even though "10:30" sorts before "12:00".
    fake.pages["101"]["created"] = "2026-03-01T10:30:00.000Z"
    fake.pages["102"]["created"] = "2026-03-01T09:00:00.000Z"
    fake.pages["103"]["created"] = "2026-03-01T09:30:00.000Z"
    fake.pages["101"]["version"] = 2
    fake.requests.clear()
    crawl_path(tmp_path).write_text(json.dumps({"pages_cursor": "2026-03-01T12:00:00.000+02:00", "attachments_cursor": None}))
    assert run(fake, "delta") == 0
    assert fake.gets() == ["/wiki/api/v2/pages/101"]
    assert crawl(tmp_path)["pages_cursor"] == "2026-03-01T10:30:00.000Z"


def test_newest_compares_instants_not_strings():
    items = [{"version": {"createdAt": "2026-03-01T23:00:00.000+05:00"}},  # 18:00Z
             {"version": {"createdAt": "2026-03-01T19:00:00.000Z"}},
             {"version": {"createdAt": "junk"}}, {}]
    assert newest(items, None) == "2026-03-01T19:00:00.000Z"
    assert newest(items, "2026-03-02T00:00:00Z") == "2026-03-02T00:00:00Z"  # never backwards
    assert newest([], None) is None


# --- cursor

def test_cursor_advances_after_success_and_delta_reports_the_edit(tmp_path):
    fake = seeded(tmp_path, pages=3)
    old = crawl(tmp_path)
    fake.edit("102")
    report = tmp_path / "r.json"
    assert run(fake, "delta", "--report", str(report)) == 0
    data = report_of(report)
    assert data["changed"] is True
    assert data["changed_pages"] == [{"page_id": "102", "version": 2, "edited_at": fake.pages["102"]["created"]}]
    assert crawl(tmp_path)["pages_cursor"] == fake.pages["102"]["created"] != old["pages_cursor"]


@pytest.mark.parametrize("knob", ["canary", "pages500", "atts500", "mid401", "mid500_attachments"])
def test_cursor_does_not_advance_on_any_failure(tmp_path, knob):
    fake = seeded(tmp_path, pages=3, atts=1)
    fake.edit("101")
    fake.add_att("att9", "101")
    old = crawl_path(tmp_path).read_bytes()
    if knob == "canary":
        fake.canary = [401]
    elif knob == "pages500":
        fake.list_status = 500
    elif knob == "atts500":
        fake.attlist_status = 500
    elif knob == "mid401":
        fake.page_status["101"] = 401
    else:
        fake.attlist_status = 429
    assert run(fake, "delta") != 0
    assert crawl_path(tmp_path).read_bytes() == old
    fake.canary, fake.list_status, fake.attlist_status, fake.page_status = [200], 0, 0, {}
    assert run(fake, "delta") == 0  # the same window is re-read and the work is done
    assert json.loads((raw(tmp_path) / "101.json").read_text())["version"] == 2
    assert crawl(tmp_path)["pages_cursor"] == fake.pages["101"]["created"]


def test_cursor_is_written_last_through_write_atomic(tmp_path, monkeypatch):
    fake = seeded(tmp_path, pages=3, atts=1)
    fake.edit("101")
    written = []
    import ingest.__main__ as m
    import ingest.sync as s
    real = m.write_atomic

    def spy(path, data):
        written.append(path.name)
        real(path, data)

    monkeypatch.setattr(m, "write_atomic", spy)
    monkeypatch.setattr(s, "write_atomic", spy)
    assert run(fake, "delta") == 0
    assert written[-1] == "_crawl.json" and written.count("_crawl.json") == 1


def test_a_crash_in_the_cursor_write_leaves_the_old_cursor_and_no_temp_file(tmp_path, monkeypatch):
    fake = seeded(tmp_path, pages=3)
    fake.edit("101")
    old = crawl_path(tmp_path).read_bytes()
    real = os.replace

    def boom(src, dst):
        if str(dst).endswith("_crawl.json"):
            raise OSError("disk")
        real(src, dst)

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        run(fake, "delta")
    assert crawl_path(tmp_path).read_bytes() == old
    assert not list(raw(tmp_path).glob("*.tmp")) and not list(raw(tmp_path).glob(".*.tmp"))


def test_bad_overlap_is_a_config_error(tmp_path, monkeypatch):
    for bad in ("soon", "-5"):
        monkeypatch.setenv("INGEST_DELTA_OVERLAP_S", bad)
        f = Fake(1)
        assert run(f, "delta") == 2 and f.requests == []


# --- confirmed delete (pages)

def test_trashed_page_is_a_confirmed_delete_with_its_attachments(tmp_path):
    fake = seeded(tmp_path, pages=3, atts=1)
    fake.pages["101"]["status"] = "trashed"
    assert run(fake, "pages", "--id", "101") == 0
    assert "101.json" not in page_files(tmp_path)
    assert [t["reason"] for t in tombstones(raw(tmp_path) / "_deleted.jsonl")] == ["not_current"]
    assert att_files(tmp_path) == set()
    assert [t["reason"] for t in tombstones(raw(tmp_path) / "attachments" / "_deleted.jsonl")] == ["unknown_page"]


def test_page_moved_out_of_scope_is_a_confirmed_delete(tmp_path):
    fake = seeded(tmp_path, pages=3)
    fake.pages["102"]["space"] = "7"
    assert run(fake, "pages", "--id", "102") == 0
    assert "102.json" not in page_files(tmp_path)
    assert tombstones(raw(tmp_path) / "_deleted.jsonl")[0]["reason"] == "out_of_scope"


def test_404_with_a_failing_canary_deletes_nothing_and_exits_3(tmp_path):
    fake = seeded(tmp_path, pages=3)
    before = page_files(tmp_path)
    fake.page_status["101"] = 404
    fake.canary = [200, 401]  # passes at the start of the run, fails when the 404 is re-checked
    report = tmp_path / "r.json"
    assert run(fake, "pages", "--id", "101", "--report", str(report)) == 3
    assert page_files(tmp_path) == before
    assert not (raw(tmp_path) / "_deleted.jsonl").exists()
    assert report_of(report)["result"] == "auth_failed"


def test_404_with_a_passing_canary_is_confirmed_and_exempt_from_the_guard(tmp_path):
    fake = seeded(tmp_path, pages=11)
    ids = ["101", "102", "103", "104"]  # 4 of 11: a set-difference delete of this size would be refused
    for pid in ids:
        fake.page_status[pid] = 404
    argv = [x for pid in ids for x in ("--id", pid)]
    assert run(fake, "pages", *argv) == 0
    assert len(page_files(tmp_path)) == 7
    assert sorted(t["id"] for t in tombstones(raw(tmp_path) / "_deleted.jsonl")) == ids
    assert {t["reason"] for t in tombstones(raw(tmp_path) / "_deleted.jsonl")} == {"confirmed_404"}


@pytest.mark.parametrize("knob", ["500", "429", "403", "malformed", "no_body"])
def test_unconfirmed_failures_keep_the_page_and_fail_the_run(tmp_path, knob):
    fake = seeded(tmp_path, pages=3)
    before = page_files(tmp_path)
    if knob in ("500", "429", "403"):
        fake.page_status["101"] = int(knob)  # 403 with a passing canary: only this page is unreadable
    elif knob == "malformed":
        fake.malformed.add("101")
    else:
        fake.page_status.pop("101", None)
        handle = fake.handle
        fake.handle = lambda req: (httpx.Response(200, json={"id": "101", "status": "current"})
                                   if req.url.path.endswith("/pages/101") else handle(req))
    report = tmp_path / "r.json"
    assert run(fake, "pages", "--id", "101", "--report", str(report)) == 1
    assert page_files(tmp_path) == before
    assert not (raw(tmp_path) / "_deleted.jsonl").exists()
    data = report_of(report)
    assert data["counts"]["pages_unconfirmed"] == 1 and data["counts"]["pages_deleted"] == 0


def test_pages_forces_a_refetch_of_an_unchanged_page(tmp_path):
    fake = seeded(tmp_path, pages=3, atts=1)
    report = tmp_path / "r.json"
    assert run(fake, "pages", "--id", "101", "--report", str(report)) == 0
    assert fake.gets() == ["/wiki/api/v2/pages/101"]
    assert "/wiki/api/v2/pages/101/attachments" in fake.requests
    data = report_of(report)
    assert data["mode"] == "pages" and data["counts"]["pages_changed"] == 1
    assert data["changed_pages"] == []  # the version did not change


def test_pages_space_refetches_every_body_and_deletes_nothing_by_absence(tmp_path):
    fake = seeded(tmp_path, pages=5)
    del fake.pages["105"]  # gone from the listing: `--space` never treats that as evidence
    assert run(fake, "pages", "--space", "9") == 0
    assert sorted(fake.gets()) == [f"/wiki/api/v2/pages/{p}" for p in ("101", "102", "103", "104")]
    assert "105.json" in page_files(tmp_path)
    assert not (raw(tmp_path) / "_deleted.jsonl").exists()


def test_wrong_space_and_bad_ids_exit_2_without_a_request(tmp_path):
    for argv in (["pages", "--space", "8"], ["pages", "--id", "../x"], ["pages", "--id", "12", "--id", "1 2"]):
        fake = Fake(1)
        assert run(fake, *argv) == 2 and fake.requests == []


# --- attachments

def test_attachment_dropped_from_a_changed_pages_listing_is_deleted_as_page_listing(tmp_path):
    fake = seeded(tmp_path, pages=3, atts=2)
    fake.add_att("att3", "102")
    assert run(fake, "delta") == 0
    assert att_files(tmp_path) == {"att1.json", "att1.bin", "att2.json", "att2.bin", "att3.json", "att3.bin"}
    del fake.atts["att1"]
    fake.edit("101")
    assert run(fake, "delta") == 0
    assert att_files(tmp_path) == {"att2.json", "att2.bin", "att3.json", "att3.bin"}
    assert tombstones(raw(tmp_path) / "attachments" / "_deleted.jsonl") == [
        {"id": "att1", "reason": "page_listing", "at": tombstones(raw(tmp_path) / "attachments" / "_deleted.jsonl")[0]["at"]}]


def test_new_attachment_in_the_delta_listing_is_downloaded_and_absent_ones_are_kept(tmp_path):
    fake = seeded(tmp_path, pages=3, atts=1)
    fake.add_att("att2", "102")
    del fake.atts["att1"]  # absent from the listing, on an unchanged page: kept
    assert run(fake, "delta") == 0
    assert att_files(tmp_path) == {"att1.json", "att1.bin", "att2.json", "att2.bin"}
    assert fake.downloads() == ["/wiki/download/attachments/102/att2"]


def test_moved_attachment_is_not_removed_by_the_old_pages_listing(tmp_path):
    fake = seeded(tmp_path, pages=3, atts=1)
    fake.atts["att1"]["page"] = "102"
    fake.atts["att1"]["created"] = fake.tick()
    fake.edit("101")
    assert run(fake, "delta") == 0
    assert "att1.json" in att_files(tmp_path)
    assert json.loads((raw(tmp_path) / "attachments" / "att1.json").read_text())["page_id"] == "102"


# --- drift ids

def write_drift(tmp_path, ids):
    (raw(tmp_path) / "_drift.json").write_text(json.dumps({"page_ids": ids}))


def test_drift_ids_are_rechecked_and_a_trashed_one_is_deleted_on_evidence(tmp_path):
    fake = seeded(tmp_path, pages=4)
    fake.pages["101"]["status"] = "trashed"
    write_drift(tmp_path, ["101", "102"])
    report = tmp_path / "r.json"
    assert run(fake, "delta", "--report", str(report)) == 0
    assert sorted(fake.gets()) == ["/wiki/api/v2/pages/101", "/wiki/api/v2/pages/102"]
    assert "101.json" not in page_files(tmp_path) and "102.json" in page_files(tmp_path)
    assert tombstones(raw(tmp_path) / "_deleted.jsonl")[0]["reason"] == "not_current"
    assert report_of(report)["counts"]["drift_checked"] == 2


def test_gone_drift_without_evidence_is_never_deleted(tmp_path):
    fake = seeded(tmp_path, pages=4)
    fake.page_status["101"] = 500  # cannot tell
    fake.page_status["102"] = 403  # a permission gap, canary passes
    fake.malformed.add("103")
    write_drift(tmp_path, ["101", "102", "103", "104"])  # 104 is fine and current
    before = page_files(tmp_path)
    report = tmp_path / "r.json"
    assert run(fake, "delta", "--report", str(report)) == 0  # drift alone never fails the delta or blocks its cursor
    assert page_files(tmp_path) == before
    assert not (raw(tmp_path) / "_deleted.jsonl").exists()
    assert report_of(report)["counts"]["pages_unconfirmed"] == 3


def test_drift_with_a_failing_canary_on_404_deletes_nothing(tmp_path):
    fake = seeded(tmp_path, pages=3)
    before = page_files(tmp_path)
    fake.page_status["101"] = 404
    fake.canary = [200, 401]
    write_drift(tmp_path, ["101"])
    assert run(fake, "delta") == 3
    assert page_files(tmp_path) == before


def test_vanished_attachment_drift_removes_it_via_the_pages_listing(tmp_path):
    fake = seeded(tmp_path, pages=3, atts=2)
    del fake.atts["att1"]
    write_drift(tmp_path, ["101"])
    assert run(fake, "delta") == 0
    assert att_files(tmp_path) == {"att2.json", "att2.bin"}
    assert tombstones(raw(tmp_path) / "attachments" / "_deleted.jsonl")[0]["reason"] == "page_listing"


def test_missing_or_malformed_drift_file_is_ignored(tmp_path):
    fake = seeded(tmp_path, pages=2)
    (raw(tmp_path) / "_drift.json").write_text("{not json")
    assert run(fake, "delta") == 0
    write_drift(tmp_path, ["abc", "../1", 7])
    assert run(fake, "delta") == 0 and fake.gets() == []


# --- report

def test_delta_and_pages_reports_hold_ids_and_counts_only(tmp_path):
    fake = seeded(tmp_path, pages=3, atts=1)
    fake.edit("102")
    for argv in (["delta"], ["pages", "--id", "102"]):
        report = tmp_path / f"{argv[0]}.json"
        assert run(fake, *argv, "--report", str(report)) == 0
        text = report.read_text()
        report_of(report)
        for leak in (TITLE, EMAIL, "sentinel.person", TOKEN, "att1.pdf", "<p>"):
            assert leak not in text


def test_failed_run_still_writes_a_valid_report(tmp_path):
    fake = seeded(tmp_path, pages=2)
    fake.list_status = 500
    report = tmp_path / "r.json"
    assert run(fake, "delta", "--report", str(report)) == 1
    assert report_of(report)["result"] == "failed"


def test_log_line_and_no_secret_or_body_in_logs(tmp_path, caplog):
    fake = seeded(tmp_path, pages=3)
    fake.edit("102")
    caplog.set_level("INFO")
    assert run(fake, "delta") == 0
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("ingest.delta"))
    assert re.fullmatch(r"ingest\.delta candidates=\d+ changed=1 unchanged=\d+ drift=0 cursor_age_s=\d+", line), line
    assert TOKEN not in caplog.text and "<p>" not in caplog.text


# --- review fixes

def test_an_old_item_at_the_head_of_a_page_does_not_hide_a_newer_edit(tmp_path, monkeypatch, caplog):
    fake = seeded(tmp_path, pages=3)
    monkeypatch.setenv("INGEST_DELTA_OVERLAP_S", "0")
    fake.edit("103")
    fake.head_first = [{"id": "102", "title": fake.pages["102"]["title"], "spaceId": "9",
                        "version": {"number": 1, "createdAt": "2026-02-01T00:00:00.000Z"}}]
    caplog.set_level("WARNING")
    assert run(fake, "delta") == 0
    assert fake.gets() == ["/wiki/api/v2/pages/103"]
    assert crawl(tmp_path)["pages_cursor"] == fake.pages["103"]["created"]
    assert "ingest.delta_unsorted count=" in caplog.text and TITLE not in caplog.text


def test_an_all_old_first_page_still_costs_one_listing_call(tmp_path, monkeypatch):
    fake = seeded(tmp_path, pages=3)
    monkeypatch.setenv("INGEST_DELTA_OVERLAP_S", "0")
    fake.page_size = 1
    fake.pages["101"]["created"] = fake.pages["102"]["created"] = fake.pages["103"]["created"] = "2026-01-01T00:00:00.000Z"
    assert run(fake, "delta") == 0
    assert fake.listings("pages") == 1


def test_failed_download_holds_the_attachment_cursor_below_it_until_it_succeeds(tmp_path, monkeypatch):
    fake = seeded(tmp_path, pages=3, atts=1)
    monkeypatch.setenv("INGEST_DELTA_OVERLAP_S", "0")
    fake.add_att("att2", "102")
    fake.add_att("att3", "103")
    fake.download_status["att2"] = 503
    assert run(fake, "delta") == 0
    assert "att3.bin" in att_files(tmp_path) and "att2.bin" not in att_files(tmp_path)
    assert parse_ts(crawl(tmp_path)["attachments_cursor"]) < parse_ts(fake.atts["att2"]["created"])
    del fake.download_status["att2"]
    assert run(fake, "delta") == 0
    assert "att2.bin" in att_files(tmp_path)  # retried, not skipped
    assert crawl(tmp_path)["attachments_cursor"] == fake.atts["att3"]["created"]  # and only now advanced


def moved_setup(fake):
    fake.add_att("att2", "103")  # a later attachment, so the move below is older than the attachments cursor


def moved_without_bump(tmp_path, monkeypatch):
    fake = seeded(tmp_path, pages=3, atts=1, setup=moved_setup)
    monkeypatch.setenv("INGEST_DELTA_OVERLAP_S", "0")
    fake.atts["att1"]["page"] = "102"  # moved; createdAt untouched, so it is not a delta candidate
    fake.edit("101")
    return fake


def test_moved_attachment_without_a_created_bump_is_kept_when_the_old_page_is_edited(tmp_path, monkeypatch):
    fake = moved_without_bump(tmp_path, monkeypatch)
    assert run(fake, "delta") == 0
    assert "/wiki/api/v2/attachments/att1" in fake.requests
    assert "att1.json" in att_files(tmp_path)
    assert json.loads((raw(tmp_path) / "attachments" / "att1.json").read_text())["page_id"] == "102"
    assert not (raw(tmp_path) / "attachments" / "_deleted.jsonl").exists()


@pytest.mark.parametrize("knob", ["500", "429", "403", "trashed", "gone"])
def test_page_listing_removal_needs_by_id_evidence(tmp_path, monkeypatch, knob):
    fake = moved_without_bump(tmp_path, monkeypatch)
    fake.atts["att1"]["page"] = "101"  # not moved: it simply vanished from the page's listing
    if knob in ("500", "429", "403"):
        fake.atts["att1"]["status"] = "trashed"  # off the page listing; the by-id read then fails
        fake.att_status["att1"] = int(knob)
    elif knob == "trashed":
        fake.atts["att1"]["status"] = "trashed"
    else:
        del fake.atts["att1"]
    report = tmp_path / "r.json"
    assert run(fake, "delta", "--report", str(report)) == 0
    removed = "att1.json" not in att_files(tmp_path)
    assert removed == (knob in ("trashed", "gone"))
    if removed:
        assert tombstones(raw(tmp_path) / "attachments" / "_deleted.jsonl")[0]["reason"] == "page_listing"
    else:
        assert report_of(report)["counts"]["attachments_unconfirmed"] == 1


def test_by_id_404_with_a_failing_canary_removes_nothing(tmp_path, monkeypatch):
    fake = moved_without_bump(tmp_path, monkeypatch)
    fake.atts["att1"]["page"] = "101"
    del fake.atts["att1"]
    fake.canary = [200, 401]  # passes at the start, fails when the by-id 404 is re-checked
    assert run(fake, "delta") == 3
    assert "att1.json" in att_files(tmp_path)


def test_drift_ids_settled_under_the_same_file_are_skipped_until_the_hash_changes(tmp_path):
    fake = seeded(tmp_path, pages=4)
    write_drift(tmp_path, ["101", "102"])
    assert run(fake, "delta") == 0
    assert sorted(fake.gets()) == ["/wiki/api/v2/pages/101", "/wiki/api/v2/pages/102"]
    fake.requests.clear()
    assert run(fake, "delta") == 0
    assert fake.gets() == [] and len(fake.requests) <= 3  # same file: nothing to re-check
    write_drift(tmp_path, ["101", "102", "103"])  # a fresh `ingest acl` result: everything once
    fake.requests.clear()
    assert run(fake, "delta") == 0
    assert sorted(fake.gets()) == [f"/wiki/api/v2/pages/{p}" for p in ("101", "102", "103")]
    assert crawl(tmp_path)["drift_ok"] == ["101", "102", "103"]


def test_unresolved_drift_ids_are_rechecked_every_run_and_never_deleted(tmp_path):
    fake = seeded(tmp_path, pages=3)
    fake.page_status["101"] = 500
    write_drift(tmp_path, ["101", "102"])
    assert run(fake, "delta") == 0
    assert "/wiki/api/v2/pages/102" in fake.requests
    fake.requests.clear()
    assert run(fake, "delta") == 0
    assert "/wiki/api/v2/pages/101" in fake.requests and "/wiki/api/v2/pages/102" not in fake.requests
    assert "101.json" in page_files(tmp_path) and crawl(tmp_path)["drift_ok"] == ["102"]


def test_future_dated_item_cannot_push_the_cursor_past_real_edits(tmp_path, caplog):
    fake = seeded(tmp_path, pages=3)
    fake.pages["101"]["created"] = "9999-12-31T00:00:00.000Z"
    caplog.set_level("WARNING")
    assert run(fake, "delta") == 0
    assert crawl(tmp_path)["pages_cursor"] == max(fake.pages[p]["created"] for p in ("102", "103"))
    assert "future_timestamps count=1" in caplog.text
    fake.edit("102")  # a real edit after that is still seen
    fake.requests.clear()
    assert run(fake, "delta") == 0
    assert "/wiki/api/v2/pages/102" in fake.requests


def test_a_future_cursor_on_disk_is_dropped_logged_and_repaired(tmp_path, caplog):
    fake = seeded(tmp_path, pages=3)
    crawl_path(tmp_path).write_text(json.dumps({"pages_cursor": "2999-01-01T00:00:00Z", "attachments_cursor": None}))
    caplog.set_level("WARNING")
    report = tmp_path / "r.json"
    assert run(fake, "delta", "--report", str(report)) == 0
    assert report_of(report)["counts"]["pages_candidates"] == 3  # full listing, not a blind delta
    assert "cursor_in_future" in caplog.text
    assert crawl(tmp_path)["pages_cursor"] == max(p["created"] for p in fake.pages.values())


def test_a_later_delta_removes_attachments_orphaned_by_an_aborted_run(tmp_path, monkeypatch):
    fake = seeded(tmp_path, pages=3, atts=1, setup=moved_setup)  # att2 is newer: att1 is not a delta candidate
    monkeypatch.setenv("INGEST_DELTA_OVERLAP_S", "0")
    fake.pages["101"]["status"] = "trashed"
    fake.page_status["102"] = 401  # 101 is deleted, then 102 aborts the run before any attachment work
    assert run(fake, "pages", "--id", "101", "--id", "102") == 3
    assert "101.json" not in page_files(tmp_path) and "att1.json" in att_files(tmp_path)
    fake.page_status.clear()
    assert run(fake, "delta") == 0
    assert att_files(tmp_path) == {"att2.json", "att2.bin"}
    assert tombstones(raw(tmp_path) / "attachments" / "_deleted.jsonl")[0]["reason"] == "unknown_page"


def test_counters_skip_stale_drift_ids_and_do_not_double_count(tmp_path):
    fake = seeded(tmp_path, pages=3)
    fake.edit("101")
    fake.page_status["101"] = 404  # the loader confirms it gone; it is also a drift id
    fake.page_status["999"] = 404  # a stale id we never stored
    write_drift(tmp_path, ["101", "999"])
    report = tmp_path / "r.json"
    assert run(fake, "delta", "--report", str(report)) == 0
    counts = report_of(report)["counts"]
    assert counts["pages_gone_404"] == 1 and counts["pages_deleted"] == 1
    assert fake.gets().count("/wiki/api/v2/pages/101") == 1
    assert len(tombstones(raw(tmp_path) / "_deleted.jsonl")) == 1
