"""Gate tests for `ingest full`: auth canary, 404 disambiguation, mass-delete guard, tombstones,
metadata freshness, sweep, stage report and exit codes. A fake Confluence behind httpx.MockTransport,
tmp dirs, no network. All ids, titles, emails and tokens here are invented."""
import json
import pathlib

import httpx
import pytest
from rag_common import check

from ingest.__main__ import main
from ingest.client import ConfluenceClient
from ingest.sync import _guard

SITE = "https://x.atlassian.net"
EMAIL, TOKEN = "sentinel.person@example.invalid", "TOKEN_SENTINEL_0000"
TITLE = "SENTINEL_TITLE_ALPHA"
PDF = "application/pdf"


class Fake:
    """Serves the v2 endpoints ingest uses. Knobs are plain attributes; `requests` records paths."""

    def __init__(self, pages=0, atts=0):
        self.pages: dict[str, dict] = {}
        self.atts: dict[str, dict] = {}
        self.canary = [200]  # statuses served in order; the last one repeats
        self.list_status = 0
        self.attlist_status = 0
        self.page_status: dict[str, int] = {}
        self.download_status: dict[str, int] = {}
        self.requests: list[str] = []
        for n in range(pages):
            self.add_page(str(101 + n))
        for n in range(atts):
            self.add_att(f"att{n + 1}", "101")

    def add_page(self, pid, version=1, title=None, space="9"):
        self.pages[pid] = {"title": title or f"{TITLE}_{pid}", "version": version, "space": space}

    def add_att(self, aid, page, version=1, media=PDF, size=10, status="current", title=None):
        self.atts[aid] = {"page": page, "version": version, "media": media, "size": size,
                          "status": status, "title": title or f"{aid}.pdf"}

    def client(self) -> ConfluenceClient:
        return ConfluenceClient(SITE, EMAIL, TOKEN, transport=httpx.MockTransport(self.handle), sleep=lambda s: None)

    def handle(self, req: httpx.Request) -> httpx.Response:
        path = req.url.path
        self.requests.append(path)
        if path.startswith("/wiki/api/v2/spaces"):
            status = self.canary.pop(0) if len(self.canary) > 1 else self.canary[0]
            return httpx.Response(status, json={})
        if path == "/wiki/api/v2/pages":
            if self.list_status:
                return httpx.Response(self.list_status, json={})
            return httpx.Response(200, json={"results": [
                {"id": i, "title": p["title"], "spaceId": p["space"], "version": {"number": p["version"]}}
                for i, p in self.pages.items()
            ], "_links": {}})
        if path.startswith("/wiki/api/v2/pages/"):
            pid = path.rsplit("/", 1)[1]
            if self.page_status.get(pid):
                return httpx.Response(self.page_status[pid], json={})
            p = self.pages[pid]
            return httpx.Response(200, json={
                "id": pid, "title": p["title"], "spaceId": p["space"],
                "version": {"number": p["version"], "createdAt": f"2026-03-0{p['version']}T10:00:00.000Z"},
                "body": {"storage": {"value": f"<p>{pid} v{p['version']}</p>"}},
                "_links": {"webui": f"/spaces/S/pages/{pid}"},
            })
        if path == "/wiki/api/v2/attachments":
            if self.attlist_status:
                return httpx.Response(self.attlist_status, json={})
            return httpx.Response(200, json={"results": [
                {"id": i, "pageId": a["page"], "version": {"number": a["version"]}, "mediaType": a["media"],
                 "fileSize": a["size"], "title": a["title"], "status": a["status"],
                 "_links": {"download": f"/download/attachments/{a['page']}/{i}"}}
                for i, a in self.atts.items()
            ], "_links": {}})
        if path.startswith("/wiki/download/attachments/"):
            aid = path.rsplit("/", 1)[1]
            if self.download_status.get(aid):
                return httpx.Response(self.download_status[aid], json={})
            return httpx.Response(200, content=f"bytes of {aid}".encode())
        raise AssertionError(f"unexpected request {path}")

    def downloads(self) -> list[str]:
        return [r for r in self.requests if r.startswith("/wiki/download/")]


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "9")
    monkeypatch.delenv("INGEST_ALLOW_MASS_DELETE", raising=False)


def run(fake, *argv):
    return main(list(argv), client=fake.client())


def raw(tmp_path):
    return tmp_path / "raw"


def snapshot(tmp_path):
    """Every file under raw/ with its bytes, so 'nothing was touched' is one equality."""
    return {str(p): p.read_bytes() for p in sorted(raw(tmp_path).rglob("*")) if p.is_file()}


def seeded(tmp_path, pages=11, atts=0):
    fake = Fake(pages, atts)
    assert run(fake) == 0
    return fake


def tombstones(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


# --- auth canary

@pytest.mark.parametrize("status", [401, 403, 404])
def test_canary_failure_exits_3_touches_nothing_and_never_reads_pages(tmp_path, monkeypatch, caplog, status):
    fake = seeded(tmp_path, atts=2)
    stray = raw(tmp_path) / ".stray.json.abc.tmp"
    stray.write_text("x")
    before = snapshot(tmp_path)
    fake.canary, fake.requests = [status], []
    unlinks = []
    real = pathlib.Path.unlink
    monkeypatch.setattr(pathlib.Path, "unlink", lambda self, *a, **k: (unlinks.append(self), real(self, *a, **k)))
    fake.pages.pop("101")  # would be a delete if the run got that far
    report = tmp_path / "r.json"
    assert run(fake, "full", "--report", str(report)) == 3
    assert unlinks == []
    assert snapshot(tmp_path) == before  # _state.json and every file byte-identical, stray tmp not swept
    assert fake.requests == [f"/wiki/api/v2/spaces/9"]
    assert json.loads(report.read_text())["result"] == "auth_failed"
    assert f"ingest.auth_failed status={status}" in caplog.text
    assert TOKEN not in caplog.text and TOKEN not in report.read_text()


def test_canary_uses_space_listing_when_no_space_configured(tmp_path, monkeypatch):
    monkeypatch.delenv("CONFLUENCE_SPACE_ID")
    fake = Fake(1)
    assert run(fake) == 0 and fake.requests[0] == "/wiki/api/v2/spaces"


def test_mid_run_401_aborts_and_deletes_nothing(tmp_path):
    fake = seeded(tmp_path)
    before = snapshot(tmp_path)
    fake.pages.pop("101")
    fake.add_page("102", version=2)
    fake.page_status["102"] = 401
    assert run(fake) == 3
    assert snapshot(tmp_path) == before


# --- 404 disambiguation

def test_404_with_failing_canary_aborts_nothing_deleted(tmp_path):
    fake = seeded(tmp_path)
    before = snapshot(tmp_path)
    fake.add_page("103", version=2)
    fake.page_status["103"] = 404
    fake.canary = [200, 403]  # passes at start, fails when re-checked after the 404
    assert run(fake) == 3
    assert snapshot(tmp_path) == before


def test_404_with_passing_canary_is_counted_and_the_run_continues(tmp_path):
    fake = seeded(tmp_path)
    fake.add_page("103", version=2)
    fake.page_status["103"] = 404
    fake.add_page("104", version=2)
    report = tmp_path / "r.json"
    assert run(fake, "--report", str(report)) == 0
    assert json.loads((raw(tmp_path) / "104.json").read_text())["version"] == 2  # run continued
    assert not (raw(tmp_path) / "103.json").exists()
    assert tombstones(raw(tmp_path) / "_deleted.jsonl")[0]["reason"] == "confirmed_404"
    assert json.loads(report.read_text())["counts"]["pages_gone_404"] == 1


def test_four_of_eleven_pages_404_with_passing_canary_are_confirmed_deletes_not_refused(tmp_path):
    fake = seeded(tmp_path)
    for pid in ("101", "102", "103", "104"):
        fake.add_page(pid, version=2)
        fake.page_status[pid] = 404
    report = tmp_path / "r.json"
    assert run(fake, "--report", str(report)) == 0
    tombs = tombstones(raw(tmp_path) / "_deleted.jsonl")
    assert [(t["id"], t["reason"]) for t in tombs] == [(p, "confirmed_404") for p in ("101", "102", "103", "104")]
    assert not (raw(tmp_path) / "101.json").exists() and (raw(tmp_path) / "105.json").exists()
    data = json.loads(report.read_text())
    assert data["result"] == "ok" and data["counts"]["pages_gone_404"] == 4 and data["counts"]["pages_deleted"] == 4


# --- listing failures

def test_listing_500_after_retries_deletes_nothing(tmp_path):
    fake = seeded(tmp_path, atts=1)
    before = snapshot(tmp_path)
    fake.list_status = 500
    report = tmp_path / "r.json"
    assert run(fake, "--report", str(report)) == 1
    assert snapshot(tmp_path) == before
    assert json.loads(report.read_text())["result"] == "failed"  # the finally block still reported


def test_attachment_listing_500_after_retries_fails_before_any_page_write(tmp_path):
    fake = seeded(tmp_path, atts=2)
    before = snapshot(tmp_path)
    fake.pages.pop("101")
    fake.add_page("102", version=2)  # would be fetched and written if pages were synced first
    fake.attlist_status = 500
    fake.requests.clear()
    assert run(fake) == 1
    assert snapshot(tmp_path) == before  # page _state.json byte-identical
    assert not [r for r in fake.requests if r.startswith("/wiki/api/v2/pages/")]


def test_429_after_retries_is_rate_limited_exit_1(tmp_path):
    fake = seeded(tmp_path)
    fake.list_status = 429
    report = tmp_path / "r.json"
    assert run(fake, "--report", str(report)) == 1
    assert json.loads(report.read_text())["result"] == "rate_limited"


# --- mass-delete guard

def test_four_of_eleven_pages_gone_is_refused_and_touches_nothing(tmp_path):
    fake = seeded(tmp_path, atts=2)
    before = snapshot(tmp_path)
    for pid in ("101", "102", "103", "104"):
        fake.pages.pop(pid)
    fake.add_page("105", version=2)  # a change the run would fetch if it got that far
    fake.add_att("att3", "105")      # and a new attachment it would download
    fake.requests.clear()
    report = tmp_path / "r.json"
    assert run(fake, "full", "--report", str(report)) == 1
    assert snapshot(tmp_path) == before  # _state.json, raw pages, attachments dir: byte-identical
    assert not [r for r in fake.requests if r.startswith("/wiki/api/v2/pages/") or "download" in r]
    data = json.loads(report.read_text())
    check(data, "stage_report.v1")
    assert data["result"] == "mass_delete_refused" and data["changed"] is False
    assert data["counts"]["pages_listed"] == 7 and "pages_changed" not in data["counts"]


def test_three_of_eleven_pages_gone_is_deleted(tmp_path):
    fake = seeded(tmp_path)
    for pid in ("101", "102", "103"):
        fake.pages.pop(pid)
    assert run(fake) == 0
    assert [t["id"] for t in tombstones(raw(tmp_path) / "_deleted.jsonl")] == ["101", "102", "103"]
    assert not (raw(tmp_path) / "101.json").exists()


def test_allow_mass_delete_flag_allows_the_fourth(tmp_path):
    fake = seeded(tmp_path)
    for pid in ("101", "102", "103", "104"):
        fake.pages.pop(pid)
    assert run(fake, "full", "--allow-mass-delete") == 0
    assert len(tombstones(raw(tmp_path) / "_deleted.jsonl")) == 4


def test_env_variable_does_not_override_the_guard(tmp_path, monkeypatch):
    fake = seeded(tmp_path)
    for pid in ("101", "102", "103", "104"):
        fake.pages.pop(pid)
    for name in ("INGEST_ALLOW_MASS_DELETE", "ALLOW_MASS_DELETE", "INGEST_ALLOW_DELETE"):
        monkeypatch.setenv(name, "1")
    assert run(fake) == 1
    assert (raw(tmp_path) / "101.json").exists()


def test_four_of_eleven_attachments_gone_is_refused_before_any_write(tmp_path):
    fake = seeded(tmp_path, atts=11)
    before = snapshot(tmp_path)
    for n in range(1, 5):
        fake.atts.pop(f"att{n}")
    fake.add_page("102", version=2)           # a page change that must NOT be written either
    fake.add_att("att5", "101", version=2)     # nor an attachment refetch
    fake.requests.clear()
    report = tmp_path / "r.json"
    assert run(fake, "--report", str(report)) == 1
    assert snapshot(tmp_path) == before
    assert not [r for r in fake.requests if r.startswith("/wiki/api/v2/pages/") or "download" in r]
    data = json.loads(report.read_text())
    assert data["result"] == "mass_delete_refused" and data["changed"] is False
    assert data["counts"]["attachments_listed"] == 7 and data["counts"]["pages_listed"] == 11
    assert run(fake, "full", "--allow-mass-delete") == 0
    assert not (raw(tmp_path) / "attachments" / "att1.json").exists()


def test_refused_run_removes_no_stored_attachment_via_skip_paths_either(tmp_path):
    fake = seeded(tmp_path, atts=11)
    before = snapshot(tmp_path)
    for n in range(1, 5):
        fake.atts.pop(f"att{n}")
    fake.atts["att5"]["media"] = "application/x-unsupported-thing"  # would be dropped by the loop
    fake.atts["att6"]["size"] = 26 * 1024 * 1024
    assert run(fake) == 1
    assert snapshot(tmp_path) == before


def test_page_cascade_removals_are_exempt_from_the_attachment_guard(tmp_path):
    fake = Fake(11)
    for n, pid in enumerate(("101", "102", "103", "104"), 1):
        fake.add_att(f"att{n}", pid)
    assert run(fake) == 0
    for pid in ("101", "102", "103", "104"):
        fake.add_page(pid, version=2)
        fake.page_status[pid] = 404  # four confirmed page deletes, canary passing
    assert run(fake) == 0  # not refused: 4 attachments go via unknown_page, bounded by the page side
    reasons = {t["reason"] for t in tombstones(raw(tmp_path) / "attachments" / "_deleted.jsonl")}
    assert reasons == {"unknown_page"}


@pytest.mark.parametrize("known,gone,refused", [
    (11, 3, False), (11, 4, True), (5, 3, False), (5, 4, True), (100, 20, False), (100, 21, True),
])
def test_guard_threshold_is_max_of_3_and_20_percent(known, gone, refused):
    assert bool(_guard("pages", ["x"] * gone, known, False)) is refused
    assert _guard("pages", ["x"] * gone, known, True) is None


# --- freshness and tombstones

def test_rename_with_the_same_version_is_refetched(tmp_path):
    fake = seeded(tmp_path, pages=2)
    fake.pages["101"]["title"] = "renamed page"
    fake.requests.clear()
    assert run(fake) == 0
    assert json.loads((raw(tmp_path) / "101.json").read_text())["title"] == "renamed page"
    assert "/wiki/api/v2/pages/101" in fake.requests and "/wiki/api/v2/pages/102" not in fake.requests


def test_page_moved_to_another_space_with_the_same_version_is_refetched(tmp_path):
    fake = seeded(tmp_path, pages=2)
    fake.pages["101"]["space"] = "8"
    assert run(fake) == 0
    assert json.loads((raw(tmp_path) / "101.json").read_text())["space_id"] == "8"


def test_attachment_page_change_with_same_version_rewrites_json_without_download(tmp_path):
    fake = Fake(2)
    fake.add_att("att1", "101")
    assert run(fake) == 0
    att_dir = raw(tmp_path) / "attachments"
    old = json.loads((att_dir / "att1.json").read_text())
    bin_before = (att_dir / "att1.bin").read_bytes()
    fake.atts["att1"]["page"], fake.atts["att1"]["title"] = "102", "renamed.pdf"
    fake.requests.clear()
    assert run(fake) == 0
    new = json.loads((att_dir / "att1.json").read_text())
    assert new["page_id"] == "102" and new["title"] == "renamed.pdf"
    assert new["sha256"] == old["sha256"] and new["size"] == old["size"] and new["version"] == old["version"]
    assert (att_dir / "att1.bin").read_bytes() == bin_before
    assert fake.downloads() == []
    assert tombstones(att_dir / "_deleted.jsonl") == []  # a rewrite is not a removal
    fake.requests.clear()
    run(fake)
    assert fake.downloads() == []  # and it is now steady


@pytest.mark.parametrize("reason,change", [
    ("unsupported_type", {"media": "application/x-unsupported-thing"}),
    ("too_large", {"size": 26 * 1024 * 1024}),
    ("unknown_page", {"page": "999"}),
])
def test_every_attachment_skip_path_that_removes_files_writes_a_tombstone(tmp_path, reason, change):
    fake = Fake(2)
    fake.add_att("att1", "101")
    assert run(fake) == 0
    fake.atts["att1"].update(change)
    assert run(fake) == 0
    att_dir = raw(tmp_path) / "attachments"
    assert not (att_dir / "att1.json").exists() and not (att_dir / "att1.bin").exists()
    (t,) = tombstones(att_dir / "_deleted.jsonl")
    assert t["id"] == "att1" and t["reason"] == reason and t["at"].endswith("Z")


def test_download_404_with_a_passing_canary_removes_and_writes_a_tombstone(tmp_path):
    fake = Fake(1)
    fake.add_att("att1", "101")
    run(fake)
    fake.atts["att1"]["version"] = 2
    fake.download_status["att1"] = 404
    assert run(fake) == 0
    (t,) = tombstones(raw(tmp_path) / "attachments" / "_deleted.jsonl")
    assert t["reason"] == "download_failed:404"


def test_not_current_and_vanished_attachments_get_distinct_reasons(tmp_path):
    fake = Fake(1)
    fake.add_att("att1", "101")
    fake.add_att("att2", "101")
    fake.add_att("att3", "101")  # stays, so the listing is not empty
    run(fake)
    fake.atts["att1"]["status"] = "trashed"
    fake.atts.pop("att2")
    assert run(fake) == 0
    reasons = {t["id"]: t["reason"] for t in tombstones(raw(tmp_path) / "attachments" / "_deleted.jsonl")}
    assert reasons == {"att1": "not_current", "att2": "not_in_listing"}


def test_skip_of_something_never_stored_writes_no_tombstone(tmp_path):
    fake = Fake(1)
    fake.add_att("att1", "101", media="application/x-unsupported-thing")
    assert run(fake) == 0
    assert tombstones(raw(tmp_path) / "attachments" / "_deleted.jsonl") == []


# --- download auth

def stored_att(tmp_path, atts=1):
    fake = Fake(2)
    for n in range(atts):
        fake.add_att(f"att{n + 1}", "101")
    assert run(fake) == 0
    return fake


def test_401_on_an_attachment_download_aborts_the_run(tmp_path):
    fake = stored_att(tmp_path)
    before = snapshot(tmp_path)
    fake.atts["att1"]["version"] = 2
    fake.download_status["att1"] = 401
    assert run(fake) == 3
    assert snapshot(tmp_path) == before  # stored files kept, not dropped as a "skip"


def test_403_on_a_download_with_a_failing_canary_aborts(tmp_path):
    fake = stored_att(tmp_path)
    before = snapshot(tmp_path)
    fake.atts["att1"]["version"] = 2
    fake.download_status["att1"] = 403
    fake.canary = [200, 401]  # fine at start, bad when re-checked after the 403
    assert run(fake) == 3
    assert snapshot(tmp_path) == before


def test_403_on_a_download_with_a_passing_canary_keeps_files_and_counts_it(tmp_path):
    fake = stored_att(tmp_path)
    fake.atts["att1"]["version"] = 2
    fake.download_status["att1"] = 403
    report = tmp_path / "r.json"
    assert run(fake, "--report", str(report)) == 0
    att_dir = raw(tmp_path) / "attachments"
    assert (att_dir / "att1.json").exists() and (att_dir / "att1.bin").exists()
    assert tombstones(att_dir / "_deleted.jsonl") == []
    assert json.loads(report.read_text())["counts"]["attachments_download_failed"] == 1


def test_5xx_on_a_download_keeps_stored_files_and_retries_next_run(tmp_path):
    fake = stored_att(tmp_path)
    fake.atts["att1"]["version"] = 2
    fake.download_status["att1"] = 503
    assert run(fake) == 0
    att_dir = raw(tmp_path) / "attachments"
    assert (att_dir / "att1.json").exists() and tombstones(att_dir / "_deleted.jsonl") == []
    del fake.download_status["att1"]
    assert run(fake) == 0
    assert json.loads((att_dir / "att1.json").read_text())["version"] == 2  # state still said v1, so retried


# --- sweep

def test_stray_tmp_files_are_swept_at_start(tmp_path):
    fake = seeded(tmp_path, pages=1, atts=1)
    stray = [raw(tmp_path) / ".101.json.ab12.tmp", raw(tmp_path) / "attachments" / ".att1.bin.cd34.tmp"]
    for s in stray:
        s.write_text("half")
    assert run(fake) == 0
    assert not any(s.exists() for s in stray)
    assert (raw(tmp_path) / "101.json").exists()


# --- report and exit codes

def test_report_validates_has_no_title_or_email_and_carries_edited_at(tmp_path):
    fake = Fake(2, atts=1)
    fake.add_page("102", version=3)
    report = tmp_path / "out" / "r.json"
    assert run(fake, "full", "--report", str(report)) == 0
    text = report.read_text()
    data = json.loads(text)
    check(data, "stage_report.v1")
    assert data["stage"] == "ingest" and data["mode"] == "full" and data["result"] == "ok" and data["changed"]
    assert {"page_id": "102", "version": 3, "edited_at": "2026-03-03T10:00:00.000Z"} in data["changed_pages"]
    assert data["counts"]["pages_changed"] == 2 and data["counts"]["attachments_downloaded"] == 1
    for leak in (TITLE, EMAIL, "sentinel.person", TOKEN, "att1.pdf"):
        assert leak not in text
    run(fake, "full", "--report", str(report))
    assert json.loads(report.read_text())["changed"] is False  # nothing to do the second time
    assert json.loads(report.read_text())["changed_pages"] == []


def test_report_is_written_and_valid_for_a_refused_or_auth_failed_run(tmp_path):
    fake = seeded(tmp_path)
    fake.canary = [401]
    p = tmp_path / "auth.json"
    run(fake, "--report", str(p))
    check(json.loads(p.read_text()), "stage_report.v1")


def test_bare_invocation_and_bare_flags_mean_full(tmp_path):
    fake = Fake(1)
    assert run(fake) == 0
    p = tmp_path / "r.json"
    assert run(fake, "--report", str(p)) == 0 and p.exists()
    fake.pages.clear()
    for pid in ("102", "103", "104", "105"):
        fake.add_page(pid)
    assert run(fake, "--allow-mass-delete") == 0


def test_exit_codes(tmp_path, monkeypatch, capsys):
    assert run(Fake(1)) == 0
    bad = Fake(1)
    bad.list_status = 500
    assert run(bad) == 1
    auth = Fake(1)
    auth.canary = [401]
    assert run(auth) == 3
    # bad usage of the by-id and delta modes: exit 2, and it never touches Confluence
    for argv in (["pages", "--id", "10x"], ["pages", "--space", "8"]):
        f = Fake(1)
        assert run(f, *argv) == 2 and f.requests == []
    monkeypatch.delenv("CONFLUENCE_SPACE_ID")
    f = Fake(1)
    assert run(f, "delta") == 2 and f.requests == []
    monkeypatch.setenv("CONFLUENCE_SPACE_ID", "9")
    assert "needs CONFLUENCE_SPACE_ID" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:  # usage error
        run(Fake(1), "full", "--nope")
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        run(Fake(1), "pages")  # needs --id or --space
    assert e.value.code == 2
    for k in ("CONFLUENCE_BASE_URL", "CONFLUENCE_EMAIL", "CONFLUENCE_API_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    assert main(["full"]) == 2  # config error


def test_first_run_after_upgrade_refetches_pages_and_rewrites_attachment_json_once(tmp_path):
    fake = seeded(tmp_path, pages=3, atts=2)
    for path in (raw(tmp_path) / "_state.json", raw(tmp_path) / "attachments" / "_state.json"):
        state = json.loads(path.read_text())
        for entry in state.values():
            entry.pop("title")  # state as written before U2
        path.write_text(json.dumps(state))
    fake.requests.clear()
    report = tmp_path / "r.json"
    assert run(fake, "--report", str(report)) == 0
    data = json.loads(report.read_text())
    assert data["changed"] is True and data["counts"]["pages_changed"] == 3
    assert data["counts"]["attachments_rewritten"] == 2 and fake.downloads() == []
    assert run(fake, "--report", str(report)) == 0
    assert json.loads(report.read_text())["changed"] is False


def test_sync_called_directly_is_guarded_too(tmp_path):
    from ingest.sync import MassDeleteRefused, sync

    fake = seeded(tmp_path)
    before = snapshot(tmp_path)
    for pid in ("101", "102", "103", "104"):
        fake.pages.pop(pid)
    with pytest.raises(MassDeleteRefused):
        sync(fake.client(), tmp_path, "9")
    assert snapshot(tmp_path) == before
