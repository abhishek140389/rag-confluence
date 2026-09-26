import json

import httpx
import pytest

from ingest.client import ConfluenceClient
from ingest.sync import sync

SITE = "https://x.atlassian.net"


def make_client(pages: dict[str, int], calls: list[str], spaces: dict[str, str] | None = None):
    """pages: id -> version, spaces: id -> space id (default "9").
    Serves 2 list pages to exercise cursor pagination and honours the space-id filter."""
    spaces = spaces or {}

    def space_of(i):
        return spaces.get(i, "9")

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path + ("?" + req.url.query.decode() if req.url.query else ""))
        if req.url.path == "/wiki/api/v2/pages":
            sid = req.url.params.get("space-id")
            ids = [i for i in pages if not sid or space_of(i) == sid]
            cursor = req.url.params.get("cursor")
            nxt_q = "cursor=2" + (f"&space-id={sid}" if sid else "")
            chunk, nxt = (ids[:1], f"/wiki/api/v2/pages?{nxt_q}") if not cursor else (ids[1:], None)
            body = {
                "results": [
                    {"id": i, "title": f"T{i}", "spaceId": space_of(i), "version": {"number": pages[i]}}
                    for i in chunk
                ],
                "_links": {"next": nxt} if nxt else {},
            }
            return httpx.Response(200, json=body)
        pid = req.url.path.rsplit("/", 1)[1]
        return httpx.Response(200, json={
            "id": pid, "title": f"T{pid}", "spaceId": space_of(pid),
            "version": {"number": pages[pid]},
            "body": {"storage": {"value": f"<p>body {pid} v{pages[pid]}</p>"}},
            "_links": {"webui": f"/spaces/S/pages/{pid}"},
        })

    return ConfluenceClient(SITE, "e", "t", transport=httpx.MockTransport(handler))


def test_first_sync_fetches_all_and_writes_contract_valid_files(tmp_path):
    calls: list[str] = []
    r = sync(make_client({"1": 1, "2": 1}, calls), tmp_path)
    assert sorted(r.changed) == ["1", "2"] and r.unchanged == 0
    rec = json.loads((tmp_path / "raw" / "1.json").read_text())
    assert rec["url"] == f"{SITE}/wiki/spaces/S/pages/1"
    assert rec["body_storage"] == "<p>body 1 v1</p>"


def test_second_sync_fetches_only_changed_versions(tmp_path):
    sync(make_client({"1": 1, "2": 1}, []), tmp_path)
    calls: list[str] = []
    r = sync(make_client({"1": 1, "2": 2}, calls), tmp_path)
    assert r.changed == ["2"] and r.unchanged == 1
    assert [c for c in calls if c.endswith("/pages/1")] == []  # body of page 1 never refetched


def test_deleted_page_removed_and_logged(tmp_path):
    sync(make_client({"1": 1, "2": 1}, []), tmp_path)
    r = sync(make_client({"1": 1}, []), tmp_path)
    # id "2" missing from listing
    assert r.deleted == ["2"]
    assert not (tmp_path / "raw" / "2.json").exists()
    tomb = json.loads((tmp_path / "raw" / "_deleted.jsonl").read_text().strip())
    assert tomb["id"] == "2" and tomb["reason"] == "not_in_listing" and tomb["at"].endswith("Z")


def test_missing_raw_file_forces_refetch_even_if_state_matches(tmp_path):
    sync(make_client({"1": 1, "2": 1}, []), tmp_path)
    (tmp_path / "raw" / "1.json").unlink()
    r = sync(make_client({"1": 1, "2": 1}, []), tmp_path)
    assert r.changed == ["1"]


def test_loader_yields_langchain_documents_only_for_stale_pages():
    from ingest.sync import ChangedPagesLoader

    loader = ChangedPagesLoader(make_client({"1": 1, "2": 5}, []), lambda meta: meta["id"] == "1")
    docs = list(loader.lazy_load())
    assert [d.metadata["id"] for d in docs] == ["2"]
    assert docs[0].page_content == "<p>body 2 v5</p>"
    assert docs[0].metadata["version"] == 5 and docs[0].metadata["space_id"] == "9"
    assert loader.seen == {"1", "2"} and loader.unchanged == 1


def test_space_filtered_sync_does_not_delete_pages_from_other_spaces(tmp_path):
    spaces = {"1": "A", "2": "B"}
    sync(make_client({"1": 1, "2": 1}, [], spaces), tmp_path)
    r = sync(make_client({"1": 1, "2": 1}, [], spaces), tmp_path, space_id="A")
    assert r.deleted == []
    assert (tmp_path / "raw" / "2.json").exists()


def test_space_filtered_sync_still_deletes_pages_removed_from_its_own_space(tmp_path):
    sync(make_client({"1": 1, "2": 1, "3": 1}, [], {"1": "A", "2": "A", "3": "B"}), tmp_path)
    r = sync(make_client({"1": 1, "3": 1}, [], {"1": "A", "3": "B"}), tmp_path, space_id="A")
    assert r.deleted == ["2"]
    assert (tmp_path / "raw" / "3.json").exists()


def test_empty_listing_never_deletes_anything(tmp_path):
    sync(make_client({"1": 1}, []), tmp_path)
    r = sync(make_client({}, []), tmp_path)
    assert r.deleted == []
    assert (tmp_path / "raw" / "1.json").exists()


def test_old_format_state_is_refetched_not_crashed(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "1.json").write_text("{}")
    (tmp_path / "raw" / "_state.json").write_text('{"1": 1}')  # pre-space-scope format
    assert sync(make_client({"1": 1}, []), tmp_path).changed == ["1"]


# --- client: retries and pagination

def flaky(statuses, retry_after=None, sleeps=None, jitter=lambda d: 0.0):
    it = iter(statuses)

    def handler(req):
        s = next(it)
        headers = {"Retry-After": retry_after} if retry_after and s == 429 else {}
        return httpx.Response(s, json={"results": [], "_links": {}}, headers=headers)

    return ConfluenceClient(SITE, "e", "t", transport=httpx.MockTransport(handler),
                            sleep=sleeps.append, jitter=jitter)


def http_date(seconds_from_now: float) -> str:
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime

    return format_datetime(datetime.now(timezone.utc) + timedelta(seconds=seconds_from_now), usegmt=True)


def test_429_with_http_date_retry_after_is_honoured():
    sleeps: list[float] = []
    client = flaky([429, 200], http_date(30), sleeps)
    assert list(client.list_page_versions()) == []
    assert len(sleeps) == 1 and 27 <= sleeps[0] <= 30  # the date, not the 2 s backoff


def test_http_date_retry_after_is_capped_and_a_past_date_means_no_wait():
    far, past = [], []
    list(flaky([429, 200], http_date(3600), far).list_page_versions())
    list(flaky([429, 200], http_date(-3600), past).list_page_versions())
    assert far == [60.0] and past == [0.0]


def test_garbage_retry_after_falls_back_to_backoff():
    sleeps: list[float] = []
    list(flaky([429, 200], "soon", sleeps).list_page_versions())
    assert sleeps == [1.0]


@pytest.mark.parametrize("header,expected", [("5", 5.0), ("9999", 60.0)])
def test_numeric_retry_after_is_honoured_and_capped(header, expected):
    sleeps: list[float] = []
    list(flaky([429, 200], header, sleeps).list_page_versions())
    assert sleeps == [expected]


def test_jitter_is_added_to_the_wait_and_the_cap_still_holds():
    ten, sixty = [], []
    list(flaky([429, 429, 200], "10", ten, jitter=lambda d: d * 0.1).list_page_versions())
    list(flaky([429, 200], "60", sixty, jitter=lambda d: d * 0.1).list_page_versions())
    assert ten == [11.0, 11.0] and sixty == [60.0]  # 60 + 10% is capped back to 60


def test_persistent_5xx_raises_and_does_not_sleep_after_the_last_attempt():
    sleeps: list[float] = []
    with pytest.raises(httpx.HTTPStatusError):
        list(flaky([500, 500, 500, 500], None, sleeps).list_page_versions())
    assert len(sleeps) == 3


def paged_client(next_links):
    """Call i returns one page and next_links[i] as its next link (none past the end)."""
    calls, urls = {"n": 0}, []

    def handler(req):
        urls.append(str(req.url))
        i, calls["n"] = calls["n"], calls["n"] + 1
        nxt = next_links[i] if i < len(next_links) else None
        return httpx.Response(200, json={
            "results": [{"id": str(i + 1), "title": "t", "spaceId": "9", "version": {"number": 1}}],
            "_links": {"next": nxt} if nxt else {},
        })

    return ConfluenceClient(SITE, "e", "t", transport=httpx.MockTransport(handler)), urls


def test_absolute_next_link_is_followed():
    client, urls = paged_client([f"{SITE}/wiki/api/v2/pages?cursor=2", None])
    assert [m["id"] for m in client.list_page_versions()] == ["1", "2"]
    assert urls == [f"{SITE}/wiki/api/v2/pages?limit=100&status=current", f"{SITE}/wiki/api/v2/pages?cursor=2"]


def test_relative_next_link_is_followed():
    client, urls = paged_client(["/wiki/api/v2/pages?cursor=2", None])
    assert [m["id"] for m in client.list_page_versions()] == ["1", "2"]
    assert urls[1] == f"{SITE}/wiki/api/v2/pages?cursor=2"


def test_repeating_next_link_raises_instead_of_looping_forever():
    client, _ = paged_client(["/wiki/api/v2/pages?cursor=1"] * 5)
    with pytest.raises(RuntimeError, match="pagination"):
        list(client.list_page_versions())
