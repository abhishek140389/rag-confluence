import json

import httpx

from ingest.client import ConfluenceClient
from ingest.sync import sync

SITE = "https://x.atlassian.net"


def make_client(pages: dict[str, int], calls: list[str]):
    """pages: id -> version. Serves 2 list pages to exercise cursor pagination."""
    ids = list(pages)

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path + ("?" + req.url.query.decode() if req.url.query else ""))
        if req.url.path == "/wiki/api/v2/pages":
            cursor = req.url.params.get("cursor")
            chunk, nxt = (ids[:1], "/wiki/api/v2/pages?cursor=2") if not cursor else (ids[1:], None)
            body = {
                "results": [
                    {"id": i, "title": f"T{i}", "spaceId": "9", "version": {"number": pages[i]}}
                    for i in chunk
                ],
                "_links": {"next": nxt} if nxt else {},
            }
            return httpx.Response(200, json=body)
        pid = req.url.path.rsplit("/", 1)[1]
        return httpx.Response(200, json={
            "id": pid, "title": f"T{pid}", "spaceId": "9",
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
    assert json.loads((tmp_path / "raw" / "_deleted.jsonl").read_text().strip()) == {"id": "2"}


def test_missing_raw_file_forces_refetch_even_if_state_matches(tmp_path):
    sync(make_client({"1": 1, "2": 1}, []), tmp_path)
    (tmp_path / "raw" / "1.json").unlink()
    r = sync(make_client({"1": 1, "2": 1}, []), tmp_path)
    assert r.changed == ["1"]


def test_loader_yields_langchain_documents_only_for_stale_pages():
    from ingest.sync import ChangedPagesLoader

    loader = ChangedPagesLoader(make_client({"1": 1, "2": 5}, []), lambda pid, v: pid == "1")
    docs = list(loader.lazy_load())
    assert [d.metadata["id"] for d in docs] == ["2"]
    assert docs[0].page_content == "<p>body 2 v5</p>"
    assert docs[0].metadata["version"] == 5 and docs[0].metadata["space_id"] == "9"
    assert loader.seen == {"1", "2"} and loader.unchanged == 1
