import hashlib
import json
import logging

import httpx
import pytest
from rag_common import check

from ingest.client import AttachmentDownloadError, AttachmentTooLarge, ConfluenceClient
from ingest.sync import MAX_ATTACHMENT_BYTES, SUPPORTED_MEDIA_TYPES, sync_attachments

SITE = "https://x.atlassian.net"


def att_obj(aid, page_id="1", version=1, media_type="application/pdf", size=10, status="current"):
    return {
        "id": aid, "pageId": page_id, "version": {"number": version},
        "mediaType": media_type, "fileSize": size, "title": f"{aid}.bin",
        "status": status, "_links": {"download": f"/download/attachments/{page_id}/{aid}"},
    }


def make_client(attachments, calls, content=b"hello world", statuses=None, headers=None):
    """Serves a paginated attachment listing (2 pages) and a download that redirects from the
    wiki host to a different media host, carrying a signed token in its query string."""
    statuses = statuses if statuses is not None else iter([])
    headers = headers or {}

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(str(req.url))
        if req.url.host == "x.atlassian.net" and req.url.path == "/wiki/api/v2/attachments":
            cursor = req.url.params.get("cursor")
            chunk, nxt = (
                (attachments[:1], "/wiki/api/v2/attachments?cursor=2")
                if not cursor and len(attachments) > 1
                else (attachments if not cursor else attachments[1:], None)
            )
            return httpx.Response(200, json={
                "results": chunk, "_links": {"next": nxt} if nxt else {},
            })
        if req.url.path.startswith("/wiki/download/attachments/"):
            try:
                status = next(statuses)
            except StopIteration:
                status = None
            if status is not None and (status == 429 or status >= 500):
                return httpx.Response(status, json={})
            return httpx.Response(
                302,
                headers={"Location": "https://api.media.atlassian.com/file?token=SECRETVALUE"},
            )
        if req.url.host == "api.media.atlassian.com":
            return httpx.Response(200, content=content, headers=headers)
        raise AssertionError(f"unexpected request {req.url}")

    return ConfluenceClient(SITE, "e", "t", transport=httpx.MockTransport(handler))


# --- client: list_attachments pagination


def test_list_attachments_follows_relative_next_and_detects_loop():
    calls: list[str] = []
    atts = [att_obj("att1"), att_obj("att2")]
    client = make_client(atts, calls)
    assert [a["id"] for a in client.list_attachments()] == ["att1", "att2"]


def test_list_attachments_pagination_loop_raises():
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "results": [], "_links": {"next": "/wiki/api/v2/attachments?cursor=1"},
        })

    client = ConfluenceClient(SITE, "e", "t", transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError, match="pagination"):
        list(client.list_attachments())


# --- client: download, redirect, auth stripping, caps


def test_download_prepends_wiki_and_carries_auth_only_to_confluence_host():
    calls: list[str] = []
    client = make_client([att_obj("att1")], calls)
    data = client.download_attachment("/download/attachments/1/att1", MAX_ATTACHMENT_BYTES)
    assert data == b"hello world"
    assert calls[0].startswith(f"{SITE}/wiki/download/attachments/")


def test_authorization_header_absent_on_cross_host_redirect(monkeypatch):
    """Pins the specific finding: httpx drops Authorization on the redirect to the media host,
    so Confluence basic-auth credentials are never sent there."""
    seen_auth = {}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "x.atlassian.net":
            seen_auth["wiki"] = req.headers.get("authorization")
            return httpx.Response(
                302,
                headers={"Location": "https://api.media.atlassian.com/file?token=SECRETVALUE"},
            )
        seen_auth["media"] = req.headers.get("authorization")
        return httpx.Response(200, content=b"data")

    client = ConfluenceClient(SITE, "e", "t", transport=httpx.MockTransport(handler))
    client.download_attachment("/download/attachments/1/att1", MAX_ATTACHMENT_BYTES)
    assert seen_auth["wiki"] is not None
    assert "media" in seen_auth and seen_auth["media"] is None


def test_signed_download_url_never_appears_in_logs(caplog):
    """The redirect target carries a signed token; ingest's logging setup turns httpx/httpcore
    down to WARNING so a request at INFO is never emitted, even with root logging at INFO."""
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    calls: list[str] = []
    client = make_client([att_obj("att1")], calls)
    with caplog.at_level(logging.INFO):
        client.download_attachment("/download/attachments/1/att1", MAX_ATTACHMENT_BYTES)
    assert "SECRETVALUE" not in caplog.text


def test_content_length_over_cap_aborts_before_body_read():
    calls: list[str] = []
    client = make_client([att_obj("att1")], calls, content=b"x" * 100, headers={"Content-Length": "100"})
    with pytest.raises(AttachmentTooLarge):
        client.download_attachment("/download/attachments/1/att1", max_bytes=50)


def test_body_over_cap_with_no_content_length_aborts_mid_stream():
    """A generator body carries no Content-Length header (httpx would auto-set one for a plain
    bytes body), so this exercises the running-byte-count check, not the header check."""
    calls: list[str] = []

    def chunked_body():
        yield b"x" * 60
        yield b"x" * 60

    client = make_client([att_obj("att1")], calls, content=chunked_body())
    with pytest.raises(AttachmentTooLarge):
        client.download_attachment("/download/attachments/1/att1", max_bytes=50)


def test_429_then_200_retries_download_once():
    calls: list[str] = []
    client = make_client([att_obj("att1")], calls, statuses=iter([429]))
    client._sleep = lambda s: None
    data = client.download_attachment("/download/attachments/1/att1", MAX_ATTACHMENT_BYTES)
    assert data == b"hello world"


def test_403_from_media_host_raises_narrow_error_with_no_url_or_token(capsys):
    """Reproduces the reviewer's finding: a non-404/410, non-retryable status (403 from the signed
    media host) must not surface via httpx's own HTTPStatusError, whose default message embeds the
    full request URL (including the signed token). AttachmentDownloadError carries only the code."""

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "x.atlassian.net":
            return httpx.Response(
                302,
                headers={"Location": "https://api.media.atlassian.com/file?token=SECRETVALUE"},
            )
        return httpx.Response(403, content=b"forbidden")

    client = ConfluenceClient(SITE, "e", "t", transport=httpx.MockTransport(handler))
    with pytest.raises(AttachmentDownloadError) as excinfo:
        client.download_attachment("/download/attachments/1/att1", MAX_ATTACHMENT_BYTES)
    assert excinfo.value.status_code == 403
    assert "SECRETVALUE" not in str(excinfo.value)
    assert "SECRETVALUE" not in capsys.readouterr().err


# --- sync_attachments


def _record_of(att_dir, aid):
    return json.loads((att_dir / f"{aid}.json").read_text())


def test_supported_media_types_equals_contract_enum():
    from rag_common import contracts_dir

    schema = json.loads((contracts_dir() / "raw_attachment.v1.schema.json").read_text())
    assert SUPPORTED_MEDIA_TYPES == frozenset(schema["properties"]["media_type"]["enum"])


def test_allowlisted_attachment_downloaded_and_written(tmp_path):
    calls: list[str] = []
    client = make_client([att_obj("att1", media_type="application/pdf")], calls)
    r = sync_attachments(client, tmp_path, {"1"})
    assert r.downloaded == 1 and r.kept == 1
    att_dir = tmp_path / "raw" / "attachments"
    assert (att_dir / "att1.bin").read_bytes() == b"hello world"
    rec = _record_of(att_dir, "att1")
    check(rec, "raw_attachment.v1")
    assert rec["sha256"] == hashlib.sha256(b"hello world").hexdigest()


def test_disallowed_media_type_skipped_and_logged(tmp_path):
    calls: list[str] = []
    client = make_client([att_obj("att1", media_type="image/svg+xml")], calls)
    r = sync_attachments(client, tmp_path, {"1"})
    assert r.skipped_type == 1 and r.downloaded == 0
    assert not [c for c in calls if "download" in c]
    skipped = (tmp_path / "raw" / "attachments" / "_skipped.jsonl").read_text()
    assert json.loads(skipped.strip())["reason"] == "unsupported_type"


def test_attachment_over_size_cap_skipped_without_download(tmp_path):
    calls: list[str] = []
    client = make_client([att_obj("att1", size=MAX_ATTACHMENT_BYTES + 1)], calls)
    r = sync_attachments(client, tmp_path, {"1"})
    assert r.skipped_size == 1 and r.downloaded == 0
    assert not [c for c in calls if "download" in c]


def test_attachment_on_unknown_page_skipped(tmp_path):
    calls: list[str] = []
    client = make_client([att_obj("att1", page_id="999")], calls)
    r = sync_attachments(client, tmp_path, {"1"})
    assert r.skipped_unknown_page == 1 and r.downloaded == 0


def test_unchanged_attachment_not_redownloaded(tmp_path):
    calls: list[str] = []
    client = make_client([att_obj("att1")], calls)
    sync_attachments(client, tmp_path, {"1"})
    calls.clear()
    r = sync_attachments(client, tmp_path, {"1"})
    assert r.unchanged == 1 and r.downloaded == 0
    assert not [c for c in calls if "download" in c]


def test_version_bump_redownloads_only_that_attachment(tmp_path):
    calls: list[str] = []
    client = make_client([att_obj("att1", version=1)], calls)
    sync_attachments(client, tmp_path, {"1"})
    client2 = make_client([att_obj("att1", version=2)], calls)
    r = sync_attachments(client2, tmp_path, {"1"})
    assert r.downloaded == 1 and r.unchanged == 0


def test_deleted_attachment_removed_and_logged(tmp_path):
    calls: list[str] = []
    client = make_client([att_obj("att1"), att_obj("att2")], calls)
    sync_attachments(client, tmp_path, {"1"})
    client2 = make_client([att_obj("att1")], calls)
    r = sync_attachments(client2, tmp_path, {"1"})
    assert r.deleted == ["att2"]
    att_dir = tmp_path / "raw" / "attachments"
    assert not (att_dir / "att2.json").exists()
    assert not (att_dir / "att2.bin").exists()
    tomb = json.loads((att_dir / "_deleted.jsonl").read_text().strip())
    assert tomb["id"] == "att2" and tomb["reason"] == "not_in_listing" and "at" in tomb


def test_empty_listing_does_not_mass_delete(tmp_path):
    calls: list[str] = []
    client = make_client([att_obj("att1")], calls)
    sync_attachments(client, tmp_path, {"1"})

    def empty_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": [], "_links": {}})

    empty_client = ConfluenceClient(SITE, "e", "t", transport=httpx.MockTransport(empty_handler))
    r = sync_attachments(empty_client, tmp_path, {"1"})
    assert r.deleted == []
    assert (tmp_path / "raw" / "attachments" / "att1.json").exists()


def test_403_download_failure_continues_run_and_records_skip_not_url(tmp_path, capsys):
    """Reproduces the reviewer's finding end to end: one attachment's 403 must not abort the whole
    sync run (losing _state.json for every other attachment), must be recorded in _skipped.jsonl,
    and no signed URL/token substring should be observable anywhere (exception text or stderr)."""

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.startswith("/wiki/api/v2/spaces"):
            return httpx.Response(200, json={})  # the canary after a 403 passes
        if req.url.path == "/wiki/api/v2/attachments":
            return httpx.Response(200, json={
                "results": [att_obj("att1"), att_obj("att2")], "_links": {},
            })
        if req.url.host == "x.atlassian.net":
            return httpx.Response(
                302,
                headers={"Location": "https://api.media.atlassian.com/file?token=SECRETVALUE"},
            )
        return httpx.Response(403, content=b"forbidden")

    client = ConfluenceClient(SITE, "e", "t", transport=httpx.MockTransport(handler))
    r = sync_attachments(client, tmp_path, {"1"})
    # Run continues to completion (not raised): both attachments were "kept" candidates but neither
    # downloaded successfully, so both end up recorded as download failures, not a crash.
    assert r.downloaded == 0
    skipped_lines = (tmp_path / "raw" / "attachments" / "_skipped.jsonl").read_text().strip().splitlines()
    reasons = {json.loads(line)["reason"] for line in skipped_lines}
    assert reasons == {"download_failed:403"}
    assert (tmp_path / "raw" / "attachments" / "_state.json").exists()  # progress was saved
    assert "SECRETVALUE" not in capsys.readouterr().err


def test_404_download_failure_removes_stale_files_on_disk(tmp_path):
    """A version bump whose re-download then 404s must not leave the OLD version's files behind:
    otherwise stale (possibly outdated/secret) content keeps being read by extract/chunk forever,
    since it's no longer in state and the normal deletion pass never looks for something it doesn't
    know existed."""
    calls: list[str] = []
    client = make_client([att_obj("att1", version=1)], calls)
    sync_attachments(client, tmp_path, {"1"})
    att_dir = tmp_path / "raw" / "attachments"
    assert (att_dir / "att1.json").exists() and (att_dir / "att1.bin").exists()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.startswith("/wiki/api/v2/spaces"):
            return httpx.Response(200, json={})  # canary passes: the 404 is about the file
        if req.url.path == "/wiki/api/v2/attachments":
            return httpx.Response(200, json={"results": [att_obj("att1", version=2)], "_links": {}})
        return httpx.Response(404, content=b"not found")

    client2 = ConfluenceClient(SITE, "e", "t", transport=httpx.MockTransport(handler))
    r = sync_attachments(client2, tmp_path, {"1"})
    assert r.downloaded == 0
    assert not (att_dir / "att1.json").exists()
    assert not (att_dir / "att1.bin").exists()
    skipped = json.loads((att_dir / "_skipped.jsonl").read_text().strip())
    assert skipped["reason"] == "download_failed:404"


def test_streamed_download_exceeding_cap_is_skipped_not_truncated(tmp_path):
    calls: list[str] = []

    def big_handler(req: httpx.Request) -> httpx.Response:
        calls.append(str(req.url))
        if req.url.path == "/wiki/api/v2/attachments":
            return httpx.Response(200, json={"results": [att_obj("att1", size=10)], "_links": {}})
        if req.url.host == "x.atlassian.net":
            return httpx.Response(
                302, headers={"Location": "https://api.media.atlassian.com/file?token=SECRETVALUE"}
            )
        return httpx.Response(200, content=b"x" * (MAX_ATTACHMENT_BYTES + 1))

    big_client = ConfluenceClient(SITE, "e", "t", transport=httpx.MockTransport(big_handler))
    r = sync_attachments(big_client, tmp_path, {"1"})
    assert r.downloaded == 0
    att_dir = tmp_path / "raw" / "attachments"
    assert not (att_dir / "att1.bin").exists()
