"""Confluence Cloud REST v2 client. Read-only."""
from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

log = logging.getLogger("ingest")
PAGE_LIMIT = 100
DELTA_LIMIT = 250
ATTEMPTS = 4
MAX_DELAY = 60.0


class AuthFailed(Exception):
    """401, 403 (or a 404 on the canary space): the token or its access is bad. Carries only the
    status code. A run that sees this aborts and deletes nothing."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"auth failed: {status_code}")


class OffSiteLink(Exception):
    """A pagination link led away from the configured site (other host, scheme or port). Never followed:
    the Basic auth header must not leave the site. Carries no URL."""


class NotFound(Exception):
    """404 on a page or listing call. Never proof of deletion by itself: the caller re-runs the
    canary, and only a passing canary makes it evidence."""


class AttachmentTooLarge(Exception):
    """Raised when a download exceeds the caller's max_bytes, whether via Content-Length or
    mid-stream (a lying header is never trusted, only the bytes actually received are)."""


class AttachmentDownloadError(Exception):
    """A non-2xx response from the download URL (after retries, for 429/5xx). Carries only the
    status code, never httpx's own exception message: HTTPStatusError's default __str__ embeds the
    full request URL, including the signed download token, and that would otherwise reach stderr
    or a log via any uncaught traceback."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"attachment download failed: {status_code}")


def parse_ts(value: object) -> datetime | None:
    """A Confluence timestamp as an aware UTC datetime, whatever offset it is written in. None if it is
    not a timestamp: the caller then neither stops early on it nor lets it move a cursor."""
    if not isinstance(value, str):
        return None
    try:
        when = datetime.fromisoformat(value)
    except ValueError:
        return None
    try:
        return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
    except OverflowError:  # year 9999 with a negative offset
        return None


class ConfluenceClient:
    def __init__(
        self,
        base_url: str,
        email: str,
        api_token: str,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[float], float] = lambda delay: random.uniform(0.0, 0.1 * delay),
    ) -> None:
        self._site = base_url.rstrip("/")
        self._origin = httpx.URL(self._site)
        self._sleep = sleep
        self._jitter = jitter  # extra wait for a delay; injectable so tests are deterministic
        self._http = httpx.Client(
            auth=(email, api_token),
            transport=transport,
            timeout=30,
            headers={"Accept": "application/json"},
        )

    def close(self) -> None:
        self._http.close()

    def _delay(self, resp: httpx.Response, attempt: int) -> float:
        """Retry-After (seconds or an HTTP-date) if usable, else exponential backoff; up to 10%
        jitter so parallel clients do not retry in step; capped at MAX_DELAY after the jitter."""
        raw = resp.headers.get("Retry-After")
        delay = 2.0**attempt
        if raw is not None:
            try:
                delay = float(raw)
            except ValueError:
                try:
                    when = parsedate_to_datetime(raw)
                    if when.tzinfo is None:
                        when = when.replace(tzinfo=timezone.utc)
                    delay = (when - datetime.now(timezone.utc)).total_seconds()
                except (TypeError, ValueError):
                    pass
        delay = max(0.0, delay)
        return min(delay + self._jitter(delay), MAX_DELAY)

    def _request(self, url: str, params: dict | None = None) -> httpx.Response:
        """GET with retries on 429 and 5xx; returns the last response, whatever its status."""
        for attempt in range(ATTEMPTS):
            resp = self._http.get(url, params=params)
            if (resp.status_code == 429 or resp.status_code >= 500) and attempt < ATTEMPTS - 1:
                self._sleep(self._delay(resp, attempt))
                continue
            return resp
        raise RuntimeError("unreachable")

    def _get(self, url: str, params: dict | None = None) -> dict:
        resp = self._request(url, params)
        if resp.status_code in (401, 403):
            raise AuthFailed(resp.status_code)
        if resp.status_code == 404:
            raise NotFound(url)
        resp.raise_for_status()
        return resp.json()

    def canary(self, space_id: str | None = None) -> None:
        """Cheap authenticated read that must succeed before ingest trusts anything else it sees.
        GET the configured space (or, with no space configured, a one-item space listing). 401, 403
        and 404 raise AuthFailed; 429 and 5xx that survive the retries raise HTTPStatusError."""
        url = f"{self._site}/wiki/api/v2/spaces" + (f"/{space_id}" if space_id else "")
        resp = self._request(url, None if space_id else {"limit": 1})
        if resp.status_code in (401, 403, 404):
            raise AuthFailed(resp.status_code)
        resp.raise_for_status()

    def _paginate(self, url: str, params: dict | None) -> Iterator[dict]:
        """Yield every result across a `_links.next`-cursor pagination, following relative or
        absolute links, with loop detection. Shared by pages and attachments."""
        for results in self._pages(url, params):
            yield from results

    def _pages(self, url: str, params: dict | None) -> Iterator[list[dict]]:
        """One list of results per fetched page. The next page is requested only when the caller asks for it."""
        visited = {url}
        while url:
            data = self._get(url, params)
            yield data["results"]
            nxt = data.get("_links", {}).get("next")
            if nxt and nxt.startswith("/rest/"):
                nxt = "/wiki" + nxt  # v1 links omit the /wiki context path; without it the next call 404s
            url = str(httpx.URL(url).join(nxt)) if nxt else ""  # next may be relative or absolute
            if url:
                target = httpx.URL(url)
                if (target.scheme, target.host, target.port) != ("https", self._origin.host, self._origin.port):
                    raise OffSiteLink()  # absolute or protocol-relative link to elsewhere: stop before any request
            if url in visited:
                raise RuntimeError(f"pagination loop at {url}")
            visited.add(url)
            params = None  # the next link already carries the query

    def list_page_versions(self, space_id: str | None = None) -> Iterator[dict]:
        """Yield {id, title, spaceId, version.number, _links.webui} for every current page.
        No body: cheap, used to decide which pages changed."""
        params: dict = {"limit": PAGE_LIMIT, "status": "current"}
        if space_id:
            params["space-id"] = space_id
        url = f"{self._site}/wiki/api/v2/pages"
        yield from self._paginate(url, params)

    def get_page(self, page_id: str) -> dict:
        return self._get(
            f"{self._site}/wiki/api/v2/pages/{page_id}", {"body-format": "storage"}
        )

    def page_url(self, page: dict) -> str:
        webui = page.get("_links", {}).get("webui", "")
        return f"{self._site}/wiki{webui}" if webui else ""

    def list_attachments(self) -> Iterator[dict]:
        """Yield {id, pageId, version.number, mediaType, fileSize, title, status, _links.download}
        for every attachment in the account (not space-filtered; the listing endpoint has no
        space-id parameter confirmed working). Same pagination as list_page_versions."""
        params: dict = {"limit": PAGE_LIMIT}
        url = f"{self._site}/wiki/api/v2/attachments"
        yield from self._paginate(url, params)

    def _modified(self, url: str, params: dict, cutoff: datetime | None) -> Iterator[dict]:
        """A newest-first listing (by version.createdAt) down to `cutoff`. Every item of a fetched page that is
        not older than the cutoff is yielded (an unparseable stamp counts as not older), whatever its position:
        the sort is not trusted inside a page. The next page is requested only if this page held something
        not older, so an all-old page ends the walk. Items out of order are counted in `ingest.delta_unsorted`."""
        prev, unsorted = None, 0
        try:
            for results in self._pages(url, params):
                old = 0
                for item in results:
                    when = parse_ts((item.get("version") or {}).get("createdAt"))
                    if when and prev and when > prev:
                        unsorted += 1
                    prev = when or prev
                    if cutoff and when and when < cutoff:
                        old += 1
                        continue
                    yield item
                if cutoff and results and old == len(results):
                    return
        finally:
            if unsorted:
                log.warning("ingest.delta_unsorted count=%d", unsorted)

    def list_pages_modified(self, space_id: str, cutoff: datetime | None) -> Iterator[dict]:
        """Current pages of the space, newest edit first, down to `cutoff`. No body."""
        params = {"space-id": space_id, "status": "current", "sort": "-modified-date", "limit": DELTA_LIMIT}
        yield from self._modified(f"{self._site}/wiki/api/v2/pages", params, cutoff)

    def list_attachments_modified(self, cutoff: datetime | None) -> Iterator[dict]:
        """Site-wide attachments (same scoping as list_attachments), newest edit first, down to `cutoff`."""
        params = {"sort": "-modified-date", "limit": DELTA_LIMIT}
        yield from self._modified(f"{self._site}/wiki/api/v2/attachments", params, cutoff)

    def get_attachment(self, attachment_id: str) -> dict:
        """One attachment by id (evidence before an attachment is removed for missing from a page listing)."""
        return self._get(f"{self._site}/wiki/api/v2/attachments/{attachment_id}")

    def list_page_attachments(self, page_id: str) -> Iterator[dict]:
        """Every attachment of one page: a complete listing, so what it lacks is gone from that page."""
        yield from self._paginate(f"{self._site}/wiki/api/v2/pages/{page_id}/attachments", {"limit": DELTA_LIMIT})

    # --- permission sync (v1 for restrictions, which have no v2 equivalent; v2 for spaces)

    def get_space(self, space_id: str) -> dict:
        """{id, key, type, ...}. The caller keeps only key and type."""
        return self._get(f"{self._site}/wiki/api/v2/spaces/{space_id}")

    def space_permissions(self, space_id: str) -> Iterator[dict]:
        """Yield every {principal: {type, id}, operation: {key, targetType}} assignment of the space."""
        yield from self._paginate(f"{self._site}/wiki/api/v2/spaces/{space_id}/permissions", {"limit": 250})

    def list_content_acl(self, space_key: str) -> Iterator[dict]:
        """Bulk CQL listing of the space's pages with read restrictions, ancestors and version in one
        call per 100 pages; `space` lets the caller reject an item from another space (reads the database, not the search index, for the expanded fields). CQL
        never returns drafts, and no status is requested."""
        quoted = space_key.replace("\\", "\\\\").replace('"', '\\"')
        params = {
            "cql": f'space="{quoted}" and type=page',
            "expand": "restrictions.read.restrictions.user,restrictions.read.restrictions.group,ancestors,version,space",
            "limit": PAGE_LIMIT,
        }
        yield from self._paginate(f"{self._site}/wiki/rest/api/content/search", params)

    def get_content(self, page_id: str) -> dict:
        """Per-page fallback: status, version, ancestors and the space key of one page."""
        return self._get(
            f"{self._site}/wiki/rest/api/content/{page_id}", {"expand": "ancestors,version,space"}
        )

    def get_ancestors_v2(self, page_id: str) -> list[dict]:
        """v2 ancestor chain of one page ({id, type}, folders included). Used only to cross-check the v1
        chain; a payload without a `results` list raises ValueError."""
        out: list[dict] = []
        try:
            for results in self._pages(f"{self._site}/wiki/api/v2/pages/{page_id}/ancestors", {"limit": 250}):
                if not isinstance(results, list):
                    raise ValueError("ancestors results is not a list")
                out.extend(results)
        except (KeyError, TypeError, AttributeError):
            raise ValueError("malformed ancestors payload") from None
        return out

    def get_restrictions(self, page_id: str) -> dict:
        """Per-page fallback: `results[]` with one entry per operation (read, update)."""
        return self._get(
            f"{self._site}/wiki/rest/api/content/{page_id}/restriction",
            {"expand": "restrictions.user,restrictions.group"},
        )

    def group_members(self, group_id: str) -> Iterator[dict]:
        """Yield the users of one group. Membership is flat on Cloud (no nested groups)."""
        yield from self._paginate(
            f"{self._site}/wiki/rest/api/group/member", {"groupId": group_id, "limit": 200}
        )

    def download_attachment(self, download_link: str, max_bytes: int) -> bytes:
        """GET the attachment's binary content via its `_links.download` path, prefixed with
        `/wiki` (the bare path 404s, confirmed live). Uses follow_redirects for this call only:
        the download always 302s to a signed, time-limited URL on a different host
        (api.media.atlassian.com), and httpx drops the Authorization header on that cross-host
        redirect by default, so the Confluence credentials are never sent there; the page-fetching
        calls keep the client's normal no-redirect default since they never need one.
        Streamed and capped at max_bytes even if Content-Length lies (or is absent): a self-reported
        size is never trusted, same discipline as the zip-bomb cap in extract."""
        url = f"{self._site}/wiki{download_link}"
        for attempt in range(ATTEMPTS):
            with self._http.stream("GET", url, follow_redirects=True) as resp:
                if resp.status_code == 429 or resp.status_code >= 500:
                    if attempt < ATTEMPTS - 1:
                        resp.read()  # drain before retrying so the connection can be reused
                        self._sleep(self._delay(resp, attempt))
                        continue
                    raise AttachmentDownloadError(resp.status_code) from None
                if resp.status_code == 401:
                    raise AuthFailed(401) from None  # bad credentials: abort the run, not a skip
                if resp.status_code >= 400:
                    # Never resp.raise_for_status() here: its default HTTPStatusError message
                    # embeds the full request URL, which carries the signed download token.
                    raise AttachmentDownloadError(resp.status_code) from None
                declared = resp.headers.get("Content-Length")
                if declared is not None and int(declared) > max_bytes:
                    raise AttachmentTooLarge(f"Content-Length {declared} exceeds {max_bytes}")
                chunks = bytearray()
                for piece in resp.iter_bytes():
                    chunks.extend(piece)
                    if len(chunks) > max_bytes:
                        raise AttachmentTooLarge(f"body exceeded {max_bytes} bytes while streaming")
                return bytes(chunks)
        raise RuntimeError("unreachable")
