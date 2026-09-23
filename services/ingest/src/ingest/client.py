"""Confluence Cloud REST v2 client. Read-only."""
from __future__ import annotations

import time
from collections.abc import Callable, Iterator

import httpx

PAGE_LIMIT = 100
ATTEMPTS = 4
MAX_DELAY = 60.0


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


class ConfluenceClient:
    def __init__(
        self,
        base_url: str,
        email: str,
        api_token: str,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._site = base_url.rstrip("/")
        self._sleep = sleep
        self._http = httpx.Client(
            auth=(email, api_token),
            transport=transport,
            timeout=30,
            headers={"Accept": "application/json"},
        )

    def close(self) -> None:
        self._http.close()

    @staticmethod
    def _delay(resp: httpx.Response, attempt: int) -> float:
        """Retry-After seconds if numeric, else exponential backoff (the header may be an HTTP-date)."""
        try:
            delay = float(resp.headers["Retry-After"])
        except (KeyError, ValueError):
            delay = 2.0**attempt
        return max(0.0, min(delay, MAX_DELAY))

    def _get(self, url: str, params: dict | None = None) -> dict:
        for attempt in range(ATTEMPTS):
            resp = self._http.get(url, params=params)
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt < ATTEMPTS - 1:
                    self._sleep(self._delay(resp, attempt))
                continue
            resp.raise_for_status()
            return resp.json()
        resp.raise_for_status()
        raise RuntimeError("unreachable")

    def _paginate(self, url: str, params: dict | None) -> Iterator[dict]:
        """Yield every result across a `_links.next`-cursor pagination, following relative or
        absolute links, with loop detection. Shared by pages and attachments."""
        visited = {url}
        while url:
            data = self._get(url, params)
            yield from data["results"]
            nxt = data.get("_links", {}).get("next")
            url = str(httpx.URL(url).join(nxt)) if nxt else ""  # next may be relative or absolute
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
