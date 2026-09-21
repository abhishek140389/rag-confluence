"""Confluence Cloud REST v2 client. Read-only."""
from __future__ import annotations

import time
from collections.abc import Callable, Iterator

import httpx

PAGE_LIMIT = 100
ATTEMPTS = 4
MAX_DELAY = 60.0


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

    def list_page_versions(self, space_id: str | None = None) -> Iterator[dict]:
        """Yield {id, title, spaceId, version.number, _links.webui} for every current page.
        No body: cheap, used to decide which pages changed."""
        params: dict = {"limit": PAGE_LIMIT, "status": "current"}
        if space_id:
            params["space-id"] = space_id
        url = f"{self._site}/wiki/api/v2/pages"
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

    def get_page(self, page_id: str) -> dict:
        return self._get(
            f"{self._site}/wiki/api/v2/pages/{page_id}", {"body-format": "storage"}
        )

    def page_url(self, page: dict) -> str:
        webui = page.get("_links", {}).get("webui", "")
        return f"{self._site}/wiki{webui}" if webui else ""
