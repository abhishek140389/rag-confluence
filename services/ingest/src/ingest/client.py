"""Confluence Cloud REST v2 client. Read-only."""
from __future__ import annotations

from collections.abc import Iterator

import httpx

PAGE_LIMIT = 100


class ConfluenceClient:
    def __init__(
        self,
        base_url: str,
        email: str,
        api_token: str,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._site = base_url.rstrip("/")
        self._http = httpx.Client(
            auth=(email, api_token),
            transport=transport,
            timeout=30,
            headers={"Accept": "application/json"},
        )

    def close(self) -> None:
        self._http.close()

    def _get(self, url: str, params: dict | None = None) -> dict:
        for attempt in range(4):
            resp = self._http.get(url, params=params)
            if resp.status_code == 429 or resp.status_code >= 500:
                # honour Retry-After, else exponential backoff; no sleep in tests (transport mocks return 200)
                import time

                time.sleep(float(resp.headers.get("Retry-After", 2**attempt)))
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
        while url:
            data = self._get(url, params)
            yield from data["results"]
            nxt = data.get("_links", {}).get("next")
            url = f"{self._site}{nxt}" if nxt else ""
            params = None  # the next link already carries the query

    def get_page(self, page_id: str) -> dict:
        return self._get(
            f"{self._site}/wiki/api/v2/pages/{page_id}", {"body-format": "storage"}
        )

    def page_url(self, page: dict) -> str:
        webui = page.get("_links", {}).get("webui", "")
        return f"{self._site}/wiki{webui}" if webui else ""
