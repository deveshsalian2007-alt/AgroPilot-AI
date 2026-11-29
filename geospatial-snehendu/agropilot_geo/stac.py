"""Minimal STAC API client and Planetary Computer URL signing (no credentials)."""

from __future__ import annotations

import logging
import threading
import time
from datetime import date
from typing import Any, Optional

import requests

from .errors import DataSourceError

log = logging.getLogger("agropilot_geo")

USER_AGENT = "AgroPilot-AI-geospatial/0.1 (+https://github.com/deveshsalian2007-alt/AgroPilot-AI)"


class StacClient:
    """POST /search with pagination. Works with Earth Search and Planetary Computer."""

    def __init__(self, url: str, timeout: float = 30.0, session: Optional[requests.Session] = None):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", USER_AGENT)

    def search(
        self,
        collection: str,
        intersects: dict[str, Any],
        start: date,
        end: date,
        limit: int = 100,
        max_items: int = 500,
    ) -> list[dict[str, Any]]:
        body: Optional[dict[str, Any]] = {
            "collections": [collection],
            "intersects": intersects,
            "datetime": f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z",
            "limit": limit,
        }
        url, method = f"{self.url}/search", "POST"
        items: list[dict[str, Any]] = []
        while url and len(items) < max_items:
            page = self._request(method, url, body)
            items.extend(page.get("features", []))
            nxt = next((link for link in page.get("links", []) if link.get("rel") == "next"), None)
            if not nxt:
                break
            url = nxt.get("href")
            method = nxt.get("method", "GET").upper()
            if method == "POST":
                next_body = nxt.get("body") or {}
                body = {**(body or {}), **next_body} if nxt.get("merge") else (next_body or body)
            else:
                body = None
        return items[:max_items]

    def _request(self, method: str, url: str, body: Optional[dict[str, Any]]) -> dict[str, Any]:
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                if method == "POST":
                    resp = self.session.post(url, json=body, timeout=self.timeout)
                else:
                    resp = self.session.get(url, timeout=self.timeout)
                if resp.status_code in (429, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
                resp.raise_for_status()
                return resp.json()
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
        raise DataSourceError(f"STAC search failed at {self.url}: {last_exc}")


class PlanetaryComputerSigner:
    """Appends a short-lived anonymous SAS token to Planetary Computer asset URLs.

    Tokens are fetched at run time and kept only in memory. They are never
    logged or written to output files.
    """

    def __init__(self, token_url: str, timeout: float = 30.0, session: Optional[requests.Session] = None):
        self.token_url = token_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", USER_AGENT)
        self._tokens: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()

    def _token(self, collection: str) -> str:
        with self._lock:
            cached = self._tokens.get(collection)
            if cached and cached[1] > time.time() + 120:
                return cached[0]
            try:
                resp = self.session.get(f"{self.token_url}/{collection}", timeout=self.timeout)
                resp.raise_for_status()
                token = resp.json()["token"]
            except (requests.RequestException, KeyError, ValueError) as exc:
                raise DataSourceError(f"Could not obtain Planetary Computer read token for {collection}: {exc}")
            self._tokens[collection] = (token, time.time() + 30 * 60)
            return token

    def sign(self, href: str, collection: str) -> str:
        if not href.startswith("http") or "sig=" in href:
            return href
        sep = "&" if "?" in href else "?"
        return f"{href}{sep}{self._token(collection)}"


def redact_url(href: str) -> str:
    """Strip query strings (which may carry SAS tokens) before storing a URL."""
    return href.split("?", 1)[0]
