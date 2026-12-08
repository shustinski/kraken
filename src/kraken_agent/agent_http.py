"""Authenticated JSON requests shared by the desktop agent and idle daemons."""

from __future__ import annotations

from http.client import IncompleteRead
import json
import urllib.error
import urllib.request
from urllib.parse import urlparse

from kraken_core.network import validate_http_network


def retryable_transport_error(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in {408, 429} or 500 <= exc.code < 600
    return isinstance(exc, (ConnectionError, TimeoutError, IncompleteRead, urllib.error.URLError))


def validate_server_url(url: str) -> str:
    parsed = urlparse(url)
    if not parsed.hostname or parsed.username or parsed.password or parsed.fragment or parsed.query:
        raise ValueError("Invalid Kraken Server URL")
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Kraken Server URL must use HTTP or HTTPS")
    validate_http_network(parsed)
    return url.rstrip("/")


def request_json(url, token, headers, method, path, payload=None, *, timeout=30):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url + path,
        data=body,
        method=method,
        headers={
            **headers,
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
    return {} if not raw else json.loads(raw.decode("utf-8"))
