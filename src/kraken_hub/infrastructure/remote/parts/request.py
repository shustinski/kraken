"""remote_client: request."""
from __future__ import annotations
import json
import urllib.error
import urllib.parse
import urllib.request
from kraken_core.frame_matrix.transport import DETAIL_MEDIA_TYPE, RASTER_MEDIA_TYPE, unpack_details
from collections.abc import Mapping
from typing import Any, BinaryIO

from kraken_core.transfer_progress import FileProgress

from kraken_hub.infrastructure.remote.parts.extract_review_archive import RemoteServerError


def read_progress_result(stream: BinaryIO, progress: FileProgress | None, *, line_limit: int = -1) -> Any:
    """Leave the stream positioned after the result, ready for any binary payload."""
    while line := stream.readline(line_limit):
        if not line.endswith(b"\n"):
            break
        event = json.loads(line)
        if "error" in event:
            raise RemoteServerError(str(event["error"]), status=event.get("status"))
        if "result" in event:
            return event["result"]
        if progress is not None:
            progress(*event["progress"])
    raise RemoteServerError("Сервер прервал операцию до подтверждения результата")


class RequestMixin:
    def request(
        self,
        method: str,
        path: str,
        *,
        token: str,
        payload: Mapping[str, object] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        progress=None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        body = (
            None
            if payload is None
            else json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
        )
        request_headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        }
        if body is not None:
            request_headers["Content-Type"] = "application/json"
        if headers:
            request_headers.update(headers)
        request = urllib.request.Request(
            url, data=body, headers=request_headers, method=method.upper()
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout if timeout is None else timeout
            ) as response:
                if response.headers.get_content_type() == "application/x-ndjson":
                    return read_progress_result(response, progress)
                raw = response.read()
                if not raw:
                    return None
                accept = request_headers["Accept"]
                if accept in (DETAIL_MEDIA_TYPE, RASTER_MEDIA_TYPE):
                    media_type = response.headers.get("Content-Type", "").partition(";")[0]
                    if media_type == accept:
                        return unpack_details(raw) if accept == DETAIL_MEDIA_TYPE else raw
                return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            message = detail
            parsed: Mapping[str, object] | None = None
            try:
                candidate = json.loads(detail)
                parsed = candidate if isinstance(candidate, Mapping) else None
                if parsed is not None:
                    message = str(parsed.get("detail") or parsed.get("title") or detail)
            except (json.JSONDecodeError, TypeError, AttributeError):
                message = detail
            raise RemoteServerError(
                f"{method.upper()} {path} returned HTTP {exc.code}: {message}",
                status=exc.code,
                body=detail,
                problem=parsed,
            ) from exc
        except urllib.error.URLError as exc:
            raise RemoteServerError(
                f"Cannot reach Kraken Server at {self.base_url}: {exc.reason}"
            ) from exc
        except TimeoutError as exc:
            # urlopen enforces the socket timeout, but a slow response after the
            # connection is established raises a bare TimeoutError. Translate it
            # so dialogs explain the failure instead of leaking a raw "timed out".
            limit = self.timeout if timeout is None else timeout
            raise RemoteServerError(
                f"Kraken Server at {self.base_url} did not respond within {limit:g} s: "
                f"{method.upper()} {path}"
            ) from exc
