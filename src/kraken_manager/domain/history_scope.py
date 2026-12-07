"""Decide whether one history event belongs to the block a window asked for."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence

_SCOPE_ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")


def require_scope_id(value: str) -> str:
    token = str(value).strip()
    if _SCOPE_ID.fullmatch(token) is None:
        raise ValueError("Invalid history scope")
    return token


def event_mentions(event: object, identifier: str) -> bool:
    """True when the event stream or payload names this layer, frame, job, or series."""

    token = str(identifier).strip()
    if not token:
        return True
    if isinstance(event, Mapping):
        stream_id = str(event.get("stream_id", ""))
        payload = event.get("payload")
    else:
        stream_id = str(getattr(event, "stream_id", "") or "")
        payload = getattr(event, "payload", None)
    if token in stream_id:
        return True
    return token in _payload_text(payload)


def _payload_text(payload: object) -> str:
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload
    try:
        return json.dumps(payload, default=str, ensure_ascii=False)
    except TypeError:
        return str(payload)


def scoped_history(events: Sequence[object], identifier: str) -> tuple[object, ...]:
    """Include review lifecycle events linked by the immutable issued file set."""
    def value(event: object, key: str, default: object = None) -> object:
        return event.get(key, default) if isinstance(event, Mapping) else getattr(event, key, default)

    version_ids = set()
    for event in events:
        if value(event, "event_type") == "ArtifactVersionCreated" and event_mentions(event, identifier):
            payload = value(event, "payload", {})
            if isinstance(payload, Mapping) and payload.get("artifact_version_id"):
                version_ids.add(str(payload["artifact_version_id"]))
    batch_ids = set()
    for event in events:
        if value(event, "event_type") != "ReviewBatchCreated":
            continue
        payload = value(event, "payload", {})
        if not isinstance(payload, Mapping):
            continue
        items = payload.get("items", ())
        linked = any(
            isinstance(item, Mapping)
            and any(str(item.get(key, "")) in version_ids for key in ("vector_version_id", "image_version_id"))
            for item in items
        )
        if (event_mentions(event, identifier) or linked) and payload.get("review_batch_id"):
            batch_ids.add(str(payload["review_batch_id"]))
    return tuple(
        event for event in events
        if event_mentions(event, identifier)
        or (
            str(value(event, "event_type", "")).startswith("Review")
            and isinstance(payload := value(event, "payload", {}), Mapping)
            and str(payload.get("review_batch_id", "")) in batch_ids
        )
    )
