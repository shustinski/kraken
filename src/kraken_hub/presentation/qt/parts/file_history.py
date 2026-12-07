"""Keep the complete review lifecycle and file provenance in file cards."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from kraken_manager.presentation.qt import ObjectHistoryEntry

from .event_matches_node import _event_payload


def file_history_entries(
    events: Sequence[object],
    *,
    frame_id: str = "",
    versions: Sequence[object] = (),
    performer_names: Mapping[str, str] | None = None,
) -> tuple[ObjectHistoryEntry, ...]:
    names = performer_names or {}
    by_version = {str(version.id): version for version in versions}
    frame_versions = {
        str(payload["artifact_version_id"])
        for event in events
        if isinstance(payload := _event_payload(event), Mapping)
        and payload.get("artifact_version_id")
        and str(payload.get("frame_id", "")) == frame_id
    }
    relevant_versions = set(by_version) or frame_versions
    batches = {
        str(payload.get("review_batch_id")): payload
        for event in events
        if event.event_type == "ReviewBatchCreated" and isinstance(payload := _event_payload(event), Mapping)
    }

    def version_label(identifier: str) -> str:
        version = by_version.get(identifier)
        if version is None:
            return f"Версия {identifier}"
        return f"{version.filename} ({version.created_at.astimezone():%d.%m.%Y %H:%M:%S})"

    entries = []
    for event in sorted(events, key=lambda value: (value.recorded_at, str(value.event_id)), reverse=True):
        payload = dict(_event_payload(event))
        batch = batches.get(str(payload.get("review_batch_id")), {})
        linked = []
        if event.event_type.startswith("Review"):
            assignee = str(batch.get("assignee_id") or getattr(event, "performer_id", "") or "")
            payload["review_performer"] = batch.get("assignee_name") or names.get(assignee) or "Имя недоступно"
            items = [
                item
                for item in batch.get("items", ())
                if isinstance(item, Mapping)
                and (not frame_id or str(item.get("frame_id")) == frame_id)
                and (
                    not by_version
                    or str(item.get("vector_version_id")) in by_version
                    or str(item.get("image_version_id")) in by_version
                )
            ]
            base_ids = [
                str(item[key])
                for item in items
                for key in ("vector_version_id", "image_version_id")
                if item.get(key) and (not by_version or str(item[key]) in by_version)
            ]
            if base_ids:
                payload["review_base"] = "; ".join(version_label(identifier) for identifier in base_ids)
                linked.extend(base_ids)
            for key in ("items", "comparisons", "confirmed_files"):
                if key in payload and frame_id:
                    payload[key] = [
                        item
                        for item in payload[key]
                        if isinstance(item, Mapping) and str(item.get("frame_id")) == frame_id
                    ]
            comparisons = payload.get("comparisons", ())
            states = {str(item.get("status")) for item in comparisons if isinstance(item, Mapping)}
            labels = {
                "unchanged": "Без изменений",
                "changed": "С изменениями",
                "stale_base_conflict": "Конфликт версий",
                "missing": "Файл не возвращён",
                "extra": "Лишний файл",
            }
            if states:
                payload["review_result"] = "; ".join(labels.get(state, state) for state in sorted(states))
            result_ids = [
                str(identifier)
                for key in ("candidate_version_ids", "confirmed_version_ids")
                for identifier in payload.get(key, ())
                if not relevant_versions or str(identifier) in relevant_versions
            ]
            for key in ("candidate_version_ids", "confirmed_version_ids"):
                if key in payload and relevant_versions:
                    payload[key] = [identifier for identifier in payload[key] if str(identifier) in relevant_versions]
            result_ids.extend(
                str(item["version_id"])
                for item in payload.get("confirmed_files", ())
                if isinstance(item, Mapping)
                and item.get("version_id")
                and (not by_version or str(item["version_id"]) in by_version)
            )
            if result_ids:
                result_ids = list(dict.fromkeys(result_ids))
                payload["review_versions"] = "; ".join(version_label(identifier) for identifier in result_ids)
                linked.extend(result_ids)
        elif payload.get("artifact_version_id"):
            identifier = str(payload["artifact_version_id"])
            linked.append(identifier)
            if identifier in by_version:
                payload.setdefault("filename", by_version[identifier].filename)
        payload["_linked_version_ids"] = tuple(dict.fromkeys(linked))
        entries.append(
            ObjectHistoryEntry(
                recorded_at=event.recorded_at.isoformat(),
                actor=str(getattr(getattr(event, "actor", None), "display_name", "") or "—"),
                event_type=event.event_type,
                payload=payload,
            )
        )
    return tuple(entries)


def review_performer_names(service: object, events: Sequence[object]) -> dict[str, str]:
    identifiers = {
        str(payload["assignee_id"])
        for event in events
        if isinstance(payload := _event_payload(event), Mapping)
        and payload.get("assignee_id")
        and not payload.get("assignee_name")
    }
    reader = getattr(service, "list_performers", None)
    if not identifiers or not callable(reader):
        return {}
    return {
        str(person.id): person.name
        for person in reader(include_archived=True, performer_ids=tuple(sorted(identifiers)))
    }
