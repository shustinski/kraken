"""Estimate load from dated work and declared hours, independently of time logs."""

from datetime import date, datetime, tzinfo


def working_days(start: date, end: date) -> int:
    total = (end - start).days + 1
    if total <= 0:
        return 0
    weeks, extra = divmod(total, 7)
    return weeks * 5 + sum((start.weekday() + offset) % 7 < 5 for offset in range(extra))


def load_by_employee(tasks, people, start: date, end: date, *, timezone: tzinfo | None = None):
    result = {
        person["id"]: {
            "name": person["name"],
            "planned": 0.0,
            "without_estimate": 0,
            "without_dates": 0,
            "actual": 0.0,
            "available": None
            if person.get("capacity_hours") is None
            else person["capacity_hours"] * working_days(start, end),
        }
        for person in people
    }
    seen = set()
    for task in tasks:
        identifier = task["performer_id"]
        identity = (identifier, task["plan_id"], task["item_id"])
        if identifier not in result or identity in seen or not task["is_leaf"]:
            continue
        seen.add(identity)
        row = result[identifier]
        row["actual"] += task["reported_hours"]
        if task["current_performer_id"] != identifier or task["state"] in {
            "accepted",
            "cancelled",
            "recorded_completed",
            "in_review",
        }:
            continue
        first = task["planned_start"] or task["planned_finish"]
        last = task["planned_finish"] or task["planned_start"]
        if first is None:
            row["without_dates"] += 1
        else:
            first = datetime.fromisoformat(first).astimezone(timezone).date()
            last = datetime.fromisoformat(last).astimezone(timezone).date()
            if last < start or first > end:
                continue
        if not task["estimated_hours"]:
            row["without_estimate"] += 1
        elif first is not None:
            duration = working_days(first, last)
            if duration:
                overlap = working_days(max(first, start), min(last, end))
                row["planned"] += (task["remaining_hours"] or 0) * overlap / duration
            else:
                duration = (last - first).days + 1
                overlap = (min(last, end) - max(first, start)).days + 1
                row["planned"] += (task["remaining_hours"] or 0) * overlap / duration
    return tuple(result.values())
