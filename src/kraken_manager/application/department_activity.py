"""Notifications derived from task history already visible to the caller."""

from datetime import datetime

_WORK_EVENTS = {
    "add_item", "assign", "bulk_assign", "schedule", "redistribute", "block", "submit", "return", "reopen",
    "accept", "cancel", "complete",
}


def department_activity(tasks, *, limit=100):
    entries = []
    for task in tasks:
        for event in task["events"]:
            if event["action"] in _WORK_EVENTS:
                entries.append({
                    "task": task, "at": event["recorded_at"], "kind": event["action"],
                    "actor": event["actor"], "text": event.get("comment") or "",
                })
        for comment in task.get("comments", ()):
            mentioned = comment.get("mentioned_performer_id")
            kind = "mention" if mentioned and mentioned == task.get("current_performer_id") else "comment"
            entries.append({"task": task, "at": comment["at"], "kind": kind,
                            "actor": comment["actor"], "text": comment["text"]})
        for event in task.get("automation", ()):
            entries.append({"task": task, "at": event["at"], "kind": "escalate", "actor": event["actor"], "text": ""})
    entries.sort(key=lambda item: datetime.fromisoformat(item["at"]), reverse=True)
    return entries[:limit]
