from kraken_manager.application.department_activity import department_activity


def test_activity_uses_visible_tasks_and_separates_assignment_comments_and_returns():
    task = {
        "item_id": "a", "plan_id": "plan", "title": "Review drawing",
        "events": [
            {"at": "2026-12-06T10:00:00+00:00", "recorded_at": "2026-12-06T12:00:00+00:00",
             "action": "bulk_assign", "actor": "Lead"},
            {"at": "2026-12-06T13:00:00+00:00", "recorded_at": "2026-12-06T13:00:00+00:00",
             "action": "return", "actor": "Reviewer", "comment": "Missing drawing"},
            {"at": "2026-12-06T11:00:00+00:00", "recorded_at": "2026-12-06T11:00:00+00:00",
             "action": "log_time", "actor": "Worker"},
        ],
        "comments": [{"at": "2026-12-06T14:00:00+00:00", "actor": "Reviewer", "text": "New version"}],
    }
    entries = department_activity([task])
    assert [(item["kind"], item["text"]) for item in entries] == [
        ("comment", "New version"), ("return", "Missing drawing"), ("bulk_assign", ""),
    ]
    assert entries[-1]["at"] == "2026-12-06T12:00:00+00:00"
    assert all(entry["task"] is task for entry in entries)


def test_inbox_opens_task_and_restores_read_state(qtbot, tmp_path):
    from PyQt6.QtCore import QSettings

    from kraken_hub.presentation.qt.department_inbox import DepartmentInbox

    task = {
        "item_id": "a", "plan_id": "plan", "title": "Review drawing", "events": [],
        "comments": [{"at": "2026-12-06T14:00:00+00:00", "actor": "Reviewer", "text": "New version"}],
    }
    settings = QSettings(str(tmp_path / "inbox.ini"), QSettings.Format.IniFormat)
    inbox = DepartmentInbox(settings, "irina/inbox")
    qtbot.addWidget(inbox)
    inbox.set_tasks([task])
    assert inbox.items.count() == 1
    assert inbox.mark_read.isEnabled()
    with qtbot.waitSignal(inbox.taskActivated) as emitted:
        inbox.items.itemActivated.emit(inbox.items.item(0))
    assert emitted.args == [task]
    inbox.mark_read.click()
    reopened = DepartmentInbox(settings, "irina/inbox")
    qtbot.addWidget(reopened)
    reopened.set_tasks([task])
    assert not reopened.mark_read.isEnabled()


def test_mentions_are_highlighted_only_for_the_intended_current_assignee():
    comment = {"at": "2026-12-06T14:00:00+00:00", "actor": "Reviewer", "text": "Review changes",
               "mentioned_performer_id": "irina"}
    task = {"item_id": "a", "plan_id": "plan", "current_performer_id": "irina", "events": [], "comments": [comment]}
    assert department_activity([task])[0]["kind"] == "mention"
    assert department_activity([task | {"current_performer_id": "other"}])[0]["kind"] == "comment"
