import csv
from datetime import UTC, datetime, timedelta

from PyQt6.QtCore import QDate
from PyQt6.QtWidgets import QFileDialog

from kraken_hub.presentation.qt.department_panel import DepartmentPanel
from kraken_manager.application.department_work import DepartmentWork
from kraken_manager.domain.identity import Performer, Principal
from kraken_manager.infrastructure.filesystem import FilesystemEventStore


def test_export_uses_loaded_timeline_period_and_preserves_actual_hours(qtbot, tmp_path, monkeypatch):
    actor = Principal.local(subject="manager", display_name="Руководитель")
    performer = Performer.create(name="Ирина", color="#123456")
    service = DepartmentWork(FilesystemEventStore(tmp_path, DepartmentWork.scope_id))
    now = datetime.now(UTC)
    completed = now - timedelta(hours=1)
    service.set_member(performer.id, True, actor=actor, at=now - timedelta(days=2))
    service.add_task(
        {"title": "Проверить стенд", "performer_id": performer.id, "completed_at": completed.isoformat(), "hours": 1.25},
        performer, actor=actor, at=now, key="task",
    )

    class Remote:
        def department_timeline(self, start, end):
            return service.timeline((performer,), (), start=start, end=end, now=now) | {"projects": []}

    panel = DepartmentPanel(Remote(), set())
    qtbot.addWidget(panel)
    panel.show()
    panel.start.setDate(QDate.currentDate().addDays(-1))
    panel.end.setDate(QDate.currentDate())
    panel.refresh()
    qtbot.waitUntil(lambda: panel._period is not None and panel._worker is None)
    panel.start.setDate(QDate.currentDate().addDays(1))
    output = tmp_path / "timeline.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(output), "CSV"))
    panel.export_timeline.menu().actions()[0].trigger()
    qtbot.waitUntil(lambda: output.exists() and panel._worker is None)
    with output.open(encoding="utf-8-sig", newline="") as stream:
        record = next(row for row in csv.DictReader(stream) if row["Часы"] == "1.25")
    assert record["Задача"] == "Проверить стенд"
    assert record["Сотрудник"] == "Ирина"
    assert record["Фактическое время"] != record["Время записи"]
