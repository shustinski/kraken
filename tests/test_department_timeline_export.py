import csv
from contextlib import closing
from copy import deepcopy
from datetime import datetime

import pytest
from openpyxl import load_workbook

from kraken_manager.infrastructure.reports.department_timeline_export import COLUMNS, rows, write_csv, write_xlsx

START = datetime.fromisoformat("2026-12-01T00:00:00+03:00")
END = datetime.fromisoformat("2026-12-02T23:59:59.999999+03:00")


@pytest.fixture
def report():
    return {
        "employees": [{"id": "employee", "name": "Иван Петров"}],
        "tasks": [
            {
                "performer_id": "employee",
                "title": "Проверка, слой 1",
                "project_name": "Мост",
                "events": [
                    {
                        "at": START.isoformat(),
                        "recorded_at": "2026-12-05T10:30:00+00:00",
                        "actor": "Администратор",
                        "action": "manual_completed",
                        "state": "in_review",
                        "hours": 2.5,
                        "comment": "Первая строка\nВторая строка",
                    }
                ],
            }
        ],
    }


def test_csv_and_xlsx_preserve_actual_vs_recorded_time_and_values(tmp_path, report):
    original = deepcopy(report)
    csv_path = write_csv(tmp_path / "timeline.csv", report, start=START, end=END)
    xlsx_path = write_xlsx(tmp_path / "timeline.xlsx", report, start=START, end=END)
    assert csv_path.read_bytes().startswith(b"\xef\xbb\xbf")
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.reader(stream))
    assert data[0] == list(COLUMNS)
    assert data[1][:9] == [
        "Иван Петров",
        "2026-12-01 00:00:00+03:00",
        "2026-12-05 13:30:00+03:00",
        "Администратор",
        "Проверка, слой 1",
        "Мост",
        "Выполнение внесено вручную",
        "На приёмке",
        "2.5",
    ]
    with closing(load_workbook(xlsx_path)) as workbook:
        sheet = workbook.active
        assert list(sheet.values)[0] == COLUMNS
        assert sheet["I2"].value == 2.5
        assert sheet["J2"].value == "Первая строка\nВторая строка"
        assert sheet["B2"].value == data[1][1] and sheet["C2"].value == data[1][2]
        assert sheet.freeze_panes == "A2"
        assert sheet.auto_filter.ref == "A1:L2"
    assert report == original


def test_inclusive_actual_period_and_no_synthetic_planned_events(report):
    event = report["tasks"][0]["events"][0]
    report["tasks"][0]["events"] = [
        {**event, "at": "2026-11-30T23:59:59+03:00"},
        event,
        {**event, "at": END.isoformat()},
        {**event, "at": "2026-12-03T00:00:00+03:00"},
    ]
    report["tasks"].append({"performer_id": "employee", "title": "План", "events": []})
    assert len(rows(report, start=START, end=END)) == 2


@pytest.mark.parametrize("text", ["=1+1", "+SUM(A1)", "-1+2", "@SUM(A1)", "  =1", "\ttext", "\rtext", "\ntext"])
def test_formula_escaping_in_both_formats(tmp_path, report, text):
    report["employees"][0]["name"] = text
    report["tasks"][0]["title"] = text
    report["tasks"][0]["events"][0]["comment"] = text
    csv_path = write_csv(tmp_path / "safe.csv", report, start=START, end=END)
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.reader(stream))
    expected = "'" + text.replace("\r\n", "\n").replace("\r", "\n")
    assert data[1][0] == expected and data[1][4] == expected and data[1][9] == expected
    path = write_xlsx(tmp_path / "safe.xlsx", report, start=START, end=END)
    with closing(load_workbook(path)) as workbook:
        assert all(cell.data_type != "f" for row in workbook.active for cell in row)
        assert workbook.active["E2"].value == expected


@pytest.mark.parametrize("writer,suffix", [(write_csv, "csv"), (write_xlsx, "xlsx")])
def test_empty_report_creates_header(tmp_path, writer, suffix):
    path = writer(tmp_path / f"empty.{suffix}", {"employees": [], "tasks": []}, start=START, end=END)
    if suffix == "csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            assert list(csv.reader(stream)) == [list(COLUMNS)]
    else:
        with closing(load_workbook(path)) as workbook:
            assert list(workbook.active.values) == [COLUMNS]


@pytest.mark.parametrize("writer", [write_csv, write_xlsx])
@pytest.mark.parametrize("bad_value", ["\x00bad", "x" * 32767], ids=["control-character", "too-long"])
def test_invalid_text_preserves_existing_destination(tmp_path, report, writer, bad_value):
    destination = tmp_path / "existing"
    destination.write_bytes(b"original")
    report["tasks"][0]["title"] = bad_value
    with pytest.raises(ValueError):
        writer(destination, report, start=START, end=END)
    assert destination.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("hours", [float("nan"), float("inf"), True, "2"])
def test_invalid_hours_rejected(report, hours):
    report["tasks"][0]["events"][0]["hours"] = hours
    with pytest.raises(ValueError):
        rows(report, start=START, end=END)


def test_missing_employee_and_naive_period_rejected(report):
    with pytest.raises(ValueError):
        rows(report, start=START.replace(tzinfo=None), end=END)
    with pytest.raises(ValueError):
        rows(report, start=END, end=START)
    report["employees"] = []
    with pytest.raises(ValueError):
        rows(report, start=START, end=END)
