"""Dirt table and errors-panel refreshes keep the same visible rows, cheaper on big runs."""

from __future__ import annotations

from heapq import heappush

import pytest

import karakal.app.presenter as presenter_module
from karakal.app.presenter import GRID_INSPECTION_ERROR_LIST_LIMIT
from karakal.ui.dirt_tab import DirtTab


@pytest.fixture
def dirt_tab(qtbot):
    tab = DirtTab(translate=lambda key, **_kwargs: key)
    qtbot.addWidget(tab)
    return tab


def test_dirt_set_frames_skips_identical_content(dirt_tab) -> None:
    rows = [
        {"key": "A", "level": "light", "dirtiness": 0.2, "regions": 1},
        {"key": "B", "level": "heavy", "dirtiness": 0.9, "regions": 3},
    ]
    dirt_tab.set_frames(rows)
    assert dirt_tab.frames_table.rowCount() == 2
    first_item = dirt_tab.frames_table.item(0, 0)
    dirt_tab.set_frames(list(rows))
    assert dirt_tab.frames_table.item(0, 0) is first_item


def test_dirt_set_frames_reuses_row_when_key_stays(dirt_tab) -> None:
    dirt_tab.set_frames([{"key": "A", "level": "light", "dirtiness": 0.2, "regions": 1}])
    name = dirt_tab.frames_table.item(0, 0)
    dirt_tab.set_frames([{"key": "A", "level": "heavy", "dirtiness": 0.8, "regions": 4}])
    assert dirt_tab.frames_table.item(0, 0) is name
    assert dirt_tab.frames_table.item(0, 2).text() == "80%"
    assert int(dirt_tab.frames_table.item(0, 3).text()) == 4


def test_dirt_set_frames_preserves_selection(dirt_tab) -> None:
    dirt_tab.set_frames(
        [
            {"key": "A", "level": "light", "dirtiness": 0.1, "regions": 1},
            {"key": "B", "level": "medium", "dirtiness": 0.5, "regions": 2},
        ]
    )
    dirt_tab.select_frame("B", notify=False)
    dirt_tab.set_frames(
        [
            {"key": "B", "level": "heavy", "dirtiness": 0.95, "regions": 5},
            {"key": "A", "level": "light", "dirtiness": 0.1, "regions": 1},
        ]
    )
    assert dirt_tab.current_frame() == "B"


def test_set_processing_keys_only_restyles_changed(qtbot, monkeypatch) -> None:
    from karakal.core.domain import FrameRecord
    from karakal.ui.matrix_view import MatrixLayoutConfig, MatrixListWidget

    view = MatrixListWidget()
    qtbot.addWidget(view)
    records = [FrameRecord(str(i + 1), str(i + 1)) for i in range(40)]
    view.set_layout_config(MatrixLayoutConfig(mode="indexed_grid", total_frames=40, frames_per_row=8))
    view.set_records(records)
    styled: list[str] = []
    original = view._apply_item_style

    def _track(item, *args, **kwargs):
        styled.append(str(item.record.key))
        return original(item, *args, **kwargs)

    monkeypatch.setattr(view, "_apply_item_style", _track)
    view.set_processing_keys({str(i + 1) for i in range(30)})
    styled.clear()
    view.set_processing_keys({str(i + 1) for i in range(30)})
    assert styled == []
    view.set_processing_keys({str(i + 1) for i in range(29)})
    assert set(styled) == {"30"}


def test_errors_stream_merge_matches_full_top_limit() -> None:
    """Incremental heap merge yields the same top-N scores as a one-shot heap."""

    limit = GRID_INSPECTION_ERROR_LIST_LIMIT
    scores = [((i * 37) % 1000) / 1000.0 for i in range(5000)]
    full: list = []
    for index, score in enumerate(scores):
        entry = (score, -index, f"k{index}", f"n{index}", ())
        if len(full) < limit:
            heappush(full, entry)
        elif entry[:2] > full[0][:2]:
            from heapq import heapreplace

            heapreplace(full, entry)
    stream: list = []
    batch = 200
    for start in range(0, len(scores), batch):
        chunk = scores[start : start + batch]
        additions = [(score, -(start + offset), f"k{start + offset}", f"n{start + offset}", ()) for offset, score in enumerate(chunk)]
        stream = presenter_module.KarakalPresenter._merge_grid_errors_stream_heap(
            object(), stream, additions
        )
    assert sorted((-s, i) for s, i, *_ in full) == sorted((-s, i) for s, i, *_ in stream)
