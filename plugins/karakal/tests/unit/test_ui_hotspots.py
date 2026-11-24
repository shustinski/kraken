"""Matrix redraw shortcuts: same colours as the per-record code, fewer rebuilds and timers."""

from __future__ import annotations

import numpy as np
import pytest

from karakal.core.domain import FrameRecord
from karakal.ui import matrix_view as mv
from karakal.ui.matrix_view import MatrixLayoutConfig, MatrixListWidget


def _records(count: int, *, ready: bool = True) -> list[FrameRecord]:
    rng = np.random.default_rng(11)
    records = []
    for index in range(count):
        score = float(rng.random())
        records.append(
            FrameRecord(
                str(index + 1),
                str(index + 1),
                score=score,
                absolute_score=float(rng.random()),
                score_percentile=float(rng.random() * 100.0),
                score_ready=ready and index % 7 != 3,
            )
        )
    return records


@pytest.fixture
def view(qtbot):
    widget = MatrixListWidget()
    qtbot.addWidget(widget)
    widget.set_layout_config(MatrixLayoutConfig(mode="indexed_grid", total_frames=60, frames_per_row=10))
    return widget


@pytest.mark.parametrize("gradient", sorted(mv.GRADIENT_PRESETS))
def test_gradient_colours_of_many_positions_match_the_scalar_function(gradient: str) -> None:
    positions = np.concatenate([np.linspace(0.0, 1.0, 513), np.random.default_rng(2).random(400), [0.0, 1.0]])
    got = mv.gradient_rgb_for_positions(gradient, positions)
    for position, rgb in zip(positions, got):
        color = mv.interpolate_gradient_color(gradient, float(position))
        assert tuple(int(c) for c in rgb) == (color.red(), color.green(), color.blue())


@pytest.mark.parametrize("mode", ["relative", "absolute", "percentile"])
@pytest.mark.parametrize("window", [(0.1, 0.8), (0.9, 0.2), (0.4, 0.4)])
def test_palette_positions_of_many_scores_match_the_scalar_functions(mode: str, window: tuple[float, float]) -> None:
    scores = np.concatenate([np.linspace(-0.2, 1.2, 301), np.random.default_rng(5).random(300)])
    got = mv.palette_positions_for_scores(scores, mode, *window)
    for score, position in zip(scores, got):
        if mode in {"absolute", "percentile"}:
            expected = max(0.0, min(float(score), 1.0))
        else:
            expected = mv.map_score_to_palette_position(float(score), *window)
        assert position == mv.enhance_palette_position(expected)


def test_gradient_strip_is_cached_and_has_the_gradient_colours() -> None:
    name = mv.DEFAULT_GRADIENT_NAME
    strip = mv.gradient_strip_image(name, 97)
    assert strip is mv.gradient_strip_image(name, 97)
    assert strip.width() == 97 and strip.height() == 1
    for x in (0, 1, 48, 96):
        expected = mv.interpolate_gradient_color(name, x / 96)
        pixel = strip.pixelColor(x, 0)
        assert (pixel.red(), pixel.green(), pixel.blue()) == (expected.red(), expected.green(), expected.blue())


@pytest.mark.parametrize("mode", ["relative", "absolute", "percentile"])
def test_overview_pixels_are_the_colours_of_the_records(view: MatrixListWidget, mode: str) -> None:
    records = _records(60)
    view.set_score_view_mode(mode)
    view.set_records(records)
    view.set_excluded_record_keys({"5", "6"})
    view.set_highlighted_record_keys({str(i) for i in range(1, 45)})
    placements = [(record, index // 10, index % 10) for index, record in enumerate(view._records)]
    image = view._build_overview_image(placements)
    assert (image.width(), image.height()) == (max(1, view._columns), max(1, view._rows))
    for record, row, column in placements:
        expected = view._background_color_for_record(record)
        pixel = image.pixelColor(column, row)
        assert (pixel.red(), pixel.green(), pixel.blue()) == (expected.red(), expected.green(), expected.blue()), record.key


def test_overview_in_grid_inspection_mode_matches_per_record_colours(view: MatrixListWidget) -> None:
    records = _records(60)
    view.set_records(records)
    view.set_grid_inspection_visual_mode(True, refresh=False)
    rgb = view._overview_rgb_for_records(view._records)
    for index, record in enumerate(view._records):
        expected = view._background_color_for_record(record)
        assert tuple(int(c) for c in rgb[index]) == (expected.red(), expected.green(), expected.blue()), record.key


def test_set_records_with_the_same_frames_keeps_the_scene_items(view: MatrixListWidget, monkeypatch) -> None:
    view.set_records(_records(60))
    items = dict(view._item_by_key)
    assert items
    monkeypatch.setattr(view.scene(), "clear", lambda: pytest.fail("the scene was cleared"))
    refreshed = _records(60)
    for record in refreshed:
        record.score = 1.0 - record.score
    view.set_records(refreshed)
    assert view._item_by_key.keys() == items.keys()
    assert all(view._item_by_key[key] is item for key, item in items.items())
    assert all(item.record is refreshed[int(key) - 1] for key, item in view._item_by_key.items())


def test_set_records_with_other_frames_rebuilds_the_scene(view: MatrixListWidget) -> None:
    view.set_records(_records(60))
    before = dict(view._item_by_key)
    view.set_records(_records(50))
    assert len(view._records) == 50
    assert all(view._item_by_key.get(key) is not item for key, item in before.items())


def test_selection_blink_runs_only_with_a_visible_selection(qtbot, view: MatrixListWidget) -> None:
    view.set_records(_records(60))
    timer = view._selection_blink_timer
    assert not timer.isActive()
    view.show()
    qtbot.waitExposed(view)
    view.set_records(_records(60))
    assert not timer.isActive()
    view.select_record_by_key("3")
    assert timer.isActive()
    view.hide()
    assert not timer.isActive()
    view.show()
    qtbot.waitExposed(view)
    assert timer.isActive()


def test_dirt_progress_label_is_throttled_and_the_last_frame_is_shown() -> None:
    from karakal.app.dirt_controller import DirtController

    shown: list[tuple[int, int]] = []
    stub = DirtController.__new__(DirtController)
    stub._progress = (0, 0)
    stub._update_title = lambda: None
    stub._controls = type("Controls", (), {"set_status": lambda self, key, **kw: shown.append((kw["done"], kw["total"]))})()

    class _Timer:
        def __init__(self) -> None:
            self.started = 0
            self.active = False

        def start(self) -> None:
            self.started += 1
            self.active = True

        def stop(self) -> None:
            self.active = False

        def isActive(self) -> bool:
            return self.active

    timer = _Timer()
    stub._progress_timer = timer
    for done in range(1, 500):
        DirtController._progressed(stub, done, 500)
    assert len(shown) <= 2, "progress is not painted per frame"
    assert timer.started <= 1
    DirtController._progressed(stub, 500, 500)
    assert shown[-1] == (500, 500)
    assert not timer.active
