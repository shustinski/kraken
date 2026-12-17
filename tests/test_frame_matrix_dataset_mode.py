from __future__ import annotations

import os
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QApplication

from kraken_core.frame_matrix import MatrixBounds, MatrixViewportRequest
from kraken_core.frame_matrix.qt import FrameMatrixView
from kraken_core.frame_matrix.qt_parts.cell_visual_color import DATASET_PALETTE
from kraken_core.frame_matrix.qt_parts.viewport_tile_item import FrameCellData
from kraken_hub.presentation.qt.matrix_source import KrakenMatrixDataSource


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication([])


def _dataset(identifier: str, label: str, created_at: str = "2026-12-12T00:00:00+00:00") -> dict[str, str]:
    return {"id": identifier, "label": label, "created_at": created_at}


def _expected(dataset_id: str) -> QColor:
    return DATASET_PALETTE[zlib.crc32(dataset_id.encode("utf-8")) % len(DATASET_PALETTE)]


def test_dataset_palette_provides_distinct_colors() -> None:
    assert len(DATASET_PALETTE) >= 8
    assert all(color.isValid() for color in DATASET_PALETTE)
    assert len({color.name() for color in DATASET_PALETTE}) == len(DATASET_PALETTE)


def test_dataset_border_and_fill_paint_by_the_newest_dataset_id(qapp):
    view = FrameMatrixView(2, 1)
    view.set_visual_modes("dataset", "dataset")
    view.set_cells(
        (
            FrameCellData(
                1,
                1,
                payload={
                    "datasets": (
                        _dataset("ds-new", "Выборка от 16.12.2026"),
                        _dataset("ds-old", "Выборка от 12.12.2026"),
                    )
                },
            ),
            FrameCellData(2, 1, datasets=(_dataset("ds-field", "Выборка от 13.12.2026"),)),
        )
    )

    assert view.visual_modes() == ("dataset", "dataset")
    assert view.border_colors()[(1, 1)].name() == _expected("ds-new").name()
    assert view.fill_colors()[(1, 1)].name() == _expected("ds-new").name()
    assert view.border_colors()[(2, 1)].name() == _expected("ds-field").name()
    assert view.fill_colors()[(2, 1)].name() == _expected("ds-field").name()
    view.close()


def test_dataset_mode_leaves_cells_without_membership_unpainted(qapp):
    view = FrameMatrixView(2, 1)
    view.set_visual_modes("dataset", "dataset")
    view.set_cells(
        (
            FrameCellData(1, 1, status="image_ready"),
            FrameCellData(2, 1, payload={"datasets": ()}),
        )
    )

    base = view._cell_visual_color(FrameCellData(1, 1), "performer")
    for coordinate in ((1, 1), (2, 1)):
        assert view.border_colors()[coordinate].name() == base.name()
        assert view.fill_colors()[coordinate].name() == base.name()
    view.close()


def test_dataset_color_mapping_is_stable_across_processes(qapp):
    view = FrameMatrixView(1, 1)
    view.set_visual_modes("dataset", "dataset")
    view.set_cells((FrameCellData(1, 1, payload={"datasets": (_dataset("ds-stable", "Выборка от 12.12.2026"),)}),))
    resolved = view.border_colors()[(1, 1)].name()
    view.close()

    code = (
        "import zlib;"
        "from kraken_core.frame_matrix.qt_parts.cell_visual_color import DATASET_PALETTE;"
        "print(DATASET_PALETTE[zlib.crc32('ds-stable'.encode('utf-8')) % len(DATASET_PALETTE)].name())"
    )
    root = Path(__file__).resolve().parents[1]
    for seed in ("1", "2"):
        env = {
            **os.environ,
            "PYTHONHASHSEED": seed,
            "PYTHONPATH": str(root / "src"),
            "QT_QPA_PLATFORM": "offscreen",
        }
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=True,
        )
        assert result.stdout.strip() == resolved


def test_matrix_source_lists_all_datasets_in_the_cell_tooltip():
    datasets = (
        _dataset("ds-1", "Выборка от 12.12.2026"),
        _dataset("ds-2", "Выборка от 16.12.2026"),
    )

    class Service:
        def matrix_viewport(self, *_args, **_kwargs):
            return {
                "revision": "viewport-1",
                "cells": (
                    {
                        "x": 1,
                        "y": 1,
                        "frame_id": "frame-1",
                        "status": "image_ready",
                        "asset_sha256": "image-artifact",
                        "datasets": [dict(entry) for entry in datasets],
                    },
                    {
                        "x": 2,
                        "y": 1,
                        "frame_id": "frame-2",
                        "status": "image_ready",
                        "asset_sha256": "other-artifact",
                    },
                ),
                "aggregates": (),
            }

    source = KrakenMatrixDataSource(Service(), project_id="project", layer_id="layer", representation_ids=())
    result = source.load_viewport(MatrixViewportRequest(MatrixBounds(1, 1, 2, 1)))

    first, second = result.items
    assert "Выборки: Выборка от 12.12.2026; Выборка от 16.12.2026" in first.tooltip
    assert "Статус:" in first.tooltip
    assert tuple(first.metadata["datasets"]) == datasets
    assert "Выборки" not in second.tooltip
    assert tuple(second.metadata["datasets"]) == ()
