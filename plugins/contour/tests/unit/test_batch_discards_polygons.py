"""Batch recognition must not carry polygons back into the UI process."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from contour.application.processing import ContourExtractionSettings, DisplaySettings, SaveOptions
from contour.batch_worker import BatchChunkRequest, process_batch_chunk
from contour.widget_parts.processing_mixin_parts.restore_persisted_session_selection import (
    RestorePersistedSessionSelectionMixin,
)


def test_batch_chunk_reports_counts_without_polygons(tmp_path: Path) -> None:
    image = np.zeros((32, 32), dtype=np.uint8)
    image[8:24, 8:24] = 255
    image_path = tmp_path / "frame.png"
    assert cv2.imwrite(str(image_path), image)
    output = tmp_path / "vectors"
    output.mkdir()
    result = process_batch_chunk(
        BatchChunkRequest(
            chunk_id=1,
            image_paths=(str(image_path),),
            pipeline_config={"steps": []},
            contour_settings=ContourExtractionSettings(min_area=1.0).to_dict(),
            output_directory=str(output),
            save_options=SaveOptions().to_dict(),
            display_settings=DisplaySettings().to_dict(),
        )
    )
    assert len(result.metadata) == 1
    item = result.metadata[0]
    assert item.error is None
    assert item.polygon_count >= 1
    assert item.polygons == []
    assert list(output.glob("*.cif"))


def test_finished_batch_loads_the_output_folder(tmp_path: Path) -> None:
    loaded: list[str] = []
    widget = SimpleNamespace(
        output_dir_edit=SimpleNamespace(text=lambda: str(tmp_path)),
        set_cif_directory=loaded.append,
        _finish_shared_progress_if_idle=lambda: None,
        _set_progress_status=lambda *args, **kwargs: None,
        batchFinished=SimpleNamespace(emit=lambda: None),
    )
    widget._reload_recognized_vectors = lambda: RestorePersistedSessionSelectionMixin._reload_recognized_vectors(widget)
    RestorePersistedSessionSelectionMixin._on_batch_finished(widget)
    assert loaded == [str(tmp_path)]


def test_batch_result_does_not_keep_polygons() -> None:
    remembered: list[tuple[str, list]] = []
    widget = SimpleNamespace(
        logs=[],
        _append_log=lambda message: None,
        _tr=lambda key, **kwargs: kwargs.get("count"),
        _remember_produced_recognition=lambda path, polygons: remembered.append((path, polygons)),
        imageProcessed=SimpleNamespace(emit=lambda *args: remembered.append(args)),
    )
    RestorePersistedSessionSelectionMixin._on_batch_result(
        widget,
        SimpleNamespace(image_path="frame.png", polygons=[object()], polygon_count=3, error=None),
    )
    assert remembered == []
