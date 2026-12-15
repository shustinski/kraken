"""Real Qt interactions with local CZI documents."""

from pathlib import Path
from time import monotonic, sleep

import pytest

pytest.importorskip("PyQt6")
# Opening real CZI documents needs the optional "czi" extra (czifile).
pytest.importorskip("czifile")

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from kraken_hub.presentation.qt.czi_viewer import CziViewerWindow, _prioritized_tiles, _scale_bar


FIXTURES = Path(__file__).parent / "fixtures" / "czi"


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _wait_tiles(qapp, document) -> None:
    deadline = monotonic() + 5
    while document.visible_tile_count == 0 and monotonic() < deadline:
        qapp.processEvents()
        sleep(0.01)
    assert document.visible_tile_count > 0


def test_viewer_opens_two_documents_and_renders_roi(qapp):
    window = CziViewerWindow()
    window.show()
    try:
        first = window.open_document(FIXTURES / "S=1_CH=2.czi")
        second = window.open_document(FIXTURES / "S=2_2x2_CH=1.czi")
        assert window.tabs.count() == 2
        assert first.source.scenes[0].dimensions["C"] == (0, 2)
        assert second.source.scenes[0].levels == 2
        _wait_tiles(qapp, first)
        assert first.visible_tile_count > 0
        assert next(iter(first._tiles.values())).pixmap().toImage().pixelColor(0, 0).red() == 62
        first.set_channel(1)
        _wait_tiles(qapp, first)
        assert next(iter(first._tiles.values())).pixmap().toImage().pixelColor(0, 0).red() == 56
        first.set_visible_channels((0, 1))
        _wait_tiles(qapp, first)
        assert next(iter(first._tiles.values())).pixmap().toImage().pixelColor(0, 0).getRgb()[:3] == (62, 117, 62)
        window.close_document(0)
        assert window.tabs.count() == 1
        with pytest.raises(RuntimeError, match="closed"):
            first.source.metadata_xml()
    finally:
        window.close()


def test_viewer_raw_tiff_export_retains_uint16(qapp, tmp_path):
    import tifffile

    window = CziViewerWindow()
    try:
        document = window.open_document(FIXTURES / "S=1_CH=2.czi")
        document.set_selection((494872, 354872, 8, 8))
        destination = tmp_path / "raw.tif"
        document.export_raw(destination)
        image = tifffile.imread(destination)
        assert image.dtype.name == "uint16"
        assert image.shape == (8, 8)
        assert int(image[0, 0]) == 15848
        display = tmp_path / "display.png"
        document.export_display(display)
        from PIL import Image

        with Image.open(display) as rendered:
            assert rendered.mode == "RGB"
            assert rendered.size == (8, 8)
    finally:
        window.close()


def test_display_range_and_histogram_use_raw_roi(qapp):
    window = CziViewerWindow()
    try:
        document = window.open_document(FIXTURES / "S=1_CH=2.czi")
        document.set_selection((494872, 354872, 8, 8))
        counts, edges = document.histogram(bins=8)
        assert counts.sum() == 64
        assert len(edges) == 9
        black, white = document.auto_display_range()
        assert 0 <= black < white <= 65535
        document.set_display(black=1000, white=20000, gamma=2.0, brightness=0.1, contrast=1.1)
        assert (document._black, document._white, document._gamma) == (1000, 20000, 2.0)
        with pytest.raises(ValueError):
            document.set_display(black=20000, white=1000)
    finally:
        window.close()


def test_mouse_drag_selects_scene_roi_for_export(qapp, tmp_path):
    import tifffile

    window = CziViewerWindow()
    window.show()
    try:
        document = window.open_document(FIXTURES / "S=1_CH=2.czi")
        qapp.processEvents()
        document.native_size()
        document.selection_button.click()
        start = document.view.mapFromScene(10, 10)
        end = document.view.mapFromScene(18, 18)
        QTest.mousePress(document.view.viewport(), Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(document.view.viewport(), end)
        QTest.mouseRelease(document.view.viewport(), Qt.MouseButton.LeftButton, pos=end)
        assert document._selection == (494882, 354882, 8, 8)
        assert "0.8 × 0.8 мкм" in document.selection_status.text()
        assert "0.64 мкм²" in document.selection_status.text()
        exported = tmp_path / "selected.tif"
        document.export_raw(exported)
        assert tifffile.imread(exported).shape == (8, 8)
    finally:
        window.close()


def test_huge_viewport_tile_enumeration_is_bounded_and_center_first():
    tiles = list(_prioritized_tiles(0, 1_000_000, 0, 1_000_000, 500_000, 500_000, limit=96))
    assert len(tiles) == 96
    assert tiles[0] == (500_000, 500_000)
    assert len(set(tiles)) == len(tiles)


def test_minimap_click_pans_main_view(qapp):
    window = CziViewerWindow()
    window.show()
    try:
        document = window.open_document(FIXTURES / "S=2_2x2_CH=1.czi")
        document.view.setFixedSize(120, 120)
        qapp.processEvents()
        document.native_size()
        document.view.centerOn(50, 50)
        before = document.view.mapToScene(document.view.viewport().rect()).boundingRect().center().x()
        click = document.minimap.mapFromScene(430, 430)
        QTest.mouseClick(document.minimap.viewport(), Qt.MouseButton.LeftButton, pos=click)
        after = document.view.mapToScene(document.view.viewport().rect()).boundingRect().center().x()
        assert after > before + 100
    finally:
        window.close()


def test_scale_bar_uses_physical_calibration():
    assert _scale_bar(0.1, 1.0) == (10.0, 100.0)
    assert _scale_bar(None, 1.0) is None


def test_document_limit_bounds_per_document_cache_growth(qapp):
    window = CziViewerWindow()
    try:
        for _index in range(8):
            window.open_document(FIXTURES / "S=1_CH=2.czi")
        with pytest.raises(RuntimeError, match="8"):
            window.open_document(FIXTURES / "S=1_CH=2.czi")
        window.close_document(0)
        window.open_document(FIXTURES / "S=1_CH=2.czi")
        assert window.tabs.count() == 8
    finally:
        window.close()
