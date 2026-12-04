from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from shapely import box

from kraken_hub.infrastructure.topology_mosaic import MosaicTopology
from kraken_manager.infrastructure.mosaic import MosaicReader, write_mosaic
from kraken_manager.infrastructure.stitch_reads import vector_block
from kraken_manager.infrastructure.stitch_vectors import VectorStitchIndex
from kraken_manager.infrastructure.stitching import StitchCancelled, StitchLimits, StitchRenderer
from kraken_manager.infrastructure.vector_exchange import header_from_mosaic, write_vector_exchange
from tests.test_computed_stitching import plan


@pytest.fixture
def repeated_mosaic(tmp_path):
    layout = plan((128, 0), size=(48, 32))
    renderer = StitchRenderer(layout, limits=StitchLimits(block_size=16))
    path = tmp_path / "cells.sqlite"
    bindings = []
    with VectorStitchIndex(tmp_path / "index.sqlite", renderer) as index:
        for i, tile in enumerate(layout.tiles):
            anchor = tile.calibration.artifact
            binding = dict(frame_id=tile.frame_id, artifact_version_id=anchor.version_id, sha256=anchor.sha256)
            bindings.append(binding)
            shapes = (
                [("conductor", box(11, 6, 18, 8)), ("conductor", box(12, 10, 14, 15))]
                if i == 0
                else [
                    ("conductor", box(14, 6, 21, 8)),
                    ("conductor", box(18, 10, 20, 15)),
                    ("via", box(18, 6, 19, 7)),
                    # Visible anchors of another copy whose bounds extend
                    # into the gap between the registered source images.
                    ("conductor", box(1, 20, 8, 22)),
                    ("conductor", box(2, 24, 4, 29)),
                ]
            )
            index.add(tile, binding, shapes)
        write_mosaic(
            path,
            renderer,
            lambda _: np.zeros((32, 48, 3), np.uint8),
            job_id=str(uuid4()),
            content_inputs=bindings,
            vector_index=index,
        )
    version = SimpleNamespace(id=str(uuid4()), sha256="d" * 64)

    def export(destination, *, cancelled):
        with MosaicReader(path) as reader:
            header = header_from_mosaic(
                reader, project_id=str(uuid4()), output_version_id=version.id, output_sha256=version.sha256
            )
            return write_vector_exchange(
                destination, header, lambda c, r: vector_block(reader, version, c, r), cancelled=cancelled
            )

    with MosaicTopology(export, cancelled=lambda: False) as source:
        yield source


def test_search_from_the_mosaic_viewer_without_a_prior_defect_scan(qtbot, repeated_mosaic, tmp_path):
    from shutil import copyfile
    from kraken_hub.presentation.qt.computed_stitch_dialog import MosaicBlockDialog

    dialog = MosaicBlockDialog(
        tmp_path / "cells.sqlite",
        vector_exporter=lambda destination, *, cancelled: copyfile(repeated_mosaic._path, destination),
    )
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitUntil(lambda: dialog._worker is None)
    panel = dialog.topology
    assert panel.source is None
    panel.cells.function.setText("Y=!A")
    panel.cells.bounds = (9, 3, 23, 17)
    panel.cells.find.click()
    qtbot.waitUntil(lambda: panel.future is None, timeout=10000)
    assert panel.cells.instances.count() == 2, panel.status.text()
    assert panel.results.count() == 1
    panel.results.setCurrentRow(0)
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert panel.preview_button.isEnabled()
    assert dialog.column.value() > 5
    dialog.reject()


def test_search_entire_mosaic_uses_distant_exemplar_and_deduplicates_straddling_cell(repeated_mosaic):
    from kraken_hub.infrastructure.topology_mosaic_cells import scan_cells

    source = repeated_mosaic
    bounds = (9, 3, 23, 17)
    pages = list(scan_cells(source, bounds, "Y=!A", lambda: False))
    assert [page for page, _, _ in pages] == list(range(1, source.rows * source.columns + 1))
    cells = [c for _, items, _ in pages for c in items]
    assert [c.bounds.bounds for c in cells] == [bounds, (137, 3, 151, 17)]
    assert cells[1].orientation == "mirror_r0"
    sites = [s for _, _, items in pages for s in items]
    assert len(sites) == 1
    site = sites[0]
    assert site.finding.kind == "extra_via"
    assert site.finding.patch.equals(box(146, 6, 147, 7))
    assert site.finding.polygon_ids
    index = source.tile_index(site.column, site.row, lambda: False)
    assert all(("via", "", i) in index.objects for i in site.finding.polygon_ids)


def test_unknown_reference_oversized_reference_and_cancellation(repeated_mosaic):
    from kraken_hub.infrastructure.topology_mosaic_cells import scan_cells

    with pytest.raises(ValueError, match="покрыт"):
        list(scan_cells(repeated_mosaic, (64, 4, 76, 15), "Y=A", lambda: False))
    with pytest.raises(ValueError, match="размер"):
        list(scan_cells(repeated_mosaic, (1, 1, 45, 28), "Y=A", lambda: False))
    with pytest.raises(StitchCancelled):
        list(scan_cells(repeated_mosaic, (9, 3, 23, 17), "Y=A", lambda: True))
