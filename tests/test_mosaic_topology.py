from threading import Event
from hashlib import sha256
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
def stitched_gap(tmp_path, request):
    scenario = getattr(request, "param", "covered")
    width = 16 if scenario == "uncovered" else 48
    layout = plan((18 if scenario == "uncovered" else 0, 0), size=(width, 16))
    renderer = StitchRenderer(layout, limits=StitchLimits(block_size=2 if scenario == "small_blocks" else 16))
    bindings = [
        dict(
            frame_id=t.frame_id,
            artifact_version_id=t.calibration.artifact.version_id,
            sha256=t.calibration.artifact.sha256,
        )
        for t in layout.tiles
    ]
    path = tmp_path / "layout.sqlite"
    with VectorStitchIndex(tmp_path / "index.sqlite", renderer) as index:
        for i, (tile, binding) in enumerate(zip(layout.tiles, bindings, strict=True)):
            shapes = [box(1, 4, 14, 8), box(17, 4, 40, 8)]
            if scenario == "uncovered":
                shapes = [box(1 if i == 0 else 0, 4, 15, 8)]
            index.add(tile, binding, [("conductor", p) for p in shapes])
        write_mosaic(
            path,
            renderer,
            lambda _: np.zeros((16, width, 3), np.uint8),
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

    return path, export


def test_scans_real_export_with_halo_and_assigns_each_finding_to_its_home_block(stitched_gap):
    with MosaicTopology(stitched_gap[1], cancelled=lambda: False) as source:
        pages = list(source.scan(lambda: False))
        assert [(p.column, p.row) for p in pages] == [(0, 0), (1, 0), (2, 0)]
        found = [f for p in pages for f in p.findings]
        assert len(found) == 1
        site = found[0]
        assert site.finding.kind == "collinear_gap"
        assert site.finding.xy == pytest.approx((15.5, 6))
        assert (site.column, site.row) == (1, 0)
        assert "1 → 2" in source.preview(site, lambda: False)
        stop = Event()
        iterator = source.scan(stop.is_set)
        next(iterator)
        stop.set()
        with pytest.raises(StitchCancelled):
            next(iterator)


def test_mosaic_viewer_navigates_to_the_selected_finding(qtbot, stitched_gap):
    from PyQt6.QtCore import QPoint, Qt
    from kraken_hub.presentation.qt.computed_stitch_dialog import MosaicBlockDialog

    path, exporter = stitched_gap
    dialog = MosaicBlockDialog(path, vector_exporter=exporter)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitUntil(lambda: dialog._worker is None)
    panel = dialog.topology
    panel.scan_button.click()
    qtbot.waitUntil(lambda: panel.results.count() == 1)
    panel.results.setCurrentRow(0)
    qtbot.waitUntil(lambda: dialog.column.value() == 1 and dialog._worker is None)
    qtbot.waitUntil(panel.preview_button.isEnabled)
    panel.preview_button.click()
    qtbot.waitUntil(lambda: "1 → 2" in panel.status.text())
    assert panel.comparison.isVisible() and not panel.comparison.pixmap().isNull()
    panel.trace_mode.setChecked(True)
    # Pixel (24,6) inside the right conductor on the actual displayed block.
    pixmap = dialog.image.pixmap()
    centre = dialog.image.rect().center()
    pos = QPoint(centre.x() + round(0.5 * pixmap.width() / 16), centre.y() - round(1.5 * pixmap.height() / 16))
    qtbot.mouseClick(dialog.image, Qt.MouseButton.LeftButton, pos=pos)
    qtbot.waitUntil(lambda: "Обход завершён" in panel.status.text())
    assert len(dialog._outlines) == 1
    dialog.reject()


def test_unscanned_mosaic_traces_a_clicked_conductor_using_bounded_blocks(qtbot, stitched_gap):
    from PyQt6.QtCore import QPoint, Qt
    from kraken_hub.presentation.qt.computed_stitch_dialog import MosaicBlockDialog

    path, _ = stitched_gap
    dialog = MosaicBlockDialog(path)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitUntil(lambda: dialog._worker is None)
    panel = dialog.topology
    assert panel.isVisible() and panel.trace_mode.isEnabled()
    panel.trace_mode.setChecked(True)
    pixmap = dialog.image.pixmap()
    pos = dialog.image.rect().center() - QPoint(0, round(1.5 * pixmap.height() / 16))
    qtbot.mouseClick(dialog.image, Qt.MouseButton.LeftButton, pos=pos)
    qtbot.waitUntil(lambda: "Обход завершён" in panel.status.text())
    assert panel.source is None and len(dialog._outlines) == 1
    dialog.reject()


@pytest.mark.parametrize("stitched_gap", ["small_blocks"], indirect=True)
def test_registered_trace_fetches_at_most_nine_pinned_blocks(stitched_gap):
    from kraken_hub.infrastructure.topology_mosaic import trace_registered_block

    path, _ = stitched_gap
    version = SimpleNamespace(id=str(uuid4()), sha256=sha256(path.read_bytes()).hexdigest())
    with MosaicReader(path) as reader:
        header = header_from_mosaic(
            reader, project_id=str(uuid4()), output_version_id=version.id, output_sha256=version.sha256
        )
        requests = []

        def block(c, r):
            requests.append((c, r))
            return vector_block(reader, version, c, r)

        _, session = trace_registered_block(lambda: header, block, reader.metadata, 3, 3, (6, 6), lambda: False)
        assert session.advance().complete
        assert set(requests) == {(c, r) for c in (2, 3, 4) for r in (2, 3, 4)}
        with pytest.raises(ValueError, match="Версия"):
            trace_registered_block(
                lambda: header | {"job_id": str(uuid4())}, block, reader.metadata, 3, 3, (6, 6), lambda: False
            )


@pytest.mark.parametrize(
    "stitched_gap,kinds", [("small_blocks", ["collinear_gap"]), ("uncovered", [])], indirect=["stitched_gap"]
)
def test_scan_context_spans_small_partitions_and_censors_missing_coverage(stitched_gap, kinds):
    with MosaicTopology(stitched_gap[1], cancelled=lambda: False) as source:
        assert [s.finding.kind for p in source.scan(lambda: False) for s in p.findings] == kinds


@pytest.mark.parametrize("kind", ["via", "whole_track", "crossing_track", "ambiguous_track"])
def test_independent_registered_features_become_one_seam_finding(tmp_path, kind):
    from contour.infrastructure.stitch_cif import load_stitch_cif

    layout = plan((12, 0), size=(32, 32))
    renderer = StitchRenderer(layout, limits=StitchLimits(block_size=8))
    path = tmp_path / "source.sqlite"
    bindings = []
    sources = {}
    with VectorStitchIndex(tmp_path / "source-index.sqlite", renderer) as index:
        for i, tile in enumerate(layout.tiles):
            # Registered centres differ by +2 px on three distinct rows.
            x = 16 if i == 0 else 6
            if kind == "via":
                primitives = [f"B 2 2 {x} {y};" for y in (6, 16, 26)]
            else:
                start, end = (x - 3, x + 7) if kind == "whole_track" else (0, 31)
                rows = (6, 16, 26)
                if kind == "ambiguous_track" and i == 1:
                    rows = (3, 5, 13, 15, 23, 25)
                dy = 0 if kind == "whole_track" else 2 * i
                primitives = [
                    f"P {start} {y + dy} {end} {y + dy} {end} {y + dy + 1} {start} {y + dy + 1};" for y in rows
                ]
            data = ("DS 1 1 1;\nL NM;\n( S 32 32 );\n" + "\n".join(primitives) + "\nDF;\nE\n").encode()
            version = str(uuid4())
            sources[version] = data
            source = tmp_path / f"{version}.cif"
            source.write_bytes(data)
            binding = dict(frame_id=tile.frame_id, artifact_version_id=version, sha256=sha256(data).hexdigest())
            bindings.append(binding)
            index.add(tile, binding, load_stitch_cif(source, expected_sha256=binding["sha256"], image_size=(32, 32)))
        write_mosaic(
            path,
            renderer,
            lambda _: np.zeros((32, 32, 3), np.uint8),
            job_id=str(uuid4()),
            content_inputs=bindings,
            vector_index=index,
        )
    version = SimpleNamespace(id=str(uuid4()), sha256=sha256(path.read_bytes()).hexdigest())

    def export(destination, *, cancelled):
        with MosaicReader(path) as reader:
            header = header_from_mosaic(
                reader, project_id=str(uuid4()), output_version_id=version.id, output_sha256=version.sha256
            )
            return write_vector_exchange(
                destination, header, lambda c, r: vector_block(reader, version, c, r), cancelled=cancelled
            )

    reads = []

    def export_source(version, destination):
        reads.append(version)
        destination.write_bytes(sources[version])

    with MosaicTopology(export, cancelled=lambda: False, plan=layout, export_source=export_source) as review:
        sites = [s for page in review.scan(lambda: False) for s in page.findings]
        if kind == "ambiguous_track":
            assert not any(s.finding.kind == "seam_shift" for s in sites)
            return
        assert [s.finding.kind for s in sites] == ["seam_shift"]
        site = sites[0]
        assert site.finding.evidence["sites"] == 3
        projected = kind == "crossing_track"
        assert abs(site.finding.evidence["dx"]) == pytest.approx(0 if projected else 2)
        assert abs(site.finding.evidence["dy"]) == pytest.approx(2 if projected else 0)
        if kind != "via":
            assert site.finding.layer == "conductor"
            assert bool(site.finding.evidence["transverse_only"]) == projected
            assert "дорож" in review.preview(site, lambda: False)
        assert set(site.conflicting_frames) == {tile.frame_id for tile in layout.tiles}
        assert sorted(reads) == sorted(sources)


def test_long_parallel_tracks_use_measurement_sites_near_the_overlap_edge():
    from kraken_hub.infrastructure.topology_seams import RegisteredFrame, repeated_offsets

    a = RegisteredFrame(box(0, 0, 180, 130), [], [box(0, y, 179, y + 2) for y in (30, 60, 90)])
    b = RegisteredFrame(box(75, 0, 255, 130), [], [box(76, y + 2, 254, y + 4) for y in (30, 60, 90)])
    groups = list(repeated_offsets(a, b, lambda: False))
    assert len(groups) == 1
    assert groups[0].transverse_only and groups[0].offset == pytest.approx((0, 2))
    assert all(min(x - 75, 180 - x) <= 16 for x, _ in groups[0].sites)
