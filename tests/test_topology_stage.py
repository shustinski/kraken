import pytest

from kraken_hub.presentation.qt.parts.stage_topology import matching_stitch_plans, stage_topology


@pytest.mark.parametrize("switch_layer", [False, True])
@pytest.mark.parametrize("whole_layer", [False, True])
def test_matrix_stage_worker_discards_stale_launch_and_releases_files(qtbot, monkeypatch, switch_layer, whole_layer):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from threading import Event
    from types import SimpleNamespace

    from PyQt6.QtWidgets import QMainWindow, QPushButton
    from kraken_core.frame_matrix.models import MatrixSelection
    from kraken_hub.presentation.qt.parts.show_matrix_context_menu import ShowMatrixContextMenuMixin
    from kraken_hub.presentation.qt.parts import stage_topology as staging

    prepared, release, exited = Event(), Event(), Event()
    paths = []

    def stage(*args, **kwargs):
        assert args[1:] == (("project", "layer", "image", "vector") if whole_layer else
                            ("project", "layer", "image", "vector", ((1, 1),)))
        handle = TemporaryDirectory()
        paths.append(Path(handle.name))
        prepared.set()
        assert release.wait(5)
        return handle

    monkeypatch.setattr(staging, "stage_layer_topology" if whole_layer else "stage_topology", stage)

    class Controller(ShowMatrixContextMenuMixin):
        def _has_permission(self, permission):
            return True

        def can_open_in_contour(self):
            return True

        def _frames_per_row_arguments(self):
            return ("--frames-per-row", "7")

        def _launch_managed_plugin(self, plugin, arguments):
            self.arguments = arguments
            return SimpleNamespace(wait=exited.wait)

        def _error(self, message):
            pytest.fail(message)

    controller = Controller()
    controller.shell = QMainWindow()
    qtbot.addWidget(controller.shell)
    controller._background_workers = set()
    controller._project_id, controller.service = "project", object()
    controller._workspace = SimpleNamespace(
        _selected_layer_id="layer",
        layer_geometry_button=QPushButton(controller.shell),
        image_representation_combo=SimpleNamespace(currentData=lambda: "image"),
        vector_representation_combo=SimpleNamespace(currentData=lambda: "vector"),
    )
    controller._open_topology(None if whole_layer else SimpleNamespace(selection=MatrixSelection.single(1, 1)))
    assert prepared.wait(4)
    assert controller._workspace.layer_geometry_button.isEnabled() != whole_layer
    if switch_layer:
        controller._workspace._selected_layer_id = "other"
    release.set()
    qtbot.waitUntil(lambda: not controller._background_workers)
    assert controller._workspace.layer_geometry_button.isEnabled()
    if not switch_layer:
        assert "--topology" in controller.arguments and paths[0].is_dir()
        exited.set()
    else:
        assert not hasattr(controller, "arguments")
    qtbot.waitUntil(lambda: not paths[0].exists())


@pytest.mark.parametrize("vector_count", [0, 1, 2])
def test_whole_layer_uses_complete_matching_mosaic_or_stages_sparse_frames(vector_count):
    import hashlib
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from contour.application.topology_catalog import frame_versions
    from kraken_hub.presentation.qt.parts.stage_topology import LayerMosaic, stage_layer_topology
    from kraken_manager.application.results import FrameCellSnapshot

    digest = hashlib.sha256(b"sample").hexdigest()
    def cells(rep):
        return [FrameCellSnapshot(x, 1, "ready", f"f{x}", f"{rep}{x}", digest) for x in (1, 20001)]

    images, vectors = cells("i"), cells("v")
    plan = {"id": "p", "revision": 3, "layer_id": "layer", "tiles": [
        {"frame_id": c.frame_id, "catalog_xy": None, "calibration": {"artifact": {"version_id": c.artifact_version_id}}}
        for c in images
    ]}
    inputs = [{"frame_id": c.frame_id, "artifact_version_id": c.artifact_version_id, "sha256": c.sha256} for c in vectors]
    def render(job_id, samples):
        return {"stitch_id": "p", "stitch_revision": 3, "job_id": job_id, "state": "imported",
                "manifest_json": json.dumps({"parameters": {"content_kind": "vector", "content_inputs": samples}})}

    snapshot = {"model": {"stitches": [plan], "stitch_renders": [render("good", inputs), render("stale", inputs[:-1])]},
                "assessment": {"stitches": [{"id": "p", "revision": 3, "geometry_status": "determined", "current": True}]}}
    class Service:
        def get_multilayer_model(self, project_id):
            return snapshot

        def frame_cells(self, project_id, layer_id, rep):
            assert (project_id, layer_id) == ("project", "layer")
            return {"i": images, "v": vectors[:vector_count]}[rep]

        def artifact_version(self, project_id, version_id):
            assert vector_count < 2, "Opening a prepared mosaic should not fetch individual files"
            return SimpleNamespace(id=version_id, sha256=digest, filename="frame.png" if version_id.startswith("i") else "frame.cif")

        def export_artifact_version(self, project_id, version, path):
            path.write_bytes(b"sample")

    result = stage_layer_topology(Service(), "project", "layer", "i", "v" if vector_count else "",
                                  cancelled=lambda: False, contour_available=vector_count < 2)
    if vector_count == 2:
        assert result == [LayerMosaic("good", plan)]
        return
    with result as name:
        root = Path(name)
        assert sorted(p.name for p in (root / "images").iterdir()) == ["1_1.png", "20001_1.png"]
        assert {p.name for p in (root / "vectors").iterdir()} == ({"1_1.cif"} if vector_count else set())
        assert frame_versions(root / "images/1_1.png") == ("i1", "v1" if vector_count else "")
        assert frame_versions(root / "images/20001_1.png") == ("i20001", "")


def test_stitch_selection_matches_active_image_versions_and_coordinates():
    tile = {"catalog_xy": [1, 2], "frame_id": "frame", "calibration": {"artifact": {"version_id": "image"}}}
    plan = {"id": "p", "revision": 2, "layer_id": "m", "tiles": [tile]}
    snapshot = {
        "model": {"stitches": [plan]},
        "assessment": {"stitches": [{"id": "p", "revision": 2, "current": True, "geometry_status": "determined"}]},
    }
    assert matching_stitch_plans(snapshot, "m", {(1, 2): ("frame", "image")}) == [plan]
    assert matching_stitch_plans(snapshot, "m", {(1, 2): ("frame", "other")}) == []


@pytest.mark.parametrize("plan_count", [0, 1, 2])
def test_staging_real_files_and_selecting_only_pinned_revisions(qtbot, monkeypatch, tmp_path, plan_count):
    import hashlib
    import json
    from dataclasses import asdict, replace
    from pathlib import Path
    from types import SimpleNamespace
    from uuid import uuid4

    from PIL import Image
    from PyQt6.QtWidgets import QInputDialog
    from contour.application.bootstrap import _build_parser
    from contour.application.topology_neighbors import overlap_observations
    from contour.ui.stitched_sources import stitched_sources
    from tests.test_computed_stitching import plan

    layout = plan((6, 0), size=(20, 20))
    data = {}
    versions = {}
    tiles = []
    for i, t in enumerate(layout.tiles):
        image = tmp_path / f"source-{i}.png"
        Image.new("L", (20, 20), color=i * 200).save(image)
        vector = b"DS 1 1 1;\nL NM;\n( S 20 20 );\nP 1 1 4 1 4 4 1 4;\nDF;\nE\n"
        for representation, suffix, content in (("I", "png", image.read_bytes()), ("V", "CIF", vector)):
            version = SimpleNamespace(
                id=str(uuid4()), sha256=hashlib.sha256(content).hexdigest(), filename=f"source.{suffix}"
            )
            versions[t.frame_id, representation] = version
            data[version.id] = content
        image_version = versions[t.frame_id, "I"]
        tiles.append(
            replace(
                t,
                calibration=replace(
                    t.calibration,
                    artifact=replace(t.calibration.artifact, version_id=image_version.id, sha256=image_version.sha256),
                ),
            )
        )
    plans = [asdict(replace(layout, id=str(uuid4()), revision=i, tiles=tuple(tiles))) for i in range(plan_count)]

    class Service:
        def get_project(self, pid):
            return SimpleNamespace(frame_id_at=lambda x, y: tiles[x - 1].frame_id)

        def list_artifact_series(self, pid, *, layer_id, representation_id, frame_id):
            return [SimpleNamespace(id=(frame_id, representation_id), archived=False, frame_id=frame_id)]

        def active_artifact_version(self, pid, sid):
            return versions[sid]

        def artifact_versions(self, pid, sid):
            older = SimpleNamespace(id="older-cif", sha256=versions[sid].sha256, filename="first.cif")
            data[older.id] = data[versions[sid].id]
            return versions[sid], older

        def get_multilayer_model(self, pid):
            return {
                "model": {"stitches": plans},
                "assessment": {
                    "stitches": [
                        dict(id=p["id"], revision=p["revision"], geometry_status="determined", current=True)
                        for p in plans
                    ]
                },
            }

        def export_artifact_version(self, pid, version, path):
            path.write_bytes(data[version.id])

    if plan_count == 1:
        from kraken_hub.infrastructure.topology_originals import original_patches

        photos = original_patches(plans[0], lambda uid, path: path.write_bytes(data[uid]), (8, 8), lambda: False)
        assert len(photos) == 2
        assert {int(crop[0, 0, 0]) for _, crop, _ in photos} == {0, 200}

    with stage_topology(Service(), "p", layout.layer_id, "I", "V", [(1, 1), (2, 1)]) as name:
        root = Path(name)
        args = _build_parser().parse_args(
            [
                "--input-dir",
                str(root / "images"),
                "--cif-dir",
                str(root / "vectors"),
                "--frames-per-row",
                "2",
                "--topology",
            ]
        )
        frame = Path(args.input_dir) / "1_1.png"
        assert args.topology and (Path(args.cif_dir) / "2_1.cif").is_file()
        workspace = SimpleNamespace(current_image_path=str(frame), image_has_changes=lambda _p: False)
        editor = SimpleNamespace(
            _workspace=workspace,
            _ordered_workspace_image_paths=lambda: sorted(frame.parent.glob("*.png")),
            _find_matching_cif_path=lambda img: str(root / "vectors" / (Path(img).stem + ".cif")),
        )
        if plan_count == 0:
            assert overlap_observations(frame, lambda: False) == []
            with pytest.raises(ValueError, match="сшивк"):
                stitched_sources(editor)
        else:
            seen = []

            def choose(*args, **kwargs):
                seen.extend(args[3])
                return args[3][-1], True

            monkeypatch.setattr(QInputDialog, "getItem", choose)
            if plan_count > 1:
                assert overlap_observations(frame, lambda: False) == []
            path, *_ = stitched_sources(editor)
            assert len(seen) == (2 if plan_count == 2 else 0)
            assert json.loads(path.read_text(encoding="utf-8"))["id"] in {p["id"] for p in plans}
            assert len(overlap_observations(frame, lambda: False)) == 1
            workspace.image_has_changes = lambda _p: True
            with pytest.raises(ValueError, match="охран"):
                stitched_sources(editor)
        if plan_count == 1:
            from contour.application.bootstrap import assemble_application

            monkeypatch.setenv("VIALANET_SETTINGS_DIR", str(tmp_path / "settings"))
            app = assemble_application(
                [
                    "--no-qss",
                    "--topology",
                    "--input-dir",
                    args.input_dir,
                    "--cif-dir",
                    args.cif_dir,
                    "--log-file",
                    str(tmp_path / "startup.log"),
                ]
            )
            qtbot.addWidget(app.view)
            app.view.show()
            widget = app.view.widget
            panel = widget.topology_panel
            assert widget.right_tabs.currentWidget() is panel
            qtbot.waitUntil(lambda: bool(widget.polygon_editor.get_polygons()), timeout=15000)
            panel.scan_button.click()
            qtbot.waitUntil(lambda: panel.inspection is not None, timeout=10000)
            assert len(panel.inspection.index.objects) >= 1
            app.view.close()
    assert not root.exists()
    with stage_topology(Service(), "p", layout.layer_id, "I", "V", [(1, 1)], compare_versions=True) as name:
        root = Path(name)
        (history,) = json.loads((root / "history.json").read_text())
        assert history["version_id"] == "older-cif"
        assert (root / history["path"]).read_bytes() == data["older-cif"]
    if plan_count == 1:
        damaged = Service()
        damaged.export_artifact_version = lambda pid, version, path: path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="экспорта"):
            stage_topology(damaged, "p", layout.layer_id, "I", "V", [(1, 1)])


def test_pinned_neighbor_is_placed_in_active_frame_coordinates(tmp_path):
    import hashlib
    import json
    from dataclasses import asdict, replace
    from shapely import box
    from contour.application.topology_neighbors import overlap_observations
    from contour.graphics.brush_vector import shapely_to_polygon_data_list
    from contour.serializers_parts.save_polygons_cif import save_polygons_cif
    from tests.test_computed_stitching import plan

    layout = plan((6, 0), size=(20, 20))
    a, b = layout.tiles
    layout = replace(layout, tiles=(replace(a, catalog_xy=(1, 1)), replace(b, catalog_xy=(2, 1))))
    (tmp_path / "vectors").mkdir()
    cif = tmp_path / "vectors/2_1.cif"
    save_polygons_cif(cif, "2_1.png", shapely_to_polygon_data_list(box(2, 2, 6, 6)), (20, 20))
    (tmp_path / "stitch.json").write_text(json.dumps(asdict(layout)))
    (tmp_path / "versions.json").write_text(
        json.dumps(
            {
                "images/1_1.png": asdict(a.calibration.artifact),
                "vectors/2_1.cif": {"sha256": hashlib.sha256(cif.read_bytes()).hexdigest()},
            }
        )
    )
    frame = tmp_path / "images/1_1.png"
    (observation,) = overlap_observations(frame, lambda: False)
    (geometry,) = observation.layers["M1"].values()
    assert geometry.bounds == pytest.approx((8, 2, 12, 6))
    cif.write_text("changed")
    with pytest.raises(ValueError):
        overlap_observations(frame, lambda: False)
