"""Review issuance requires CIF for every selected frame, not just a CIF block."""

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QComboBox, QDialog, QWidget

from kraken_hub.presentation.qt.parts.send_selection_review import SendSelectionReviewMixin
from kraken_manager.application.errors import ConflictError
from kraken_manager.domain.work_reference import WorkReference
from kraken_manager.domain.project import RepresentationKind
from tests.test_review_workflow_usecases import Fixture
from tests.test_work_orders import _project_with_frames, _service


@pytest.mark.parametrize("available", [(), ((1, 1),), ((1, 1), (2, 1))])
@pytest.mark.parametrize("entry", ["selection", "card", "layer"])
def test_dialog_offers_review_only_for_complete_selected_cif(qtbot, monkeypatch, available, entry):
    wanted = ((1, 1), (2, 1))
    images, vectors = QComboBox(), QComboBox()
    images.addItem("Images", "images")
    vectors.addItem("CIF", "vectors")
    shell = QWidget()
    qtbot.addWidget(shell)
    captured = []

    def inspect(dialog):
        choices = next(box for box in dialog.findChildren(QComboBox) if box.findData("vectorize") >= 0)
        captured.append([choices.itemData(i) for i in range(choices.count())])
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QDialog, "exec", inspect)
    monkeypatch.setattr("kraken_hub.presentation.qt.parts.send_selection_review._run_issue_io",
                        lambda _controller, _label, operation: operation())
    controller = SendSelectionReviewMixin()
    controller.shell = shell
    controller._project_id = "project"
    controller._workspace = SimpleNamespace(
        _selected_layer_id="layer", image_representation_combo=images, vector_representation_combo=vectors,
        matrix_view=SimpleNamespace(selected_coordinates=lambda **_kw: wanted),
    )
    controller.service = SimpleNamespace(
        list_performers=lambda: [SimpleNamespace(name="Worker", id="worker", active=True, principal_id="actor")],
        work_plan_choices=lambda _pid: (),
        list_representations=lambda _pid, _lid: (
            SimpleNamespace(id="images", kind=RepresentationKind.IMAGE, active=True),
            SimpleNamespace(
                id="vectors", kind=RepresentationKind.VECTOR, active=True,
                created_at=datetime.now(UTC), source_image_representation_id="images",
            ),
        ),
        profile=SimpleNamespace(capabilities=SimpleNamespace(max_frames=100)),
        frame_cells=lambda _pid, _lid, rid, **_kw: tuple(
            SimpleNamespace(x=x, y=y, artifact_version_id=f"version-{x}", sha256="digest")
            for x, y in (available if rid == "vectors" else wanted)
        ),
    )
    kwargs = {} if entry == "layer" else {"coordinates": wanted}
    if entry == "card":
        from uuid import uuid4

        kwargs.update(work_reference=WorkReference(*(str(uuid4()) for _ in range(3))),
                      image_representation_id="images", vector_representation_id="vectors")
    controller.issue_work_dialog(**kwargs)
    assert ("vector_review" in captured[0]) is (set(available) == set(wanted))


def test_shared_review_handler_rejects_missing_physical_cif_before_recording_batch():
    fixture = Fixture()
    fixture.blobs.data.pop(fixture.items[1].vector_sha256)
    with pytest.raises(ConflictError, match="CIF"):
        fixture.create_batch(count=2)
    assert not fixture.projections.batches
    assert not fixture.events.all


@pytest.mark.parametrize("placement", ["external", "server"])
def test_issued_review_opens_exact_selected_package(tmp_path, placement):
    service = _service(tmp_path)
    owner, performer, project, layer, images, vectors = _project_with_frames(service, tmp_path / "source")
    usb = tmp_path / "usb"
    usb.mkdir()
    order = service.issue_work(
        principal=owner.principal, project_id=project.id, layer_id=layer.id, kind="vector_review",
        placement=placement, assignee_id=performer.id, coordinates=((2, 1),),
        image_representation_id=images.id, vector_representation_id=vectors.id,
        destination_parent=usb if placement == "external" else None, idempotency_key="selected-review",
    )
    package = Path(order.destination)
    assert len(tuple((package / "images").iterdir())) == 1
    assert len(tuple((package / "vectors").iterdir())) == 1
    assert {p.read_bytes() for p in (package / "images").iterdir()} == {b"image-b"}
    assert tuple((c.x, c.y) for c in order.selection.iter_coordinates()) == ((2, 1),)

    class Controller(SendSelectionReviewMixin):
        def _launch_managed_plugin(self, plugin, *, arguments):
            self.launched = plugin, arguments

    controller = Controller()
    controller.service = service
    if placement == "server":
        # Exercise the same local-cache launch branch used after a successful HTTP download.
        controller._review_package_path = lambda _order: package
    controller.open_issued_work(order)
    plugin, arguments = controller.launched
    assert plugin == "contour"
    assert Path(arguments[arguments.index("--input-dir") + 1]) == package / "images"
    assert Path(arguments[arguments.index("--cif-dir") + 1]) == package / "vectors"


@pytest.mark.parametrize("placement", ["external", "server"])
def test_issued_selection_loads_image_and_cif_in_contour_bootstrap(qtbot, tmp_path, monkeypatch, placement):
    import json

    from PIL import Image
    from contour.application.bootstrap import assemble_application
    from contour.serializers_parts.cif_box_polygon import load_polygons_vector
    from kraken_manager.domain.project import RepresentationKind

    monkeypatch.setenv("VIALANET_SETTINGS_DIR", str(tmp_path / "settings"))
    monkeypatch.setattr("contour.application.bootstrap._install_global_excepthook", lambda _: None)
    service = _service(tmp_path)
    owner, performer, project, layer, images, vectors = _project_with_frames(service, tmp_path / "source")
    for x in (1, 2):
        Image.new("L", (16, 16), color=x * 60).save(tmp_path / "source" / "images" / f"{x}_1.png")
        (tmp_path / "source" / "vectors" / f"{x}_1.cif").write_text(
            f"DS 1 1 1;\nL NM;\n( R {x}_1.png );\n( S 16 16 );\nB {x * 2} {x * 2} 8 8;\nDF;\nE\n",
            encoding="utf-8",
        )
    for representation, kind, folder in ((images, RepresentationKind.IMAGE, "images"),
                                          (vectors, RepresentationKind.VECTOR, "vectors")):
        service.commit_managed_import(
            principal=owner.principal, project=service.get_project(project.id),
            layer=service.get_layer(project.id, layer.id), representation=representation,
            plan=service.plan_import_directory(project=project, directory=tmp_path / "source" / folder, kind=kind),
            idempotency_key="valid-" + folder,
        )
    usb = tmp_path / "usb"
    usb.mkdir()
    coordinates = ((2, 1),) if placement == "external" else ((1, 1), (2, 1))
    order = service.issue_work(
        principal=owner.principal, project_id=project.id, layer_id=layer.id, kind="vector_review",
        placement=placement, assignee_id=performer.id, coordinates=coordinates,
        image_representation_id=images.id, vector_representation_id=vectors.id,
        destination_parent=usb if placement == "external" else None, idempotency_key="contour-review",
    )
    launches = []

    class Controller(SendSelectionReviewMixin):
        def _launch_managed_plugin(self, plugin, *, arguments):
            assert plugin == "contour"
            launches.append(assemble_application([*arguments, "--no-qss", "--log-file", str(tmp_path / "contour.log")]))

    controller = Controller()
    controller.service = service
    if placement == "server":
        controller._review_package_path = lambda _order: Path(order.destination)
    controller.open_issued_work(order)
    window = launches[0].view
    qtbot.addWidget(window)
    window.show()
    window.resize(1680, 980)
    widget = window.widget
    try:
        qtbot.waitUntil(lambda: widget._workspace.current_state is not None
                        and bool(widget._workspace.current_state.polygons), timeout=20000)
        package = Path(order.destination)
        expected_images = {next((package / "images").glob(f"*_{x}_{y}.png")) for x, y in coordinates}
        qtbot.waitUntil(lambda: not widget.scanning_source_ids()
                        and not widget._image_list_rebuild_in_progress, timeout=20000)
        assert set(map(Path, widget._workspace.image_paths)) == expected_images
        assert tuple(map(Path, widget._workspace.image_paths)) == tuple(
            next((package / "images").glob(f"*_{x}_{y}.png")) for x, y in coordinates
        )
        assert widget._thumbnail_columns() == project.width
        assert len(tuple((package / "vectors").iterdir())) == len(coordinates)
        assert tuple((cell.x, cell.y) for cell in order.selection.iter_coordinates()) == coordinates
        evidence = tmp_path / "evidence"
        evidence.mkdir(parents=True, exist_ok=True)
        frames = []
        for x, y in coordinates:
            expected_image = next((package / "images").glob(f"*_{x}_{y}.png"))
            expected_cif = next((package / "vectors").glob(f"*_{x}_{y}.cif"))
            index = widget._workspace.image_paths.index(str(expected_image))
            widget.thumbnail_grid.frameNavigationRequested.emit(index)
            qtbot.waitUntil(lambda: widget._workspace.current_state is not None
                            and widget._workspace.current_state.image_path == str(expected_image)
                            and bool(widget._workspace.current_state.polygons), timeout=20000)
            state = widget._workspace.current_state
            assert Path(widget._workspace.current_image_path) == expected_image
            assert Path(widget._workspace.resolve_cif_path(str(expected_image))) == expected_cif
            assert widget._source_frame_numbers[str(expected_image)] == (y - 1) * project.width + x - 1
            assert len(state.polygons) == 1
            assert state.polygons[0].points == load_polygons_vector(expected_cif)[2][0].points
            assert (state.source_image[0, 0] == x * 60).all()
            qtbot.wait(100)
            widget.polygon_editor.fit_to_view()
            assert window.grab().save(str(evidence / f"contour-{placement}-{x}-{y}.png"))
            frames.append({"coordinate": [x, y], "image": str(expected_image), "cif": str(expected_cif),
                           "polygons": len(state.polygons), "points": state.polygons[0].points, "pixel": x * 60})
        (evidence / f"contour-{placement}.json").write_text(json.dumps({
            "placement": placement, "selected_coordinates": coordinates,
            "loaded_images": list(widget._workspace.image_paths), "frames": frames,
        }, indent=2), encoding="utf-8")
    finally:
        window.close()


@pytest.mark.parametrize("invalid", ["malformed", "directories", "coordinates", "missing-cif", "width", "output"])
def test_explicit_review_bootstrap_rejects_invalid_package(qtbot, tmp_path, monkeypatch, invalid):
    import json

    from contour.application.bootstrap import assemble_application

    monkeypatch.setenv("VIALANET_SETTINGS_DIR", str(tmp_path / "settings"))
    monkeypatch.setattr("contour.application.bootstrap._install_global_excepthook", lambda _: None)
    service = _service(tmp_path)
    owner, performer, project, layer, images, vectors = _project_with_frames(service, tmp_path / "source")
    usb = tmp_path / "usb"
    usb.mkdir()
    order = service.issue_work(
        principal=owner.principal, project_id=project.id, layer_id=layer.id, kind="vector_review",
        placement="external", assignee_id=performer.id, coordinates=((2, 1),),
        image_representation_id=images.id, vector_representation_id=vectors.id,
        destination_parent=usb, idempotency_key="invalid-review",
    )
    package = Path(order.destination)
    manifest = package / "kraken-review.json"
    arguments = ["--kraken-review-manifest", str(manifest), "--input-dir", str(package / "images"),
                 "--cif-dir", str(package / "vectors"), "--output-dir", str(package / "vectors"),
                 "--frames-per-row", str(project.width), "--no-qss", "--log-file", str(tmp_path / "contour.log")]
    if invalid == "malformed":
        manifest.write_text("{}", encoding="utf-8")
    elif invalid == "directories":
        arguments[arguments.index("--input-dir") + 1] = str(tmp_path / "source" / "images")
    elif invalid == "coordinates":
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        next(item for item in payload["files"] if item["role"] == "vector")["x"] = 1
        manifest.write_text(json.dumps(payload), encoding="utf-8")
    elif invalid == "missing-cif":
        next((package / "vectors").iterdir()).unlink()
    elif invalid == "width":
        del arguments[arguments.index("--frames-per-row"):arguments.index("--frames-per-row") + 2]
    elif invalid == "output":
        arguments[arguments.index("--output-dir") + 1] = str(tmp_path / "other-output")
    with pytest.raises((ValueError, FileNotFoundError)):
        assemble_application(arguments)
