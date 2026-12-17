"""«Состав выборки» panel: rows, frame navigation, and member removal."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import hashlib
from pathlib import Path

import pytest
from kraken_core.plugin_protocol import PluginFrameInput, PluginJobManifest
from PyQt6.QtCore import Qt

from contour.application.view import ContourMainView
from contour.kraken_bridge import ContourKrakenSession, DatasetCompositionMember

pytestmark = pytest.mark.fast

CIF = b"DS 1 1 1;\nL NM;\n( S 2 2 );\nP 0 0 1 0 1 1;\nDF;\nE\n"


def _members(root: Path) -> tuple[DatasetCompositionMember, ...]:
    return (
        DatasetCompositionMember(stem="a", frame_id="frame-a", x=1, y=1, image_path=str(root / "a.png")),
        DatasetCompositionMember(stem="b", frame_id="frame-b", x=2, y=1, image_path=str(root / "b.png")),
    )


def _edit_session(tmp_path: Path) -> ContourKrakenSession:
    image_a = tmp_path / "a.png"
    image_b = tmp_path / "b.png"
    image_a.write_bytes(b"image-a")
    image_b.write_bytes(b"image-b")
    output = tmp_path / "outputs"
    output.mkdir()
    manifest = PluginJobManifest(
        job_id="edit-job",
        operation="frames.dataset.prepare.v1",
        project_id="project",
        layer_id="layer",
        actor_id="actor",
        target_representation_id="target",
        inputs=(
            PluginFrameInput(
                frame_id="frame-a",
                x=1,
                y=1,
                artifact_version_id="version-a",
                media_type="image/png",
                relative_path="a.png",
                sha256=hashlib.sha256(image_a.read_bytes()).hexdigest(),
            ),
            PluginFrameInput(
                frame_id="frame-b",
                x=2,
                y=1,
                artifact_version_id="version-b",
                media_type="image/png",
                relative_path="b.png",
                sha256=hashlib.sha256(image_b.read_bytes()).hexdigest(),
            ),
        ),
        parameters={"edit_of": {"artifact_version_id": "series-version", "artifact_series_id": "series"}},
    )
    return ContourKrakenSession(
        manifest, tmp_path, tmp_path / "job.json", tmp_path / "result.json", (image_a, image_b), output
    )


def _exported_dataset(session: ContourKrakenSession, *stems: str) -> None:
    images = session.output_directory / "images"
    labels = session.output_directory / "cif"
    images.mkdir(exist_ok=True)
    labels.mkdir(exist_ok=True)
    for stem in stems:
        (images / f"{stem}.png").write_bytes(f"image-{stem}".encode())
        (labels / f"{stem}.cif").write_bytes(CIF)


@pytest.fixture()
def view(qtbot):
    window = ContourMainView()
    qtbot.addWidget(window)
    try:
        yield window
    finally:
        window.close()
        window.deleteLater()


def test_new_widget_keeps_dataset_composition_panel_hidden(view) -> None:
    assert view.widget.dataset_composition_list.isVisibleTo(view) is False
    assert view.widget.dataset_composition_title_label.isVisibleTo(view) is False


def test_setup_lists_members_with_coord_tooltips_and_reveals_panel(view, tmp_path) -> None:
    members = _members(tmp_path)

    view.widget.setup_dataset_composition(members)

    list_widget = view.widget.dataset_composition_list
    assert list_widget.isVisibleTo(view) is True
    assert view.widget.dataset_composition_title_label.isVisibleTo(view) is True
    assert [list_widget.item(index).text() for index in range(list_widget.count())] == ["a", "b"]
    first = list_widget.item(0)
    assert first.data(Qt.ItemDataRole.UserRole) == str(tmp_path / "a.png")
    tooltip = first.toolTip()
    assert "(1, 1)" in tooltip
    assert "Выборка: правится" in tooltip


def test_double_click_navigates_to_the_member_frame(view, tmp_path, monkeypatch) -> None:
    members = _members(tmp_path)
    activated: list[str] = []
    monkeypatch.setattr(view.widget, "_activate_frame_path_from_matrix", activated.append)
    view.widget.setup_dataset_composition(members)
    list_widget = view.widget.dataset_composition_list

    list_widget.itemDoubleClicked.emit(list_widget.item(1))

    assert activated == [str(tmp_path / "b.png")]


def test_remove_member_deletes_exported_files_row_and_export_scope(view, tmp_path) -> None:
    session = _edit_session(tmp_path)
    _exported_dataset(session, "a", "b")
    view.widget._dataset_composition_remove_handler = session.drop_dataset_member
    view.widget.setup_dataset_composition(session.composition_members())
    list_widget = view.widget.dataset_composition_list

    view.widget._remove_dataset_composition_member(list_widget.item(0))

    assert not (session.output_directory / "images" / "a.png").exists()
    assert not (session.output_directory / "cif" / "a.cif").exists()
    assert (session.output_directory / "images" / "b.png").exists()
    assert [list_widget.item(index).text() for index in range(list_widget.count())] == ["b"]
    assert session.excluded_stems == {"a"}


def test_remove_member_without_exported_files_still_excludes_and_drops_row(view, tmp_path) -> None:
    session = _edit_session(tmp_path)
    view.widget._dataset_composition_remove_handler = session.drop_dataset_member
    view.widget.setup_dataset_composition(session.composition_members())
    list_widget = view.widget.dataset_composition_list

    view.widget._remove_dataset_composition_member(list_widget.item(0))

    assert session.excluded_stems == {"a"}
    assert list_widget.count() == 1
