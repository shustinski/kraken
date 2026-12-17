"""«Состав выборки» panel: rows, frame navigation, and member removal."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import hashlib
from pathlib import Path
from types import SimpleNamespace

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
    # Without the mode flag the widget defaults to a create session.
    assert "Выборка: создаётся" in tooltip

    view.widget._dataset_composition_is_edit = True
    view.widget.setup_dataset_composition(members)

    assert "Выборка: правится" in view.widget.dataset_composition_list.item(0).toolTip()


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


# --- create-mode panel behavior ------------------------------------------------


def test_empty_composition_reveals_panel_with_unobtrusive_hint(view) -> None:
    view.widget.setup_dataset_composition(())

    list_widget = view.widget.dataset_composition_list
    assert list_widget.isVisibleTo(view) is True
    assert list_widget.count() == 1
    hint = list_widget.item(0)
    assert "экспортируйте" in hint.text()
    assert not (hint.flags() & Qt.ItemFlag.ItemIsEnabled)
    assert not (hint.flags() & Qt.ItemFlag.ItemIsSelectable)


def test_hint_row_ignores_removal(view) -> None:
    view.widget.setup_dataset_composition(())
    removed: list[str] = []
    view.widget._dataset_composition_remove_handler = removed.append

    view.widget._remove_dataset_composition_member(view.widget.dataset_composition_list.item(0))

    assert removed == []
    assert view.widget.dataset_composition_list.count() == 1


def test_removing_the_last_member_restores_the_hint(view, tmp_path) -> None:
    # An edit session: a dropped member cannot be re-added by exporting, so
    # the hint must not invite exporting.
    session = _edit_session(tmp_path)
    _exported_dataset(session, "a")
    view.widget._dataset_composition_is_edit = True
    view.widget._dataset_composition_remove_handler = session.drop_dataset_member
    members = (session.composition_members()[0],)
    view.widget.setup_dataset_composition(members)
    list_widget = view.widget.dataset_composition_list

    view.widget._remove_dataset_composition_member(list_widget.item(0))

    assert list_widget.count() == 1
    hint = list_widget.item(0).text()
    assert "удалены" in hint
    assert "экспортируйте" not in hint


def test_row_without_label_notes_missing_cif_in_tooltip(view, tmp_path) -> None:
    members = (
        DatasetCompositionMember(
            stem="a", frame_id="frame-a", x=1, y=1, image_path=str(tmp_path / "a.png"), has_cif=False
        ),
    )

    view.widget.setup_dataset_composition(members)

    tooltip = view.widget.dataset_composition_list.item(0).toolTip()
    assert "нет CIF-разметки" in tooltip
    assert "(1, 1)" in tooltip


def test_unmapped_row_shows_no_coordinates_in_tooltip(view) -> None:
    members = (DatasetCompositionMember(stem="stray", frame_id="", x=0, y=0, image_path="", has_cif=True),)

    view.widget.setup_dataset_composition(members)

    tooltip = view.widget.dataset_composition_list.item(0).toolTip()
    assert "(0, 0)" not in tooltip
    assert "папк" in tooltip


def test_double_click_on_unmapped_row_does_not_navigate(view, monkeypatch) -> None:
    members = (DatasetCompositionMember(stem="stray", frame_id="", x=0, y=0, image_path="", has_cif=True),)
    activated: list[str] = []
    monkeypatch.setattr(view.widget, "_activate_frame_path_from_matrix", activated.append)
    view.widget.setup_dataset_composition(members)

    view.widget._on_dataset_composition_item_activated(view.widget.dataset_composition_list.item(0))

    assert activated == []


def test_refresh_without_provider_keeps_rows(view, tmp_path) -> None:
    view.widget.setup_dataset_composition(_members(tmp_path))

    view.widget.refresh_dataset_composition()

    assert view.widget.dataset_composition_list.count() == 2


def test_refresh_refills_rows_and_preserves_selection_by_stem(view, tmp_path) -> None:
    members = list(_members(tmp_path))
    view.widget._dataset_composition_provider = lambda: list(members)
    view.widget.setup_dataset_composition(members)
    list_widget = view.widget.dataset_composition_list
    list_widget.setCurrentRow(1)

    members.pop(0)
    view.widget.refresh_dataset_composition()

    assert [list_widget.item(index).text() for index in range(list_widget.count())] == ["b"]
    current = list_widget.currentItem()
    assert current is not None
    assert current.text() == "b"


def test_export_frame_refreshes_the_panel(view, tmp_path, monkeypatch) -> None:
    members: list[DatasetCompositionMember] = []
    view.widget._dataset_composition_provider = lambda: list(members)
    view.widget.setup_dataset_composition(members)
    monkeypatch.setattr(
        "contour.widget_parts.processing_mixin_parts.export_dataset_frame_state.export_frame_to_dataset",
        lambda **_kwargs: SimpleNamespace(saved_files={"image": "a.png"}, message_key=None, message_kwargs=None),
    )
    # The write lands on disk between the provider calls, like a real export.
    members.append(
        DatasetCompositionMember(stem="a", frame_id="frame-a", x=1, y=1, image_path=str(tmp_path / "a.png"))
    )

    view.widget._export_dataset_frame_for_state(str(tmp_path / "a.png"), None, [])

    list_widget = view.widget.dataset_composition_list
    assert [list_widget.item(index).text() for index in range(list_widget.count())] == ["a"]
