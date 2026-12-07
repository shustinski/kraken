from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image

from kraken_manager.workspace import (
    DerivedRunKind,
    ImageConversionSettings,
    LayerSourceMode,
    WorkspaceValidationError,
    map_frame_positions,
    scan_layer_source,
    validate_workspace_name,
)
from kraken_manager.infrastructure.workspace_files import (
    WorkspaceFileService,
    WorkspaceRegistry,
    _directory_target,
    _make_directory,
    remove_tree,
    validate_workspace_roots,
)


# Regression tests for defect D9 (docs/quality/defects.md) live in this module.
kraken_defect = "D9"


def _service(tmp_path: Path) -> WorkspaceFileService:
    return WorkspaceFileService(WorkspaceRegistry(tmp_path / "catalog"))


def _roots(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "source"
    derived = tmp_path / "derived"
    source.mkdir()
    derived.mkdir()
    return source, derived


@pytest.mark.parametrize("name", ["", " layer", "layer.", "A/B", "CON", "Lpt1.txt"])
def test_windows_unsafe_workspace_names_are_rejected(name: str) -> None:
    with pytest.raises(WorkspaceValidationError):
        validate_workspace_name(name, field_name="Layer name")


def test_roots_must_be_distinct_and_not_nested(tmp_path: Path) -> None:
    source, derived = _roots(tmp_path)
    assert validate_workspace_roots(source, derived) == (source.resolve(), derived.resolve())
    nested = source / "nested"
    nested.mkdir()
    with pytest.raises(WorkspaceValidationError):
        validate_workspace_roots(source, nested)


def test_scan_selects_densest_then_nearest_directory_and_maps_last_number(
    tmp_path: Path,
) -> None:
    root = tmp_path / "microscope"
    nearer = root / "nearer"
    deeper = root / "other" / "deeper"
    nearer.mkdir(parents=True)
    deeper.mkdir(parents=True)
    for directory in (nearer, deeper):
        (directory / "notes.txt").write_text("aux", encoding="utf-8")
        (directory / "tile_row9_0.jpg").write_bytes(b"jpg")
        (directory / "tile_row9_2.jpg").write_bytes(b"jpg")
    (nearer / "layout.ssc").write_text("ssc", encoding="utf-8")
    (deeper / "layout.ssc").write_text("ssc", encoding="utf-8")

    scan = scan_layer_source(root, maximum_frames=4)

    assert scan.ready
    assert Path(scan.working_directory) == nearer.resolve()
    assert scan.frame_positions == {"tile_row9_0.jpg": 1, "tile_row9_2.jpg": 3}
    assert len(scan.ssc_files) == 1


def test_png_folder_scans_and_imports_as_images(tmp_path: Path) -> None:
    source_root, derived_root = _roots(tmp_path)
    microscope = tmp_path / "microscope"
    microscope.mkdir()
    Image.new("RGB", (2, 2), "white").save(microscope / "frame_0.png")
    (microscope / "notes.txt").write_text("keep", encoding="utf-8")

    scan = scan_layer_source(microscope, maximum_frames=4)

    assert scan.ready
    assert scan.issues == ()
    assert [Path(item).name for item in scan.png_files] == ["frame_0.png"]
    assert scan.jpg_files == ()
    assert scan.bmp_files == ()
    assert [Path(item).name for item in scan.image_files] == ["frame_0.png"]
    assert scan.frame_positions == {"frame_0.png": 1}
    service = _service(tmp_path)
    project = service.create_project(
        project_id="project-1",
        project_name="Chip",
        source_root=source_root,
        derived_root=derived_root,
    )
    binding = service.import_layer(
        project=project,
        layer_id="layer-1",
        layer_name="Metal",
        scan=scan,
        conversion=ImageConversionSettings(),
    )
    copied = Path(binding.image_directory) / "frame_0.png"
    assert copied.read_bytes() == (microscope / "frame_0.png").read_bytes()
    assert not (Path(binding.aux_directory) / "frame_0.png").exists()
    assert (Path(binding.aux_directory) / "notes.txt").read_text(encoding="utf-8") == "keep"

    mixed = tmp_path / "mixed-png"
    mixed.mkdir()
    Image.new("RGB", (2, 2), "white").save(mixed / "frame_0.png")
    Image.new("RGB", (2, 2), "white").save(mixed / "frame_1.jpg")
    refused = scan_layer_source(mixed, maximum_frames=4)
    assert not refused.ready
    assert any("PNG" in issue and "JPG" in issue for issue in refused.issues)


def test_mixed_jpg_and_bmp_and_duplicate_frames_block_scan(tmp_path: Path) -> None:
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    (mixed / "frame0.jpg").write_bytes(b"jpg")
    (mixed / "frame1.bmp").write_bytes(b"bmp")
    assert not scan_layer_source(mixed, maximum_frames=4).ready

    with pytest.raises(WorkspaceValidationError, match="повторяется"):
        map_frame_positions(
            (Path("microscope_0.jpg"), Path("alternate_0.jpg")),
            maximum=4,
        )

    with pytest.raises(WorkspaceValidationError, match="от 0 до 3"):
        map_frame_positions((Path("frame_4.jpg"),), maximum=4)


def test_project_layout_and_versioned_run_paths(tmp_path: Path) -> None:
    source, derived = _roots(tmp_path)
    service = _service(tmp_path)
    binding = service.create_project(
        project_id="project-1",
        project_name="Chip A",
        source_root=source,
        derived_root=derived,
    )

    for category in ("img", "ssc", "prv", "aux"):
        assert os.path.isdir(_directory_target(Path(binding.source_project_dir) / category))
    for category in ("dataset", "result", "vector"):
        assert os.path.isdir(_directory_target(Path(binding.derived_project_dir) / category))

    first = service.begin_run(
        project_id="project-1",
        layer_id="layer-1",
        layer_name="Metal",
        kind=DerivedRunKind.VECTOR,
        plugin_id="contour",
        operation="vectorize",
    )
    second = service.begin_run(
        project_id="project-1",
        layer_id="layer-1",
        layer_name="Metal",
        kind=DerivedRunKind.VECTOR,
        plugin_id="contour",
        operation="vectorize",
    )
    assert first.path != second.path
    assert Path(first.path).parent == Path(binding.derived_project_dir) / "vector" / "Metal"
    assert Path(first.path).is_dir()
    assert Path(second.path).is_dir()


def test_bmp_import_converts_images_and_preserves_originals_in_aux(tmp_path: Path) -> None:
    source_root, derived_root = _roots(tmp_path)
    microscope = tmp_path / "microscope"
    working = microscope / "capture"
    nested = microscope / "metadata" / "calibration"
    empty = microscope / "metadata" / "empty-folder"
    working.mkdir(parents=True)
    nested.mkdir(parents=True)
    empty.mkdir(parents=True)
    Image.new("RGB", (2, 1), (255, 0, 0)).save(working / "tile_0.bmp")
    Image.new("RGB", (2, 1), (0, 255, 0)).save(working / "tile_1.bmp")
    (working / "layout.ssc").write_text("ssc", encoding="utf-8")
    (working / "preview.prv").write_text("prv", encoding="utf-8")
    (nested / "lens.txt").write_text("keep", encoding="utf-8")
    scan = scan_layer_source(microscope, maximum_frames=4)
    service = _service(tmp_path)
    project = service.create_project(
        project_id="project-1",
        project_name="Chip",
        source_root=source_root,
        derived_root=derived_root,
    )

    binding = service.import_layer(
        project=project,
        layer_id="layer-1",
        layer_name="Metal",
        scan=scan,
        conversion=ImageConversionSettings(
            target_format="png",
            flip_horizontal=True,
            png_compression=6,
        ),
    )

    assert binding.mode is LayerSourceMode.MANAGED_COPY
    assert sorted(path.name for path in Path(binding.image_directory).iterdir()) == [
        "tile_0.png",
        "tile_1.png",
    ]
    assert (Path(binding.ssc_directory) / "layout.ssc").is_file()
    assert (Path(binding.prv_directory) / "preview.prv").is_file()
    assert (Path(binding.aux_directory) / "capture" / "tile_0.bmp").is_file()
    assert (Path(binding.aux_directory) / "metadata" / "calibration" / "lens.txt").is_file()
    assert (Path(binding.aux_directory) / "metadata" / "empty-folder").is_dir()
    assert (working / "tile_0.bmp").is_file()


def test_changed_source_is_rejected_without_partial_layer(tmp_path: Path) -> None:
    source_root, derived_root = _roots(tmp_path)
    microscope = tmp_path / "microscope"
    microscope.mkdir()
    image = microscope / "frame_0.jpg"
    image.write_bytes(b"first")
    scan = scan_layer_source(microscope, maximum_frames=1)
    image.write_bytes(b"changed")
    os.utime(image, None)
    service = _service(tmp_path)
    project = service.create_project(
        project_id="project-1",
        project_name="Chip",
        source_root=source_root,
        derived_root=derived_root,
    )

    with pytest.raises(WorkspaceValidationError, match="После сканирования"):
        service.import_layer(
            project=project,
            layer_id="layer-1",
            layer_name="Metal",
            scan=scan,
            conversion=ImageConversionSettings(),
        )

    assert not (Path(project.source_project_dir) / "img" / "Metal").exists()
    assert not list(Path(project.source_project_dir).glob(".import-*"))


def test_external_layer_binding_keeps_absolute_paths_without_copying(tmp_path: Path) -> None:
    images = tmp_path / "external-images"
    images.mkdir()
    Image.new("RGB", (1, 1), "white").save(images / "frame_0.png")
    service = _service(tmp_path)

    binding = service.bind_external_layer(
        project_id="project-1",
        layer_id="layer-1",
        layer_name="Metal",
        image_directory=images,
        ssc_directory=None,
        prv_directory=None,
        maximum_frames=1,
    )

    assert binding.mode is LayerSourceMode.EXTERNAL
    assert binding.image_directory == str(images.resolve())
    assert binding.frame_positions == {"frame_0.png": 1}
    assert (images / "frame_0.png").is_file()


def test_server_layer_copies_an_outside_folder_into_the_project(tmp_path: Path) -> None:
    shared = tmp_path / "data"
    shared.mkdir()
    service = _service(tmp_path)
    project = service.create_server_project(
        project_id="project-1",
        project_name="Chip",
        source_root=shared,
        derived_root=shared,
    )
    images = tmp_path / "microscope"
    images.mkdir()
    (images / "frame_0.png").write_bytes(b"frame")
    notes = images / "capture"
    notes.mkdir()
    (notes / "lens.txt").write_text("keep", encoding="utf-8")

    binding, created = service.place_server_layer(
        project=project,
        layer_id="layer-1",
        layer_name="Metal",
        image_directory=images,
        ssc_directory=None,
        prv_directory=None,
        maximum_frames=1,
    )

    stored = Path(project.source_project_dir) / "img" / "Metal"
    assert binding.mode is LayerSourceMode.MANAGED_COPY
    assert Path(binding.image_directory) == stored.resolve()
    assert (stored / "frame_0.png").read_bytes() == b"frame"
    assert (stored / "capture" / "lens.txt").read_text(encoding="utf-8") == "keep"
    assert (images / "frame_0.png").is_file()
    assert created == (stored.resolve(),)


def test_server_layer_keeps_a_folder_already_inside_the_project(tmp_path: Path) -> None:
    shared = tmp_path / "data"
    shared.mkdir()
    service = _service(tmp_path)
    project = service.create_server_project(
        project_id="project-1",
        project_name="Chip",
        source_root=shared,
        derived_root=shared,
    )
    images = Path(project.source_project_dir) / "img" / "Metal"
    images.mkdir()
    (images / "frame_0.png").write_bytes(b"frame")
    outside = tmp_path / "ssc"
    outside.mkdir()
    (outside / "layout.ssc").write_text("ssc", encoding="utf-8")

    binding, created = service.place_server_layer(
        project=project,
        layer_id="layer-1",
        layer_name="Metal",
        image_directory=images,
        ssc_directory=outside,
        prv_directory=None,
        maximum_frames=1,
    )

    assert Path(binding.image_directory) == images.resolve()
    assert list(images.iterdir()) == [images / "frame_0.png"]
    stored_ssc = Path(project.source_project_dir) / "ssc" / "Metal"
    assert Path(binding.ssc_directory) == stored_ssc.resolve()
    assert (stored_ssc / "layout.ssc").is_file()
    assert (outside / "layout.ssc").is_file()
    assert created == (stored_ssc.resolve(),)


def test_server_layer_refuses_the_project_root_as_a_source(tmp_path: Path) -> None:
    shared = tmp_path / "data"
    shared.mkdir()
    service = _service(tmp_path)
    project = service.create_server_project(
        project_id="project-1",
        project_name="Chip",
        source_root=shared,
        derived_root=shared,
    )
    with pytest.raises(WorkspaceValidationError, match="не могут содержать друг друга"):
        service.place_server_layer(
            project=project,
            layer_id="layer-1",
            layer_name="Metal",
            image_directory=project.source_project_dir,
            ssc_directory=None,
            prv_directory=None,
            maximum_frames=1,
        )


def test_external_plugin_output_is_copied_into_reserved_run(tmp_path: Path) -> None:
    source, derived = _roots(tmp_path)
    service = _service(tmp_path)
    service.create_project(
        project_id="project-1",
        project_name="Chip",
        source_root=source,
        derived_root=derived,
    )
    run = service.begin_run(
        project_id="project-1",
        layer_id="layer-1",
        layer_name="Metal",
        kind=DerivedRunKind.RESULT,
        plugin_id="neuralimage",
        operation="dataset.model.train.v1",
    )
    external = tmp_path / "external-result"
    external.mkdir()
    (external / "model.pt").write_bytes(b"model")

    published = service.publish_run(
        project_id="project-1",
        run_id=run.run_id,
        output_directory=external,
        provenance={"version": "1"},
    )

    assert published.state.value == "succeeded"
    assert Path(published.path) == Path(run.path)
    assert (Path(published.path) / "model.pt").read_bytes() == b"model"
    assert (external / "model.pt").is_file()


def test_managed_deletion_moves_to_trash_and_can_roll_back(tmp_path: Path) -> None:
    source, derived = _roots(tmp_path)
    service = _service(tmp_path)
    project = service.create_project(
        project_id="project-1",
        project_name="Chip",
        source_root=source,
        derived_root=derived,
    )
    for category in ("img", "ssc", "prv", "aux"):
        target = Path(project.source_project_dir) / category / "Metal"
        target.mkdir()
        (target / "file.dat").write_bytes(b"data")
    binding = service.registry.get_layer("project-1", "layer-1")
    assert binding is None
    from kraken_manager.workspace import LayerFileBinding

    binding = LayerFileBinding(
        layer_id="layer-1",
        layer_name="Metal",
        mode=LayerSourceMode.MANAGED_COPY,
        image_directory=str(Path(project.source_project_dir) / "img" / "Metal"),
        ssc_directory=str(Path(project.source_project_dir) / "ssc" / "Metal"),
        prv_directory=str(Path(project.source_project_dir) / "prv" / "Metal"),
        aux_directory=str(Path(project.source_project_dir) / "aux" / "Metal"),
    )
    service.registry.save_layer("project-1", binding)

    archive = Path(project.derived_project_dir) / "vectors" / "Metal"
    archive.mkdir(parents=True)
    (archive / "version.cif").write_bytes(b"checked")
    from kraken_manager.infrastructure.workspace_rename import FilesystemWorkspaceRenameStorage

    rename = FilesystemWorkspaceRenameStorage(service)
    renamed = rename.stage_layer("project-1", binding.layer_id, "Metal 2", previous_name=binding.layer_name)
    assert (archive.parent / "Metal 2" / "version.cif").read_bytes() == b"checked"
    rename.rollback(renamed)

    stage = service.stage_layer_deletion(
        project=project,
        binding=binding,
        delete_id="delete-1",
    )
    assert not Path(binding.image_directory).exists()
    assert not archive.exists()
    assert any(path.exists() for _source, path in stage.moves)

    service.rollback_layer_deletion(stage)
    assert Path(binding.image_directory).is_dir()
    assert (archive / "version.cif").read_bytes() == b"checked"
    assert not any(path.exists() for path in stage.trash_roots)


def test_catalog_only_layer_vector_archive_follows_rename_and_deletion(tmp_path: Path) -> None:
    from kraken_manager.infrastructure.layer_deletion import WorkspaceLayerDeletionStorage
    from kraken_manager.infrastructure.workspace_rename import FilesystemWorkspaceRenameStorage

    source, derived = _roots(tmp_path)
    service = _service(tmp_path)
    project = service.create_project(project_id="project", project_name="Chip", source_root=source, derived_root=derived)
    archive = Path(project.derived_project_dir) / "vectors" / "Metal"
    archive.mkdir(parents=True)
    (archive / "checked.cif").write_bytes(b"accepted")
    renames = FilesystemWorkspaceRenameStorage(service)
    stage = renames.stage_layer("project", "layer", "Metal 2", previous_name="Metal")
    assert (archive.parent / "Metal 2" / "checked.cif").is_file()
    renames.rollback(stage)
    deletion = WorkspaceLayerDeletionStorage(service)
    assert deletion.is_bound("project", "layer", "Metal")
    stage = deletion.stage("project", "layer", "delete-1", "Metal")
    assert not archive.exists()
    deletion.rollback(stage)
    assert (archive / "checked.cif").read_bytes() == b"accepted"


def test_headless_run_failure_is_persisted_with_error_provenance(
    tmp_path: Path,
) -> None:
    source, derived = _roots(tmp_path)
    service = _service(tmp_path)
    service.create_project(
        project_id="project-1",
        project_name="Chip",
        source_root=source,
        derived_root=derived,
    )
    run = service.begin_run(
        project_id="project-1",
        layer_id="layer-1",
        layer_name="Metal",
        kind=DerivedRunKind.RESULT,
        plugin_id="neuralimage",
        operation="frames.binary-segment.v2",
    )

    failed = service.fail_run(
        project_id="project-1",
        run_id=run.run_id,
        error="model is unavailable",
    )

    assert failed.state.value == "failed"
    assert failed.provenance["error"] == "model is unavailable"


def test_server_project_places_folder_types_in_one_root(tmp_path: Path) -> None:
    shared = tmp_path / "data"
    shared.mkdir()
    service = _service(tmp_path)
    binding = service.create_server_project(
        project_id="project-1",
        project_name="Chip",
        source_root=shared,
        derived_root=shared,
    )
    project_dir = shared / "Chip"
    assert Path(binding.source_project_dir) == project_dir
    assert Path(binding.derived_project_dir) == project_dir
    for folder_type in ("img", "ssc", "prv", "aux", "dataset", "result", "vector"):
        assert os.path.isdir(_directory_target(project_dir / folder_type))


@pytest.mark.skipif(os.name != "nt", reason="reserved DOS device names only break Win32 paths")
def test_windows_reserved_aux_category_survives_win32_name_check(tmp_path: Path) -> None:
    """Regression: Win32 APIs reject a final path component named ``aux`` (WinError 267)."""
    source, derived = _roots(tmp_path)
    service = _service(tmp_path)
    binding = service.create_server_project(
        project_id="project-1",
        project_name="Chip",
        source_root=source,
        derived_root=derived,
    )
    aux = Path(binding.source_project_dir) / "aux"
    assert os.path.isdir(_directory_target(aux))
    probe = aux / "probe.txt"
    probe.write_text("ok", encoding="utf-8")
    assert probe.is_file()


@pytest.mark.skipif(os.name != "nt", reason="reserved DOS device names only break Win32 paths")
def test_import_layer_survives_reserved_aux_subdirectory(tmp_path: Path) -> None:
    """Regression: a source tree with a ``con`` subfolder used to crash the aux copy (WinError 267)."""
    source_root, derived_root = _roots(tmp_path)
    microscope = tmp_path / "microscope"
    microscope.mkdir()
    Image.new("RGB", (2, 2), "white").save(microscope / "frame_0.png")
    reserved = microscope / "con"
    os.mkdir(_directory_target(reserved))
    (reserved / "data.txt").write_text("keep", encoding="utf-8")
    scan = scan_layer_source(microscope, maximum_frames=4)
    service = _service(tmp_path)
    project = service.create_project(
        project_id="project-1",
        project_name="Chip",
        source_root=source_root,
        derived_root=derived_root,
    )

    binding = service.import_layer(
        project=project,
        layer_id="layer-1",
        layer_name="Metal",
        scan=scan,
        conversion=ImageConversionSettings(),
    )

    assert (Path(binding.image_directory) / "frame_0.png").is_file()
    assert os.path.isdir(_directory_target(Path(binding.aux_directory) / "con"))
    assert not list(Path(project.source_project_dir).glob(".import-*"))

    service.remove_managed_layer_layout(binding, project)
    assert not os.path.isdir(_directory_target(Path(binding.aux_directory) / "con"))
    assert not os.path.isdir(_directory_target(Path(project.source_project_dir) / "aux" / "Metal"))


@pytest.mark.skipif(os.name != "nt", reason="reserved DOS device names only break Win32 paths")
def test_scan_counts_files_inside_reserved_subdirectory(tmp_path: Path) -> None:
    """D9: ``os.walk`` used to skip the contents of a ``con`` subfolder entirely."""
    microscope = tmp_path / "microscope"
    microscope.mkdir()
    Image.new("RGB", (2, 2), "white").save(microscope / "frame_0.png")
    reserved = microscope / "con"
    os.mkdir(_directory_target(reserved))
    (reserved / "data.txt").write_text("keep", encoding="utf-8")

    scan = scan_layer_source(microscope, maximum_frames=4)

    assert scan.ready
    assert scan.total_files == 2
    assert scan.total_bytes == (microscope / "frame_0.png").stat().st_size + 4
    assert str((reserved / "data.txt").resolve()) in scan.file_fingerprints


@pytest.mark.skipif(os.name != "nt", reason="reserved DOS device names only break Win32 paths")
def test_import_layer_preserves_bytes_under_reserved_aux_subdirectory(tmp_path: Path) -> None:
    """D9: files under a ``con`` subfolder were imported as an empty aux dir (silent data loss)."""
    source_root, derived_root = _roots(tmp_path)
    microscope = tmp_path / "microscope"
    microscope.mkdir()
    Image.new("RGB", (2, 2), "white").save(microscope / "frame_0.png")
    reserved = microscope / "con"
    os.mkdir(_directory_target(reserved))
    payload = "keep-bytes"
    (reserved / "data.txt").write_text(payload, encoding="utf-8")
    scan = scan_layer_source(microscope, maximum_frames=4)
    service = _service(tmp_path)
    project = service.create_project(
        project_id="project-1",
        project_name="Chip",
        source_root=source_root,
        derived_root=derived_root,
    )

    binding = service.import_layer(
        project=project,
        layer_id="layer-1",
        layer_name="Metal",
        scan=scan,
        conversion=ImageConversionSettings(),
    )

    copied = Path(binding.aux_directory) / "con" / "data.txt"
    assert copied.is_file()
    assert copied.read_text(encoding="utf-8") == payload
    assert not list(Path(project.source_project_dir).glob(".import-*"))


@pytest.mark.skipif(os.name != "nt", reason="reserved DOS device names only break Win32 paths")
def test_place_server_layer_copies_reserved_subdirectory_bytes(tmp_path: Path) -> None:
    """D9: ``_copy_children`` silently dropped a ``con`` subfolder (``Path.is_dir()``
    hits the CON device; ``mkdir`` on the bare name raises WinError 267)."""
    shared = tmp_path / "data"
    shared.mkdir()
    service = _service(tmp_path)
    project = service.create_server_project(
        project_id="project-1",
        project_name="Chip",
        source_root=shared,
        derived_root=shared,
    )
    images = tmp_path / "microscope"
    images.mkdir()
    (images / "frame_0.png").write_bytes(b"frame")
    reserved = images / "con"
    os.mkdir(_directory_target(reserved))
    (reserved / "data.txt").write_text("keep", encoding="utf-8")

    binding, created = service.place_server_layer(
        project=project,
        layer_id="layer-1",
        layer_name="Metal",
        image_directory=images,
        ssc_directory=None,
        prv_directory=None,
        maximum_frames=1,
    )

    stored = Path(project.source_project_dir) / "img" / "Metal"
    assert binding.mode is LayerSourceMode.MANAGED_COPY
    assert (stored / "frame_0.png").read_bytes() == b"frame"
    assert (stored / "con" / "data.txt").read_text(encoding="utf-8") == "keep"
    assert (images / "con" / "data.txt").is_file()
    assert created == (stored.resolve(),)


@pytest.mark.skipif(os.name != "nt", reason="reserved DOS device names only break Win32 paths")
def test_make_directory_and_remove_tree_handle_stem_extension_reserved_names(
    tmp_path: Path,
) -> None:
    """Windows also reserves stem+extension forms such as ``con.log`` (mkdir: WinError 267)."""
    target = tmp_path / "nested" / "con.log"
    _make_directory(target)
    (target / "file.txt").write_text("data", encoding="utf-8")
    assert os.path.isdir(_directory_target(target))

    remove_tree(target)
    assert not os.path.exists(_directory_target(target))
    assert os.path.isdir(_directory_target(tmp_path / "nested"))


def test_make_directory_exist_ok_contract(tmp_path: Path) -> None:
    """``_make_directory`` must match ``Path.mkdir(parents=True, exist_ok=...)`` on an existing path."""
    target = tmp_path / "new-dir"
    _make_directory(target)
    with pytest.raises(FileExistsError):
        _make_directory(target)
    _make_directory(target, exist_ok=True)

    blocker = tmp_path / "blocker"
    blocker.write_text("file", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _make_directory(blocker)
    with pytest.raises(FileExistsError):
        _make_directory(blocker, exist_ok=True)
