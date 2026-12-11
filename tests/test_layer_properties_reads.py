from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from kraken_hub.infrastructure.remote.parts.representation import RepresentationMixin
from kraken_hub.presentation.qt.manager_app import DesktopController
from kraken_manager.infrastructure.workspace_files import (
    WorkspaceFileService,
    WorkspaceRegistry,
    count_regular_files,
)
from kraken_manager.workspace import LayerFileBinding, LayerSourceMode


class _LayerOnlyService:
    """Fails on any read the layer properties dialog does not display."""

    def __init__(self, layer):
        self.layer = layer
        self.calls: list[str] = []

    def __getattr__(self, name):
        raise AssertionError(f"Layer properties must not call {name}()")

    def get_layer(self, project_id, layer_id, **_kwargs):
        self.calls.append("get_layer")
        return self.layer

    def layer_file_summary(self, project_id, layer_id):
        self.calls.append("layer_file_summary")
        return {"image_directory": "img", "ssc_directory": "", "prv_directory": "", "aux_directory": "",
                "mode": "external", "frame_count": 4, "file_count": 5, "conversion": {}}

    def history(self, project_id, **kwargs):
        self.calls.append(f"history:{kwargs.get('event_types')}")
        return ()

    def project_permissions(self, *_args):
        self.calls.append("project_permissions")
        return ()


def test_layer_properties_open_reads_only_the_selected_layer(qtbot):
    layer = SimpleNamespace(id="layer", project_id="project", name="M1", type=SimpleNamespace(value="metal"),
                            state=SimpleNamespace(value="active"), order=1, created_at=datetime.now(UTC))
    service = _LayerOnlyService(layer)
    host = object.__new__(DesktopController)
    host.service = service
    host._project_id = "project"
    host.session = SimpleNamespace(principal=object())
    snapshots = []
    host._open_properties = snapshots.append

    host._show_layer_properties("layer")

    assert service.calls == ["get_layer", "layer_file_summary", "history:('LayerCreated',)", "project_permissions"]
    properties = dict(snapshots[0].properties)
    assert properties["Известно кадров"] == 4
    assert properties["Количество файлов"] == 5


def test_remote_layer_file_summary_requests_only_the_summary_endpoint():
    requests = []

    class Client(RepresentationMixin):
        def _call(self, method, path, **_kwargs):
            requests.append((method, path))
            return {"binding": {"frame_count": 13000, "file_count": 13000}}

    summary = Client().layer_file_summary("project", "layer")

    assert requests == [("GET", "/api/v1/projects/project/layers/layer/files/summary")]
    assert summary == {"frame_count": 13000, "file_count": 13000}


def test_layer_file_summary_counts_frames_and_files_once_across_overlapping_directories(tmp_path: Path):
    images = tmp_path / "img"
    (images / "deep").mkdir(parents=True)
    for name in ("a.jpg", "b.jpg", "deep/c.jpg"):
        (images / name).write_bytes(b"x")
    registry = WorkspaceRegistry(tmp_path / "catalog")
    registry.save_layer("project", LayerFileBinding(
        layer_id="layer", layer_name="M1", mode=LayerSourceMode.EXTERNAL,
        image_directory=str(images), ssc_directory=str(images / "deep"), aux_directory=str(tmp_path / "missing"),
        frame_positions={"a.jpg": 0, "b.jpg": 1},
    ))

    summary = WorkspaceFileService(registry).layer_file_summary("project", "layer")

    assert summary["frame_count"] == 2
    assert summary["file_count"] == 3
    assert summary["mode"] == "external"


@pytest.mark.parametrize(
    ("relative_paths", "expected"),
    [
        (("img", "img/a.jpg"), 2),
        (("img/sub", "img"), 2),
        (("img/a.jpg",), 1),
        (("missing",), None),
        (("",), None),
    ],
)
def test_count_regular_files_deduplicates_nested_roots(tmp_path: Path, relative_paths, expected):
    (tmp_path / "img" / "sub").mkdir(parents=True)
    (tmp_path / "img" / "a.jpg").write_bytes(b"a")
    (tmp_path / "img" / "sub" / "b.jpg").write_bytes(b"b")
    paths = tuple(str(tmp_path / value) if value else "" for value in relative_paths)

    assert count_regular_files(paths) == expected
