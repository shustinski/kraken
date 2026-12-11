from datetime import UTC, datetime
from types import SimpleNamespace

from kraken_hub.presentation.qt.manager_app import DesktopController
from kraken_manager.domain.artifacts import ArtifactScope


def test_layer_properties_only_read_visible_metadata_before_tab_open(qtbot):
    calls = []
    layer = SimpleNamespace(id="layer", project_id="project", name="M2", type=SimpleNamespace(value="metal"),
                            state=SimpleNamespace(value="active"), order=2, created_at=datetime.now(UTC))
    created = SimpleNamespace(event_type="LayerCreated", payload={"layer_id":"layer"}, stream_id="layer:layer",
                              recorded_at=layer.created_at, actor=SimpleNamespace(display_name="Owner"))
    attachment = SimpleNamespace(id="attachment",layer_id="layer",scope=ArtifactScope.LAYER_ATTACHMENT,name="Note",archived=False)
    class Service:
        def get_layer(self, *_args, **_kwargs): return layer
        def layer_file_summary(self, *_args):
            calls.append("summary")
            return {"image_directory":"server-only", "ssc_directory":"", "prv_directory":"", "aux_directory":"",
                    "mode":"managed_copy", "frame_count":13000, "file_count":13000, "conversion":{}}
        def layer_file_binding(self, *_args): raise AssertionError("Full frame mapping must not be fetched")
        def history(self, project_id, **kwargs):
            calls.append(("history", kwargs))
            return (created,)
        def project_permissions(self, *_args): return ()
        def list_notes(self, *_args, **kwargs): calls.append(("notes",kwargs));return ()
        def list_artifact_series(self, *_args, **kwargs): calls.append(("series",kwargs));return (attachment,)
        def active_artifact_version(self,*_args): calls.append("active");return None
        def artifact_versions(self,*_args): calls.append("versions");return ()
    host = object.__new__(DesktopController)
    host.service=Service();host._project_id="project";host.session=SimpleNamespace(principal=object())
    snapshots=[];host._open_properties=snapshots.append
    host._show_layer_properties("layer")
    assert calls == ["summary", ("history", {"scope_id":"layer", "event_types":("LayerCreated",)})]
    snapshot=snapshots[0]
    assert dict(snapshot.properties)["Известно кадров"] == 13000
    assert snapshot.history == () and callable(snapshot.history_loader)
    assert snapshot.notes_loader() == ()
    assert calls[-1] == ("notes", {"layer_id":"layer"})
    files=snapshot.files_loader()
    assert len(files)==1 and files[0]["name"]=="Note"
    assert "versions" not in calls
    snapshot.versions_loader()
    assert calls[-1] == "versions"
