"""Periodic server work only loads latest relevant stream heads."""

from datetime import UTC
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
import sqlalchemy as sa

from kraken_manager.domain.events import ActorSnapshot, EventEnvelope
from kraken_manager.domain.identity import Principal
from kraken_manager.domain.project import ProjectState, StructureState
from kraken_manager.infrastructure.postgres.event_store import PostgresEventStore, _event_values
from kraken_server.persistent_services_parts.pipeline_execution import PipelineExecutionMixin
from kraken_server.persistent_services_parts.stitch_execution import StitchExecutionMixin


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, monkeypatch):
    if request.param == "postgres":
        url = os.environ.get("KRAKEN_TEST_POSTGRES_URL")
        if not url:
            pytest.skip("KRAKEN_TEST_POSTGRES_URL is not set")
        schema = "scheduler_reads_" + uuid4().hex
        admin = sa.create_engine(url, connect_args={"connect_timeout": 5})
        with admin.begin() as connection:
            connection.execute(sa.schema.CreateSchema(schema))
        engine = sa.create_engine(url, connect_args={"options": f"-csearch_path={schema}", "connect_timeout": 5})

        def cleanup():
            engine.dispose()
            with admin.begin() as connection:
                connection.execute(sa.schema.DropSchema(schema, cascade=True))
            admin.dispose()

        request.addfinalizer(cleanup)
    else:
        engine = sa.create_engine("sqlite://")
        request.addfinalizer(engine.dispose)
    events = PostgresEventStore(engine, create_schema_for_tests=True)
    principal = Principal.local(subject="owner", display_name="Owner")
    position = 0

    def append(project_id, stream, revision, event_type, payload):
        nonlocal position
        position += 1
        event = EventEnvelope.create(
            project_id=project_id,
            stream_id=stream,
            revision=revision,
            event_type=event_type,
            payload=payload,
            actor=ActorSnapshot.from_principal(principal),
        )
        with engine.begin() as connection:
            connection.execute(sa.insert(events.events), _event_values(event) | {"position": position})

    import kraken_manager.infrastructure.postgres.event_store as module

    decoded = []
    original = module._event_from_row

    def decode(row):
        decoded.append((row["stream_id"], row["revision"]))
        timestamp = row["recorded_at"]
        return original(dict(row) | {"recorded_at": timestamp if timestamp.tzinfo else timestamp.replace(tzinfo=UTC)})

    monkeypatch.setattr(module, "_event_from_row", decode)
    return events, append, decoded


def test_latest_workflows_filter_after_head_selection_and_ignore_other_event_types(store):
    events, append, decoded = store
    project_id = str(uuid4())
    streams = {}
    for status in ("running", "paused", "completed", "failed", "stale", "cancelling", "draft", "cancelled"):
        stream = "layer-pipeline:" + str(uuid4())
        streams[status] = stream
        append(project_id, stream, 1, "LayerPipelineWorkflowV1", {"workflow": {"status": "running"}})
        append(project_id, stream, 2, "LayerPipelineWorkflowV1", {"workflow": {"status": status}})
        # UI board actions share the stream but do not replace its workflow snapshot.
        append(project_id, stream, 3, "LayerPipelineActionRequested", {"action": "unrelated"})
    append(project_id, "unrelated:" + str(uuid4()), 1, "LayerPipelineWorkflowV1", {"workflow": {"status": "running"}})
    result = events.latest_pipeline_workflows()
    wanted = {streams[status] for status in ("running", "paused", "completed", "failed", "stale", "cancelling")}
    assert {event.stream_id for event in result} == wanted
    assert set(decoded) == {(stream, 2) for stream in wanted}


def _physical_snapshot(project_id, revision, state=None):
    from kraken_manager.domain.multilayer import ArtifactAnchor, CoordinateCalibration, MultilayerModel, PhysicalLayer
    from kraken_manager.domain.project import LayerType
    from kraken_manager.domain.stitch_plan import LayerStitchRevision, StitchRender, TilePlacement

    if state is None:
        return MultilayerModel(project_id, revision=revision).to_dict()
    layer_id, frame_id, stitch_id = (str(uuid4()) for _ in range(3))
    tile = TilePlacement(
        frame_id,
        CoordinateCalibration(layer_id, 1, ArtifactAnchor(str(uuid4()), "a" * 64), (1e-6, 1e-6)),
        4,
        4,
        "reference",
        affine=(1, 0, 0, 0, 1, 0),
    )
    plan = LayerStitchRevision(stitch_id, 1, 1, layer_id, ArtifactAnchor(str(uuid4()), "b" * 64), frame_id, (tile,))
    render = StitchRender(
        str(uuid4()),
        stitch_id,
        1,
        "{}",
        state=state,
        output=ArtifactAnchor(str(uuid4()), "c" * 64) if state == "imported" else None,
        receipt_sha256="d" * 64 if state == "imported" else None,
    )
    model = MultilayerModel(
        project_id,
        revision=revision,
        stack_revision=1,
        layers=(PhysicalLayer(layer_id, LayerType.METAL, 0, 0),),
        stitches=(plan,),
        stitch_renders=(render,),
    )
    payload = model.to_dict()
    assert MultilayerModel.from_dict(payload) == model
    return payload


def test_stitch_projects_use_latest_model_and_keep_terminal_reconciliation(store):
    events, append, decoded = store
    wanted = set()
    for state in ("requested", "imported", "failed", "cancelled"):
        project_id = str(uuid4())
        wanted.add(project_id)
        append(project_id, "multilayer:" + project_id, 1, "MultilayerModelChangedV1", _physical_snapshot(project_id, 1))
        append(
            project_id,
            "multilayer:" + project_id,
            2,
            "MultilayerModelChangedV1",
            _physical_snapshot(project_id, 2, state),
        )
    cleared = str(uuid4())
    append(cleared, "multilayer:" + cleared, 1, "MultilayerModelChangedV1", _physical_snapshot(cleared, 1, "requested"))
    append(cleared, "multilayer:" + cleared, 2, "MultilayerModelChangedV1", _physical_snapshot(cleared, 2))
    empty = str(uuid4())
    append(empty, "multilayer:" + empty, 1, "MultilayerModelChangedV1", _physical_snapshot(empty, 1))
    append(empty, "unrelated:" + empty, 1, "MultilayerModelChangedV1", _physical_snapshot(empty, 1, "requested"))
    assert set(events.stitch_project_ids()) == wanted
    assert decoded == []  # candidate query transfers identifiers, not physical-model snapshots


def forbidden(*_args, **_kwargs):
    raise AssertionError("Unscoped scheduler read")


def test_pipeline_cycle_keeps_archive_filters_and_isolates_failed_ticks(caplog):
    service = PipelineExecutionMixin()
    service._submit_plugin_job = object()
    rows = [
        SimpleNamespace(project_id=p, stream_id="layer-pipeline:" + layer, payload={"workflow": {"actor_id": "owner"}})
        for p, layer in [
            ("active", "good"),
            ("active", "failed"),
            ("active", "completed"),
            ("archived", "hidden"),
            ("active", "archived-layer"),
            ("active", "missing"),
            ("active", "wrong-project"),
        ]
    ]
    service.events = SimpleNamespace(latest_pipeline_workflows=lambda: rows, load_stream=forbidden)
    service.list_projects = forbidden
    layers = {
        name: SimpleNamespace(project_id="active", state=StructureState.ACTIVE)
        for name in ("good", "failed", "completed")
    }
    layers["archived-layer"] = SimpleNamespace(project_id="active", state=StructureState.ARCHIVED)
    layers["wrong-project"] = SimpleNamespace(project_id="other", state=StructureState.ACTIVE)
    service.projections = SimpleNamespace(
        list_layers=forbidden,
        get_project=lambda p: SimpleNamespace(state=ProjectState.ARCHIVED if p == "archived" else ProjectState.ACTIVE),
        get_layer=layers.get,
    )
    service._actor = lambda actor: actor
    calls = []

    def tick(project_id, layer_id, *, principal):
        calls.append((project_id, layer_id, principal))
        if layer_id == "failed":
            raise ValueError("controlled tick failure")

    service._layer_runtime = lambda: SimpleNamespace(tick=tick)
    assert service.run_pipeline_cycle() == 2
    assert calls == [("active", "good", "owner"), ("active", "failed", "owner"), ("active", "completed", "owner")]
    assert "controlled tick failure" in caplog.text


def test_stitch_cycle_keeps_archived_and_terminal_candidates_without_listing_projects(caplog):
    service = StitchExecutionMixin()
    service.agent_gateway = SimpleNamespace(submit_stitch=object())
    service.events = SimpleNamespace(
        stitch_project_ids=lambda: ("archived", "imported", "failed-dispatch", "cancelled")
    )
    service.projections = SimpleNamespace(list_projects=forbidden)
    calls = []

    def dispatch(project_id):
        calls.append(project_id)
        if project_id == "failed-dispatch":
            raise ValueError("controlled dispatch failure")

    service.dispatch_stitch_project = dispatch
    assert service.run_stitch_cycle() == 3
    assert calls == ["archived", "imported", "failed-dispatch", "cancelled"]
    assert "controlled dispatch failure" in caplog.text
