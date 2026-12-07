"""File histories retain old and new review cycles without batch collapsing."""

from datetime import UTC, datetime, timedelta
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4
import os

import pytest
import sqlalchemy as sa

from kraken_hub.infrastructure.remote.parts.submit_plugin_job import SubmitPluginJobMixin
from kraken_hub.presentation.qt.parts.file_history import file_history_entries
from kraken_manager.domain.events import ActorSnapshot, EventEnvelope
from kraken_manager.domain.history_scope import scoped_history
from kraken_manager.domain.identity import Principal
from kraken_manager.infrastructure.postgres.event_store import PostgresEventStore, _event_values
from kraken_manager.presentation.qt.layer_management_parts.format_history_payload import _format_history_payload


@pytest.fixture
def lifecycle():
    project, series, frame, base, result, first, second = [str(uuid4()) for _ in range(7)]
    actor = ActorSnapshot.from_principal(Principal.local(subject="manager", display_name="Принимающий"))
    rows = []

    def add(kind, payload, stream):
        event = EventEnvelope.create(
            project_id=project,
            stream_id=stream,
            revision=len(rows) + 1,
            event_type=kind,
            payload=payload,
            actor=actor,
            recorded_at=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=len(rows)),
        )
        rows.append(event)

    add(
        "ArtifactVersionCreated",
        {"artifact_version_id": base, "series_id": series, "frame_id": frame},
        "artifact-series:" + series,
    )
    for batch, version in ((first, base), (second, result)):
        add(
            "ReviewBatchCreated",
            {
                "review_batch_id": batch,
                "assignee_name": "Проверяющий",
                "items": [{"frame_id": frame, "vector_version_id": version}],
            },
            "layer:layer",
        )
        add("ReviewBatchIssued", {"review_batch_id": batch}, "review-batch:" + batch)
        add("ReviewBatchReexported", {"review_batch_id": batch}, "review-batch:" + batch)
        add(
            "ReviewReturnCommitted",
            {
                "review_batch_id": batch,
                "comparisons": [
                    {
                        "frame_id": frame,
                        "status": "changed" if batch == first else "unchanged",
                        "expected_version_id": version,
                    },
                    {"frame_id": "other-frame", "status": "changed"},
                ],
            },
            "review-batch:" + batch,
        )
        if batch == first:
            add(
                "ArtifactVersionCreated",
                {
                    "artifact_version_id": result,
                    "series_id": series,
                    "frame_id": frame,
                    "parent_version_id": base,
                    "file_history": "batch",
                    "batch_key": batch,
                },
                "artifact-series:" + series,
            )
            add(
                "ReviewBatchAccepted",
                {"review_batch_id": batch, "candidate_version_ids": [result]},
                "review-batch:" + batch,
            )
    add("NoteCreated", {"references": {"series_id": series, "frame_id": frame}}, "note:linked")
    add("ReviewBatchIssued", {"review_batch_id": str(uuid4())}, "review-batch:unrelated")
    return SimpleNamespace(project=project, series=series, frame=frame, base=base, result=result, rows=rows)


@pytest.mark.parametrize("scope", ("series", "frame", "base"))
def test_scope_includes_legacy_review_lifecycle(lifecycle, scope):
    events = scoped_history(lifecycle.rows, getattr(lifecycle, scope))
    assert lifecycle.rows[2] in events
    assert lifecycle.rows[3] in events
    assert lifecycle.rows[6] in events
    assert lifecycle.rows[-1] not in events
    if scope != "base":
        assert lifecycle.rows[-2] in events


@pytest.mark.parametrize("scope", ("series", "frame", "base"))
@pytest.mark.parametrize("backend", ("sqlite", "postgres"))
def test_sql_history_scopes_before_pagination_and_type_filter(lifecycle, scope, backend, monkeypatch):
    import kraken_manager.infrastructure.postgres.event_store as module

    admin = None
    if backend == "postgres":
        url = os.environ.get("KRAKEN_TEST_POSTGRES_URL")
        if not url:
            pytest.skip("KRAKEN_TEST_POSTGRES_URL is not set")
        schema = "history_" + uuid4().hex
        admin = sa.create_engine(url)
        with admin.begin() as connection:
            connection.execute(sa.schema.CreateSchema(schema))
        engine = sa.create_engine(url, connect_args={"options": f"-csearch_path={schema}"})
    else:
        engine = sa.create_engine("sqlite://")
    store = PostgresEventStore(engine, create_schema_for_tests=True)
    decode = module._event_from_row
    monkeypatch.setattr(
        module,
        "_event_from_row",
        lambda row: decode(dict(row) | {"recorded_at": row["recorded_at"].replace(tzinfo=UTC)}),
    )
    with engine.begin() as connection:
        for position, event in enumerate(lifecycle.rows, start=1):
            connection.execute(sa.insert(store.events), _event_values(event) | {"position": position})
    try:
        selected = scoped_history(lifecycle.rows, getattr(lifecycle, scope))
        expected = [
            event.event_id for event in selected if event.event_type in ("ReviewBatchIssued", "ReviewBatchAccepted")
        ]
        position = 0
        found = []
        while page := store.list_project_events(
            lifecycle.project,
            after_position=position,
            limit=1,
            scope_id=getattr(lifecycle, scope),
            event_types=("ReviewBatchIssued", "ReviewBatchAccepted"),
        ):
            position, event = page[0]
            found.append(event.event_id)
        assert found == expected
        complete = store.list_project_events(lifecycle.project, scope_id=getattr(lifecycle, scope))
        assert [event.event_id for _, event in complete] == [event.event_id for event in selected]
        cutoff = lifecycle.rows[3].recorded_at
        historical = store.list_project_events(lifecycle.project, scope_id=getattr(lifecycle, scope), as_of=cutoff)
        assert [event.event_id for _, event in historical] == [
            event.event_id for event in selected if event.recorded_at <= cutoff
        ]
    finally:
        engine.dispose()
        if admin is not None:
            with admin.begin() as connection:
                connection.execute(sa.schema.DropSchema(schema, cascade=True))
            admin.dispose()


def test_remote_keeps_related_event_without_literal_scope():
    class Client(SubmitPluginJobMixin):
        def _call(self, method, path):
            return {
                "items": [
                    {
                        "event_type": "ReviewBatchIssued",
                        "event_id": "issue",
                        "recorded_at": "2026-01-01T00:00:00Z",
                        "payload": {"review_batch_id": "batch"},
                    }
                ]
            }

    assert [event.event_id for event in Client().history("project", scope_id="series")] == ["issue"]


def test_local_history_resolves_persisted_batches_with_generator_type_filter(lifecycle, tmp_path):
    from kraken_hub.composition.parts.plugin_jobs import PluginJobsMixin
    from kraken_manager.infrastructure.filesystem.event_store import FilesystemEventStore

    store = FilesystemEventStore(tmp_path, lifecycle.project)
    for event in lifecycle.rows:
        revision = store.current_revision(event.stream_id)
        store.append(event.stream_id, expected_revision=revision, events=(replace(event, revision=revision + 1),))
    service = PluginJobsMixin()
    service.catalog_root = tmp_path
    events = service.history(
        lifecycle.project, scope_id=lifecycle.series, event_types=(value for value in ("ReviewBatchIssued",))
    )
    assert [event.event_type for event in events] == ["ReviewBatchIssued", "ReviewBatchIssued"]
    assert all(str(event.event_id) != str(lifecycle.rows[-1].event_id) for event in events)


def test_file_entries_keep_provenance_repeat_and_unchanged(lifecycle):
    events = scoped_history(lifecycle.rows, lifecycle.series)
    versions = [
        SimpleNamespace(id=identifier, filename="frame.cif", created_at=lifecycle.rows[index].recorded_at)
        for identifier, index in ((lifecycle.base, 0), (lifecycle.result, 5))
    ]
    entries = file_history_entries(events, frame_id=lifecycle.frame, versions=versions)
    assert len(entries) == len(events)
    assert sum(entry.event_type == "ArtifactVersionCreated" for entry in entries) == 2
    assert sum(entry.event_type == "ReviewBatchIssued" for entry in entries) == 2
    assert sum(entry.event_type == "ReviewBatchReexported" for entry in entries) == 2
    unchanged = next(entry for entry in entries if entry.event_type == "ReviewReturnCommitted")
    assert unchanged.payload["review_result"] == "Без изменений"
    assert unchanged.payload["_linked_version_ids"] == (lifecycle.result,)
    text = _format_history_payload(unchanged.event_type, unchanged.payload)
    assert "Исполнитель: Проверяющий" in text
    assert "Выданная версия: frame.cif" in text
    assert "Результат возврата: Без изменений" in text
    accepted = next(entry for entry in entries if entry.event_type == "ReviewBatchAccepted")
    assert accepted.actor == "Принимающий"
    assert accepted.payload["_linked_version_ids"] == (lifecycle.base, lifecycle.result)


def test_file_card_opens_linked_versions(lifecycle, qtbot, tmp_path):
    from kraken_hub.presentation.qt.parts.show_frame_file_properties import ShowFrameFilePropertiesMixin
    from kraken_manager.presentation.qt import ObjectPropertiesDialog
    from PyQt6.QtGui import QFont, QFontDatabase
    from PyQt6.QtWidgets import QTabWidget

    version = SimpleNamespace(
        id=lifecycle.base,
        filename="frame.cif",
        size_bytes=5,
        sha256="abc",
        blob=b"12345",
        external=None,
        author_principal_id="author",
        created_at=lifecycle.rows[0].recorded_at,
        parent_version_id=None,
        tool_name="Contour",
        tool_version="1",
        parameters={},
    )
    controller = ShowFrameFilePropertiesMixin()
    result_version = SimpleNamespace(
        **(
            vars(version)
            | {"id": lifecycle.result, "parent_version_id": lifecycle.base, "created_at": lifecycle.rows[5].recorded_at}
        )
    )
    controller.service = SimpleNamespace(
        artifact_versions=lambda *_: (version, result_version),
        principal_names=lambda *_: {"author": "Author"},
        history=lambda *_args, **_kwargs: scoped_history(lifecycle.rows, lifecycle.series),
    )
    snapshots = []
    controller._open_properties = snapshots.append
    controller._show_frame_file_properties(
        "Вектор",
        SimpleNamespace(
            id=lifecycle.series,
            project_id=lifecycle.project,
            frame_id=lifecycle.frame,
            name="CIF",
            scope=SimpleNamespace(value="frame"),
        ),
        version,
    )
    snapshot = snapshots[0]
    issue = next(
        item
        for item in snapshot.history
        if item.event_type == "ReviewBatchIssued" and lifecycle.base in item.payload["_linked_version_ids"]
    )
    historical = snapshot.temporal_loader(issue)
    assert historical.versions[0]["_version"].id == lifecycle.base
    assert historical.version_actions[0][0] == "Выгрузить"
    dialog = ObjectPropertiesDialog(snapshot)
    font_file = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "arial.ttf")
    if os.path.isfile(font_file):
        font_id = QFontDatabase.addApplicationFont(font_file)
        families = QFontDatabase.applicationFontFamilies(font_id)
        assert families
        dialog.setFont(QFont(families[0], 10))
    qtbot.addWidget(dialog)
    dialog.resize(1250, 750)
    dialog.show()
    dialog.findChild(QTabWidget, "objectPropertiesTabs").setCurrentIndex(1)
    assert dialog.history_table.rowCount() == len(snapshot.history)
    texts = [dialog.history_table.item(row, 3).text() for row in range(dialog.history_table.rowCount())]
    assert any("Без изменений" in text for text in texts)
    assert any("Исполнитель: Проверяющий" in text for text in texts)
    screenshot = os.environ.get("KRAKEN_HISTORY_SCREENSHOT", str(tmp_path / "file-history.png"))
    assert dialog.grab().save(screenshot)


def test_in_memory_scope_resolves_batch_before_event_type_filter(lifecycle):
    from kraken_server.services import InMemoryServerServices

    service = InMemoryServerServices()
    service._projects[lifecycle.project] = {"name": "Project", "state": "active"}
    service._events[lifecycle.project] = [
        {
            "event_type": event.event_type,
            "event_id": str(event.event_id),
            "payload": event.payload,
            "stream_id": event.stream_id,
            "recorded_at": event.recorded_at.isoformat(),
        }
        for event in lifecycle.rows
    ]
    page = service.history(
        lifecycle.project, scope_id=lifecycle.series, event_types=("ReviewBatchIssued",), cursor=None, limit=1
    )
    assert len(page["items"]) == 1
    page2 = service.history(
        lifecycle.project,
        scope_id=lifecycle.series,
        event_types=("ReviewBatchIssued",),
        cursor=page["next_cursor"],
        limit=1,
    )
    assert len(page2["items"]) == 1 and page2["next_cursor"] is None
    assert page["items"][0]["event_id"] != page2["items"][0]["event_id"]
