"""test_hub_embedded_service: test project layer lifecycle."""
from __future__ import annotations
from test_hub_embedded_service_parts.kraken_tempdir import kraken_tempdir
from pathlib import Path
from kraken_hub.composition import EmbeddedProjectService
from kraken_manager.domain.project import GridOrientation, LayerType
from kraken_manager.infrastructure.filesystem import SQLiteProjectionStore


class ProjectLayerLifecycleMixin:
    def test_project_and_layer_lifecycle_is_audited_temporal_and_rebuildable(self) -> None:
        with kraken_tempdir() as temporary:
            service = EmbeddedProjectService(Path(temporary))
            session = service.create_initial_account("owner", "Owner", "")
            project = service.create_project(
                principal=session.principal,
                name="Original",
                width=4,
                height=3,
                orientation=GridOrientation.Y_DOWN,
                idempotency_key="project",
            )
            layer = service.create_layer(
                principal=session.principal,
                project=project,
                name="Metal",
                layer_type=LayerType.METAL,
                order=1,
                idempotency_key="layer",
            )
            project = service.get_project(project.id)
            assert project is not None
            project = service.rename_project(
                principal=session.principal,
                project=project,
                name="Renamed",
                idempotency_key="rename-project",
            )
            renamed_at = service.history(project.id)[-1].recorded_at
            layer = service.rename_layer(
                principal=session.principal,
                project=project,
                layer=layer,
                name="M1",
                idempotency_key="rename-layer",
            )
            layer = service.reorder_layer(
                principal=session.principal,
                project=project,
                layer=layer,
                order=7,
                idempotency_key="reorder-layer",
            )
            layer = service.archive_layer(
                principal=session.principal,
                project=project,
                layer=layer,
                idempotency_key="archive-layer",
            )
            project = service.archive_project(
                principal=session.principal,
                project=project,
                idempotency_key="archive-project",
            )

            self.assertEqual((), service.list_projects())
            self.assertEqual("Renamed", service.get_project(project.id, as_of=renamed_at).name)
            self.assertEqual("archived", project.state.value)
            self.assertEqual("archived", layer.state.value)

            # The same command key is a no-op even with the stale revision supplied by the caller.
            self.assertEqual(
                project,
                service.archive_project(
                    principal=session.principal,
                    project=project,
                    idempotency_key="archive-project",
                ),
            )
            project = service.restore_project(
                principal=session.principal,
                project=project,
                idempotency_key="restore-project",
            )
            SQLiteProjectionStore(service.catalog_root, str(project.id)).destroy_cache()
            rebuilt = service.get_project(project.id)
            rebuilt_layer = service.list_layers(project.id, include_archived=True)[0]
            self.assertEqual(("Renamed", "active"), (rebuilt.name, rebuilt.state.value))
            self.assertEqual(("M1", 7, "archived"), (rebuilt_layer.name, rebuilt_layer.order, rebuilt_layer.state.value))
            self.assertIn("ProjectArchived", {item.event_type for item in service.activity_records()})

    def test_archive_layer_records_reason_in_event(self) -> None:
        with kraken_tempdir() as temporary:
            service = EmbeddedProjectService(Path(temporary))
            session = service.create_initial_account("owner", "Owner", "")
            project = service.create_project(
                principal=session.principal,
                name="Original",
                width=4,
                height=3,
                orientation=GridOrientation.Y_DOWN,
                idempotency_key="project",
            )
            layer = service.create_layer(
                principal=session.principal,
                project=project,
                name="Metal",
                layer_type=LayerType.METAL,
                order=0,
                idempotency_key="layer",
            )
            service.archive_layer(
                principal=session.principal,
                project=project,
                layer=layer,
                idempotency_key="archive-layer",
                reason="переработка разметки",
            )
            events = service.history(
                project.id, scope_id=str(layer.id), event_types=("LayerArchived",)
            )
            self.assertEqual(1, len(events))
            self.assertEqual("переработка разметки", events[0].payload["reason"])

    def test_archive_layer_without_reason_records_empty_string(self) -> None:
        with kraken_tempdir() as temporary:
            service = EmbeddedProjectService(Path(temporary))
            session = service.create_initial_account("owner", "Owner", "")
            project = service.create_project(
                principal=session.principal,
                name="Original",
                width=4,
                height=3,
                orientation=GridOrientation.Y_DOWN,
                idempotency_key="project",
            )
            layer = service.create_layer(
                principal=session.principal,
                project=project,
                name="Metal",
                layer_type=LayerType.METAL,
                order=0,
                idempotency_key="layer",
            )
            service.archive_layer(
                principal=session.principal,
                project=project,
                layer=layer,
                idempotency_key="archive-layer",
            )
            events = service.history(
                project.id, scope_id=str(layer.id), event_types=("LayerArchived",)
            )
            self.assertEqual(1, len(events))
            self.assertEqual("", events[0].payload["reason"])

    def test_restore_layer_returns_to_active(self) -> None:
        from kraken_manager.application.errors import ConflictError

        with kraken_tempdir() as temporary:
            service = EmbeddedProjectService(Path(temporary))
            session = service.create_initial_account("owner", "Owner", "")
            project = service.create_project(
                principal=session.principal,
                name="Original",
                width=4,
                height=3,
                orientation=GridOrientation.Y_DOWN,
                idempotency_key="project",
            )
            layer = service.create_layer(
                principal=session.principal,
                project=project,
                name="Metal",
                layer_type=LayerType.METAL,
                order=3,
                idempotency_key="layer",
            )
            archived = service.archive_layer(
                principal=session.principal,
                project=project,
                layer=layer,
                idempotency_key="archive-layer",
            )
            self.assertEqual((), service.list_layers(project.id))
            restored = service.restore_layer(
                principal=session.principal,
                project=project,
                layer=archived,
                idempotency_key="restore-layer",
            )
            self.assertEqual(("active", 3), (restored.state.value, restored.order))
            self.assertEqual((restored.id,), tuple(item.id for item in service.list_layers(project.id)))
            self.assertIn("LayerRestored", {item.event_type for item in service.activity_records()})
            with self.assertRaises(ConflictError):
                service.restore_layer(
                    principal=session.principal,
                    project=project,
                    layer=restored,
                    idempotency_key="restore-layer-again",
                )

    def test_rebuilt_projection_applies_restore(self) -> None:
        with kraken_tempdir() as temporary:
            service = EmbeddedProjectService(Path(temporary))
            session = service.create_initial_account("owner", "Owner", "")
            project = service.create_project(
                principal=session.principal,
                name="Original",
                width=4,
                height=3,
                orientation=GridOrientation.Y_DOWN,
                idempotency_key="project",
            )
            layer = service.create_layer(
                principal=session.principal,
                project=project,
                name="Metal",
                layer_type=LayerType.METAL,
                order=0,
                idempotency_key="layer",
            )
            archived = service.archive_layer(
                principal=session.principal,
                project=project,
                layer=layer,
                idempotency_key="archive-layer",
            )
            service.restore_layer(
                principal=session.principal,
                project=project,
                layer=archived,
                idempotency_key="restore-layer",
            )
            SQLiteProjectionStore(service.catalog_root, str(project.id)).destroy_cache()
            rebuilt = service.list_layers(project.id)[0]
            self.assertEqual("active", rebuilt.state.value)
