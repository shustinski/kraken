"""test_hub_embedded_service: test backup restore requires."""
from __future__ import annotations
from test_hub_embedded_service_parts.kraken_tempdir import kraken_tempdir
from pathlib import Path
from kraken_hub.composition import EmbeddedProjectService
from kraken_manager.domain.identity import ProjectRole
from kraken_manager.domain.project import GridOrientation, LayerType, RepresentationKind
from kraken_manager.infrastructure.filesystem import SQLiteProjectionStore


class BackupRestoreRequiresMixin:
    def test_only_one_active_cif_across_image_sources_survives_rebuild(self) -> None:
        with kraken_tempdir() as temporary:
            service = EmbeddedProjectService(Path(temporary))
            session = service.create_initial_account("owner", "Owner", "")
            project = service.create_project(
                principal=session.principal, name="CIF", width=1, height=1,
                orientation=GridOrientation.Y_DOWN, idempotency_key="project",
            )
            layer = service.create_layer(
                principal=session.principal, project=project, name="M", layer_type=LayerType.METAL,
                order=1, idempotency_key="layer",
            )

            def create(name, kind, **options):
                return service.create_representation(
                    principal=session.principal, project=project, layer=layer, name=name,
                    kind=kind, idempotency_key=name, **options,
                )

            def active_vectors():
                return [
                    item for item in service.list_representations(project.id, layer.id)
                    if item.kind is RepresentationKind.VECTOR and item.active
                ]

            image_a = create("Image A", RepresentationKind.IMAGE)
            image_b = create("Image B", RepresentationKind.IMAGE)
            cif_a = create("CIF A", RepresentationKind.VECTOR, source_image_representation_id=image_a.id)
            self.assertTrue(cif_a.active)
            cif_b = create("CIF B", RepresentationKind.VECTOR, source_image_representation_id=image_b.id, active=True)
            self.assertEqual([cif_b.id], [item.id for item in active_vectors()])

            cif_a = next(item for item in service.list_representations(project.id, layer.id) if item.id == cif_a.id)
            cif_a = service.activate_representation(
                principal=session.principal, project=project, layer=service.list_layers(project.id)[0],
                representation=cif_a, idempotency_key="activate-a",
            )
            self.assertEqual([cif_a.id], [item.id for item in active_vectors()])
            service.archive_representation(
                principal=session.principal, project=project, layer=service.list_layers(project.id)[0],
                representation=cif_a, idempotency_key="archive-a",
            )
            self.assertEqual([cif_b.id], [item.id for item in active_vectors()])
            SQLiteProjectionStore(service.catalog_root, str(project.id)).destroy_cache()
            service = EmbeddedProjectService(Path(temporary))
            self.assertEqual([cif_b.id], [item.id for item in active_vectors()])

    def test_backup_restore_requires_explicit_ownership_on_new_workstation(self) -> None:
        with kraken_tempdir() as temporary:
            root = Path(temporary)
            source_service = EmbeddedProjectService(root / "source-data")
            source_owner = source_service.create_initial_account(
                "source-owner",
                "Source Owner",
                "",
            )
            project = source_service.create_project(
                principal=source_owner.principal,
                name="Portable",
                width=1,
                height=1,
                orientation=GridOrientation.Y_DOWN,
                idempotency_key="project",
            )
            bundle = root / "bundle"
            source_service.export_backup(
                project.id,
                bundle,
                principal=source_owner.principal,
            )

            restored_service = EmbeddedProjectService(root / "restored-data")
            new_owner = restored_service.create_initial_account(
                "new-owner",
                "New Owner",
                "",
            )
            with self.assertRaisesRegex(ValueError, "принятие проекта"):
                restored_service.import_backup(
                    bundle,
                    principal=new_owner.principal,
                    take_ownership=False,
                )

            restored = restored_service.import_backup(
                bundle,
                principal=new_owner.principal,
                take_ownership=True,
            )
            self.assertEqual(project.id, restored.id)
            self.assertEqual(
                frozenset({ProjectRole.MAINTAINER}),
                restored_service.project_roles(
                    restored.id,
                    new_owner.principal.id,
                ),
            )

    def test_representation_lifecycle_switches_active_variant_and_rebuilds(self) -> None:
        with kraken_tempdir() as temporary:
            service = EmbeddedProjectService(Path(temporary))
            session = service.create_initial_account("owner", "Owner", "")
            project = service.create_project(
                principal=session.principal, name="R", width=1, height=1,
                orientation=GridOrientation.Y_DOWN, idempotency_key="p",
            )
            layer = service.create_layer(
                principal=session.principal, project=project, name="M", layer_type=LayerType.METAL,
                order=1, idempotency_key="l",
            )
            project = service.get_project(project.id)
            assert project is not None
            first = service.create_representation(
                principal=session.principal, project=project, layer=layer, name="A",
                kind=RepresentationKind.IMAGE, idempotency_key="a", active=True,
            )
            layer = service.list_layers(project.id)[0]
            second = service.create_representation(
                principal=session.principal, project=project, layer=layer, name="B",
                kind=RepresentationKind.IMAGE, idempotency_key="b", active=False,
            )
            layer = service.list_layers(project.id)[0]
            first = service.rename_representation(
                principal=session.principal, project=project, layer=layer,
                representation=first, name="Original", idempotency_key="rename",
            )
            layer = service.list_layers(project.id)[0]
            first = service.update_representation_note(
                principal=session.principal, project=project, layer=layer,
                representation=first, note="source scan", idempotency_key="note",
            )
            layer = service.list_layers(project.id)[0]
            second = service.activate_representation(
                principal=session.principal, project=project, layer=layer,
                representation=second, idempotency_key="activate",
            )
            values = service.list_representations(project.id, layer.id)
            first = next(item for item in values if item.id == first.id)
            self.assertFalse(first.active)
            self.assertTrue(second.active)
            layer = service.list_layers(project.id)[0]
            service.archive_representation(
                principal=session.principal, project=project, layer=layer,
                representation=first, idempotency_key="archive",
            )
            SQLiteProjectionStore(service.catalog_root, str(project.id)).destroy_cache()
            rebuilt = service.list_representations(project.id, layer.id)
            self.assertEqual(("B",), tuple(item.name for item in rebuilt))
