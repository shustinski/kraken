"""composition: create representation."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from kraken_core.safe_files import ensure_regular_directory
from kraken_manager.application.dto import (
    ActivateRepresentationCommand,
    ArchiveRepresentationCommand,
    CommandContext,
    CreateLayerCommand,
    CreateRepresentationCommand,
    DeactivateRepresentationCommand,
    RenameRepresentationCommand,
    UpdateRepresentationNoteCommand,
)
from kraken_manager.application.imports import (
    ImportIssue,
    ImportMappingMode,
    ImportPlan,
    ImportPlanner,
    ImportSource,
    import_source_suffixes,
)
from kraken_manager.workspace import (
    DerivedRun,
)
from kraken_manager.domain.common import (
    LayerId,
    ProjectId,
    new_uuid,
)
from kraken_manager.domain.identity import (
    Principal,
)
from kraken_manager.domain.project import (
    Layer,
    LayerType,
    Project,
    Representation,
    RepresentationKind,
    RepresentationPurpose,
)


class CreateRepresentationMixin:
    def fail_derived_run(
        self,
        *,
        principal: Principal,
        project_id: ProjectId | str,
        run_id: str,
        error: str,
    ) -> DerivedRun:
        failed = self.workspace_files.fail_run(
            project_id=str(project_id),
            run_id=run_id,
            error=error,
        )
        self._record_workspace_event(
            principal=principal,
            project_id=project_id,
            stream_id=f"derived-run:{failed.run_id}",
            event_type="DerivedRunFailedV1",
            payload={
                "run_id": failed.run_id,
                "layer_id": failed.layer_id,
                "kind": failed.kind.value,
                "state": failed.state.value,
                "plugin_id": failed.plugin_id,
                "operation": failed.operation,
                "error": str(error)[:10_000],
            },
            idempotency_key=f"derived-run:{failed.run_id}:failed",
        )
        return failed

    def create_layer(
        self,
        *,
        principal: Principal,
        project: Project,
        name: str,
        layer_type: LayerType,
        order: int,
        idempotency_key: str,
        layer_id: LayerId | str | None = None,
    ) -> Layer:
        command = CreateLayerCommand(
            context=CommandContext(actor=principal, idempotency_key=idempotency_key),
            project_id=project.id,
            name=name,
            type=layer_type,
            order=order,
            expected_project_revision=project.revision,
            layer_id=LayerId(str(layer_id)) if layer_id is not None else LayerId(new_uuid()),
        )
        return self._commands(str(project.id)).execute(command)

    def create_representation(
        self,
        *,
        principal: Principal,
        project: Project,
        layer: Layer,
        name: str,
        kind: RepresentationKind,
        idempotency_key: str,
        note: str = "",
        source: str | None = None,
        source_image_representation_id=None,
        active: bool = False,
        purpose: RepresentationPurpose = RepresentationPurpose.SOURCE,
        planned_issue=None,
    ) -> Representation:
        current_layer = self.get_layer(project.id, layer.id)
        if current_layer is None:
            raise ValueError("Layer is no longer available")
        command = CreateRepresentationCommand(
            context=CommandContext(actor=principal, idempotency_key=idempotency_key),
            project_id=project.id,
            layer_id=current_layer.id,
            name=name,
            kind=kind,
            expected_layer_revision=current_layer.revision,
            note=note,
            source=source,
            source_image_representation_id=source_image_representation_id,
            active=active,
            purpose=purpose,
        )
        if planned_issue is not None:
            from kraken_manager.application.use_cases import CreateRepresentationHandler

            return CreateRepresentationHandler(self._uow(str(project.id)), self.profiles, self.clock)(
                command, planned_issue=planned_issue, performers=self.performers,
            )
        return self._commands(str(project.id)).execute(command)

    def rename_representation(
        self, *, principal: Principal, project: Project, layer: Layer,
        representation: Representation, name: str, idempotency_key: str
    ) -> Representation:
        return self._commands(str(project.id)).execute(
            RenameRepresentationCommand(
                CommandContext(actor=principal, idempotency_key=idempotency_key),
                project.id, layer.id, representation.id, name, layer.revision, representation.revision,
            )
        )

    def update_representation_note(
        self, *, principal: Principal, project: Project, layer: Layer,
        representation: Representation, note: str, idempotency_key: str
    ) -> Representation:
        return self._commands(str(project.id)).execute(
            UpdateRepresentationNoteCommand(
                CommandContext(actor=principal, idempotency_key=idempotency_key),
                project.id, layer.id, representation.id, note, layer.revision, representation.revision,
            )
        )

    def activate_representation(
        self, *, principal: Principal, project: Project, layer: Layer,
        representation: Representation, idempotency_key: str
    ) -> Representation:
        return self._commands(str(project.id)).execute(
            ActivateRepresentationCommand(
                CommandContext(actor=principal, idempotency_key=idempotency_key),
                project.id, layer.id, representation.id, layer.revision, representation.revision,
            )
        )

    def deactivate_representation(
        self, *, principal: Principal, project: Project, layer: Layer,
        representation: Representation, idempotency_key: str
    ) -> Representation:
        return self._commands(str(project.id)).execute(
            DeactivateRepresentationCommand(
                CommandContext(actor=principal, idempotency_key=idempotency_key),
                project.id,
                layer.id,
                representation.id,
                layer.revision,
                representation.revision,
            )
        )

    def archive_representation(
        self, *, principal: Principal, project: Project, layer: Layer,
        representation: Representation, idempotency_key: str
    ) -> Representation:
        return self._commands(str(project.id)).execute(
            ArchiveRepresentationCommand(
                CommandContext(actor=principal, idempotency_key=idempotency_key),
                project.id, layer.id, representation.id, layer.revision, representation.revision,
            )
        )

    def plan_import_directory(
        self,
        *,
        project: Project,
        directory: Path | str,
        mode: ImportMappingMode = ImportMappingMode.XY_FILENAME,
        regex: str | None = None,
        kind: RepresentationKind = RepresentationKind.IMAGE,
        bdt_path: Path | str | None = None,
    ) -> ImportPlan:
        root = ensure_regular_directory(directory)
        suffixes = import_source_suffixes(kind)
        bdt_mapping = None
        if mode is ImportMappingMode.BDT:
            from kraken_manager.domain.bdt import parse_bdt

            if bdt_path is None or not str(bdt_path).strip():
                raise ValueError("Файл раскладки BDT не указан")
            document = parse_bdt(Path(bdt_path).read_bytes())
            if not document.valid:
                return ImportPlan(
                    width=project.width,
                    height=project.height,
                    items=(),
                    issues=tuple(
                        ImportIssue("bdt_parse", f"Строка {error.line}: {error.message}", True)
                        for error in document.errors
                    ),
                    total_bytes=0,
                    missing_coordinates=0,
                )
            bdt_mapping = document.mapping()
        sources: list[ImportSource] = []
        ignored = 0
        for path in sorted(root.iterdir(), key=lambda item: item.name.casefold()):
            if not path.is_file():
                continue
            if path.suffix.casefold() in suffixes:
                sources.append(ImportSource(str(path), path.name, path.stat().st_size))
            else:
                ignored += 1
        plan = ImportPlanner().plan(
            width=project.width,
            height=project.height,
            sources=tuple(sources),
            mode=mode,
            regex=regex,
            bdt=bdt_mapping,
        )
        label = (
            "vector files (CIF)"
            if kind is RepresentationKind.VECTOR
            else "frame images (JPG, JPEG, PNG or BMP)"
        )
        issues = list(plan.issues)
        if not sources:
            issues.append(
                ImportIssue("no_import_sources", f"No {label} were found in the folder", True)
            )
        elif ignored:
            issues.append(
                ImportIssue("ignored_files", f"Ignored {ignored} file(s) that are not {label}", False)
            )
        if issues != list(plan.issues):
            plan = replace(plan, issues=tuple(issues))
        return plan
