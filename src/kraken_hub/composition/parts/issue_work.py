"""composition: issue performer work to removable media or a server folder."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from dataclasses import replace
from functools import wraps
from pathlib import Path

from kraken_manager.application.authorization import AuthorizationPolicy
from kraken_manager.application.errors import AuthorizationError
from kraken_manager.application.planned_work_issue import PlannedWorkIssue, authorize_planned_issue
from kraken_manager.application.work_order_lifecycle import record_work_order
from kraken_manager.infrastructure.work_package import (
    WorkIssueRequest,
    package_has_result,
    place_work_order,
    selection_from_coordinates,
)
from kraken_manager.domain.common import PerformerId, new_uuid
from kraken_manager.domain.identity import Permission, Principal
from kraken_manager.domain.project import RepresentationKind
from kraken_manager.domain.work_orders import WorkKind, WorkOrder, WorkOrderState, WorkPlacement
from kraken_manager.domain.work_reference import WorkReference
from kraken_manager.infrastructure.filesystem._codec import decode_model, encode_model
from kraken_manager.infrastructure.filesystem.layout import FileProjectLayout
from kraken_manager.infrastructure.filesystem.locking import ProjectFileLock


def _serialize_card_issue(method):
    """Hold the same card lock across review creation, file export and final registration."""
    @wraps(method)
    def issue(self, *, work_reference=None, **request):
        if work_reference is None:
            return method(self, **request)
        if not isinstance(work_reference, WorkReference) or work_reference.project_id != str(request["project_id"]):
            raise ValueError("Карточка не относится к выбранному проекту")
        layout = FileProjectLayout(self.catalog_root, work_reference.project_id)
        if not layout.descriptor_path.is_file():
            raise ValueError("Проект не найден")
        lock = ProjectFileLock(layout.staging_dir / "work-issue-locks" / work_reference.item_id)
        with lock.hold():
            return method(self, work_reference=work_reference, **request)
    return issue


class IssueWorkMixin:
    def plan_legacy_work_order_migration(self, *, principal, project_id):
        from kraken_manager.application.legacy_work_orders import plan_legacy_work_order_migration

        return plan_legacy_work_order_migration(uow_factory=self._uow(str(project_id)), profiles=self.profiles,
            principal=principal, project_id=project_id, encode=encode_model)

    def migrate_legacy_work_orders(self, *, principal, project_id, expected_plan_digest, idempotency_key):
        from kraken_manager.application.legacy_work_orders import migrate_legacy_work_orders

        return migrate_legacy_work_orders(uow_factory=self._uow(str(project_id)), profiles=self.profiles,
            principal=principal, project_id=project_id, encode=encode_model,
            expected_plan_digest=expected_plan_digest, idempotency_key=idempotency_key,
            commit=lambda unit: unit.commit_events_and_rebuild())

    def file_work_job_ids(self, project_id, job_ids):
        return self._projection(project_id).file_work_job_ids(project_id, job_ids)

    def work_orders(
        self, *, projects: Iterable[object] | None = None, assignee_ids: Iterable[object] | None = None,
        created_by_ids: Iterable[object] | None = None,
    ) -> tuple[WorkOrder, ...]:
        orders: dict[str, WorkOrder] = {}
        allowed = None if assignee_ids is None else {str(item) for item in assignee_ids}
        creators = None if created_by_ids is None else tuple(str(item) for item in created_by_ids)
        if (allowed is not None or creators is not None) and not allowed and not creators:
            return ()
        selected = self.list_projects(include_archived=True) if projects is None else projects
        identifiers = None if allowed is None else tuple(allowed)
        for project in selected:
            for order in self._projection(project.id).list_work_orders(
                project.id, assignee_ids=identifiers, created_by_ids=creators,
            ):
                orders[str(order.id)] = order
        return tuple(sorted(orders.values(), key=lambda item: (item.updated_at, item.id), reverse=True))

    @_serialize_card_issue
    def issue_work(
        self,
        *,
        principal: Principal,
        project_id: object,
        layer_id: object,
        kind: str,
        placement: str,
        assignee_id: object,
        coordinates: tuple[tuple[int, int], ...] = (),
        image_representation_id: str = "",
        vector_representation_id: str = "",
        instructions: str = "",
        due_at: datetime | None = None,
        destination_parent: Path | str | None = None,
        idempotency_key: str,
        transport: str | None = None,
        companion_representations: tuple[tuple[str, str], ...] | None = None,
        work_reference: WorkReference | None = None,
        progress=None,
    ) -> WorkOrder:
        project = self.get_project(project_id)
        if project is None:
            raise ValueError("Проект не найден")
        layer = self.get_layer(project.id, layer_id)
        if layer is None:
            raise ValueError("Слой не найден")
        planned = None
        issue_command = None
        if work_reference is None:
            self._authorize_work(principal, project)
        else:
            planned = PlannedWorkIssue(work_reference, str(layer.id), WorkKind(kind), str(assignee_id), tuple(coordinates))
            issue_command = {
                "reference": str(work_reference), "layer_id": str(layer.id), "kind": kind, "placement": placement,
                "assignee_id": str(assignee_id), "coordinates": coordinates,
                "image_representation_id": image_representation_id, "vector_representation_id": vector_representation_id,
                "instructions": instructions, "due_at": None if due_at is None else due_at.isoformat(),
                "destination_parent": None if destination_parent is None else str(destination_parent),
                "transport": transport, "companions": companion_representations,
            }
            with self._uow(str(project.id))() as unit:
                authorize_planned_issue(unit, project, planned, principal=principal,
                                        storage=self.profiles.get(project.storage_profile), performers=self.performers,
                                        idempotency_key=idempotency_key)
            for _, identifier in companion_representations or ():
                companion = self.get_representation(project.id, identifier)
                if companion is None or companion.project_id != project.id or companion.kind is not RepresentationKind.IMAGE:
                    raise ValueError("Дополнительные изображения должны относиться к выбранному проекту")
        existing = self._work_order_for_key(project.id, idempotency_key)
        if existing is not None:
            if planned is not None:
                self._record_work_order(principal, existing, idempotency_key, "issue", planned, issue_command)
            self._register_external_vector_job(principal, existing, planned)
            return existing
        performer = self.performers.get(PerformerId(str(assignee_id)))
        if performer is None or not performer.active:
            raise ValueError("Исполнитель не найден или архивирован")
        work_kind = WorkKind(kind)
        work_placement = WorkPlacement(placement)
        if work_kind is WorkKind.VECTOR_REVIEW:
            return self._issue_vector_review(
                principal=principal,
                project=project,
                layer=layer,
                placement=work_placement,
                assignee_id=str(assignee_id),
                coordinates=tuple(coordinates),
                image_representation_id=image_representation_id,
                vector_representation_id=vector_representation_id,
                instructions=instructions,
                due_at=due_at,
                destination_parent=None if destination_parent is None else Path(destination_parent),
                idempotency_key=idempotency_key,
                companion_representations=companion_representations,
                planned_issue=planned, issue_command=issue_command, progress=progress,
            )
        if work_kind is not WorkKind.TRAIN:
            image = self.get_representation(project.id, image_representation_id, layer_id=layer.id)
            if image is None or image.kind is not RepresentationKind.IMAGE:
                raise ValueError("Выберите репрезентацию изображений этого слоя")
        if work_kind is WorkKind.VECTORIZE and work_placement is WorkPlacement.EXTERNAL:
            target = (
                self.get_representation(project.id, vector_representation_id, layer_id=layer.id)
                if vector_representation_id else None
            )
            if vector_representation_id and (target is None or target.kind is not RepresentationKind.VECTOR):
                raise ValueError("Векторное представление не найдено в этом слое")
            if target is None:
                from kraken_manager.domain.layer_board import next_cif_representation_name

                representations = self.list_representations(project.id, layer.id)
                target_key = (
                    f"{planned.reference}:vector-target:{image.id}" if planned else f"{idempotency_key}:vector-target"
                )
                target = self.create_representation(
                    principal=principal, project=project, layer=layer,
                    name=next_cif_representation_name(
                        (item.name for item in representations if item.kind is RepresentationKind.VECTOR), image.name,
                    ),
                    kind=RepresentationKind.VECTOR, source_image_representation_id=image.id,
                    idempotency_key=target_key, active=planned is None,
                    **({"planned_issue": planned} if planned is not None else {}),
                )
            elif target.source_image_representation_id not in {None, image.id}:
                raise ValueError("Выбранные CIF принадлежат другим исходным изображениям")
            vector_representation_id = str(target.id)
        now = self.clock.now()
        companions = self._review_companion_plan(
            project.id,
            vector_representation_id,
            image_representation_id,
        ) if companion_representations is None else tuple(companion_representations)

        projection = self._projection(project.id)

        def active_version(series_id):
            return projection.get_active_artifact_version(series_id)

        def read_bytes(version_id: str) -> bytes:
            version = projection.get_artifact_version(version_id)
            if version is None or version.blob is None:
                raise ValueError("Файл не сохранён в проекте")
            return self.read_project_blob(project.id, version.sha256)

        def dataset():
            rows = self.artifact_version_catalog(project.id, "dataset", layer_id=layer.id)
            return rows[0][2] if rows else None

        def prepare_order(_projections):
            order = place_work_order(
                WorkIssueRequest(
                    project=project,
                    layer=layer,
                    kind=work_kind,
                    placement=work_placement,
                    assignee_id=str(assignee_id),
                    created_by=str(principal.id),
                    coordinates=tuple(coordinates),
                    image_representation_id=image_representation_id,
                    vector_representation_id=vector_representation_id,
                    instructions=instructions,
                    due_at=due_at,
                    destination_parent=None if destination_parent is None else Path(destination_parent),
                    server_directory_for=lambda order_id: self._server_work_directory(project.id, order_id),
                    idempotency_key=idempotency_key,
                    transport=transport,
                    remote=bool(getattr(self, "is_remote_project", lambda _value: False)(project.id)),
                    now=now,
                    companion_representations=companions,
                ),
                active_version=active_version,
                read_bytes=read_bytes,
                dataset_version=dataset,
            )
            if order.kind is WorkKind.VECTORIZE and order.transport == "files":
                order = replace(order, related_job_id=order.id)
            return order

        if planned is None:
            order = self._record_work_order(principal, prepare_order(projection), idempotency_key, "issue")
            self._register_external_vector_job(principal, order)
        else:
            def stage_job(unit, order):
                if order.kind is not WorkKind.VECTORIZE or order.transport != "files":
                    return
                try:
                    self._register_external_vector_job(principal, order, planned, unit=unit)
                except Exception:
                    # This package was exclusively created inside our project transaction.
                    # No order or job has been committed yet.
                    import shutil
                    from kraken_core.safe_files import ensure_regular_directory

                    shutil.rmtree(ensure_regular_directory(Path(order.destination)))
                    raise

            order = record_work_order(
                uow_factory=self._uow(str(project.id)), profiles=self.profiles, principal=principal,
                project_id=project.id, idempotency_key=idempotency_key, operation="issue-card",
                command=issue_command, planned_issue=planned, performers=self.performers,
                change=prepare_order, encode=encode_model, decode=decode_model,
                stage_related_job=stage_job,
            )
        return order

    def _register_external_vector_job(self, principal, order, planned_issue=None, *, unit=None) -> None:
        if order.kind is not WorkKind.VECTORIZE or order.transport != "files":
            return
        from kraken_manager.application.dto import CommandContext, SubmitPluginJobCommand
        from kraken_manager.application.plugin_jobs import SubmitPluginJobHandler
        from kraken_manager.domain.common import ArtifactVersionId, FrameId, PluginJobId, RepresentationId
        from kraken_manager.domain.workflows import PluginInputV1
        from kraken_manager.infrastructure.work_package import WorkPackagePluginGateway

        projections = unit.projections if unit is not None else self._projection(order.project_id)
        if projections.get_plugin_job(PluginJobId(order.id)) is not None:
            return
        # Issue is recoverable if interrupted between persisting the order and
        # registering the exported job. Retrying uses the same package and ID.
        gateway = WorkPackagePluginGateway(Path(order.destination))
        manifest = gateway.manifest
        if (manifest.job_id != order.id or manifest.project_id != str(order.project_id)
            or manifest.layer_id != str(order.layer_id)
            or manifest.target_representation_id != order.vector_representation_id):
            raise ValueError("Exported work package does not match its work order")
        SubmitPluginJobHandler(self._uow(str(order.project_id)), self.profiles, self.clock, gateway)(
            SubmitPluginJobCommand(
                context=CommandContext(actor=principal, idempotency_key=f"work-job:{order.id}"),
                project_id=order.project_id, layer_id=order.layer_id,
                target_representation_id=RepresentationId(order.vector_representation_id),
                selection=order.selection, capability=order.capability,
                inputs=tuple(PluginInputV1(
                    frame_id=FrameId(item.frame_id), artifact_version_id=ArtifactVersionId(item.artifact_version_id),
                    sha256=item.sha256, relative_path=item.relative_path,
                ) for item in manifest.inputs),
                parameters=manifest.parameters, job_id=PluginJobId(order.id),
            ), planned_issue=planned_issue, performers=self.performers, unit=unit,
        )

    def mark_work_running(self, order: WorkOrder, *, job_id: str = "", idempotency_key: str, principal=None) -> WorkOrder:
        return self._mutate_work_order(
            order, principal, idempotency_key, "start",
            lambda current: current.mark_running(job_id=job_id, at=self.clock.now()),
        )

    def cancel_work_order(self, order: WorkOrder, *, idempotency_key: str, principal=None) -> WorkOrder:
        if order.related_batch_id:
            from kraken_manager.application.errors import ConcurrencyError

            projection = self._projection(order.project_id)
            current = projection.get_work_order(order.id)
            if current is None:
                raise ValueError("Задание не найдено")
            if current.revision != order.revision and current.state is not WorkOrderState.CANCELLED:
                raise ConcurrencyError("Work order revision changed")
            batch = projection.get_review_batch(current.related_batch_id)
            if batch is None:
                raise ValueError("Пакет проверки не найден")
            actor = principal or self.identities.get(current.created_by)
            if actor is None:
                raise ValueError("Учётная запись не найдена")
            self.cancel_review_batch(principal=actor, batch=batch, idempotency_key=idempotency_key)
            cancelled = projection.get_work_order(order.id)
            if cancelled is None:
                raise ValueError("Задание не найдено после отмены")
            return cancelled
        return self._mutate_work_order(
            order, principal, idempotency_key, "cancel", lambda current: current.cancel(at=self.clock.now()),
        )

    def complete_work_order(self, order: WorkOrder, *, idempotency_key: str, principal=None) -> WorkOrder:
        from kraken_core.plugin_protocol import PluginResultManifest
        from kraken_core.safe_files import open_regular_read
        from kraken_manager.application.errors import ConcurrencyError
        from kraken_manager.domain.workflows import PluginJobState

        principal = principal or self.identities.get(order.created_by)
        verified_job_id = ""
        current = self._projection(order.project_id).get_work_order(order.id)
        if current is None:
            raise ValueError("Задание не найдено")
        if current.kind is WorkKind.VECTORIZE and current.transport == "files" and current.state not in {
            WorkOrderState.COMPLETED, WorkOrderState.CANCELLED,
        }:
            if principal is None or str(principal.id) != str(current.created_by):
                raise ValueError("Принять результат векторизации может автор выдачи задания. Передайте ему папку результата.")
            self._authorize_work(principal, self.get_project(current.project_id))
            if current.revision != order.revision:
                raise ConcurrencyError("Work order revision changed")
            destination = Path(current.destination)
            with open_regular_read(destination / "result.json", root=destination) as stream:
                result = PluginResultManifest.from_json(stream.read().decode("utf-8"))
            if result.job_id != current.related_job_id or result.job_id != current.id:
                raise ValueError("Результат не принадлежит этому заданию")
            imported = self.import_agent_result(
                principal=principal, result_payload=result.to_dict(), staging_root=destination.parent,
                job_directory=destination,
            )
            if imported.job.state is not PluginJobState.SUCCEEDED:
                raise ValueError("Результат задания ещё не импортирован полностью")
            verified_job_id = str(imported.job.id)

        def change(current):
            if current.kind is WorkKind.VECTOR_REVIEW:
                raise ValueError("Исправление векторов завершается принятием пакета проверки")
            if current.transport == "http":
                raise ValueError("Результат HTTP-задания возвращается из Contour в проект")
            if current.kind is WorkKind.VECTORIZE:
                if not verified_job_id or verified_job_id != current.related_job_id:
                    raise ValueError("Результат задания ещё не импортирован полностью")
                return current.complete(at=self.clock.now())
            if not package_has_result(Path(current.destination), current.kind):
                raise ValueError("В папке работы ещё нет файла результата")
            return current.complete(at=self.clock.now())
        return self._mutate_work_order(order, principal, idempotency_key, "complete", change)

    def _record_work_order(self, principal, order, key, operation, planned_issue=None, issue_command=None):
        return record_work_order(
            uow_factory=self._uow(str(order.project_id)), profiles=self.profiles, principal=principal,
            project_id=order.project_id, idempotency_key=key, operation="issue-card" if planned_issue else f"{operation}:{order.id}",
            command=issue_command or {"order_id": order.id}, planned_issue=planned_issue, performers=self.performers,
            change=lambda _projections: order, encode=encode_model, decode=decode_model,
        )

    def report_work_progress(self, order: WorkOrder, *, checked_frame_count: int, principal, idempotency_key: str):
        return self._mutate_work_order(
            order, principal, idempotency_key, "progress",
            lambda current: current.report_checked_frames(checked_frame_count, at=self.clock.now()),
            details={"checked_frame_count": checked_frame_count},
        )

    def _mutate_work_order(self, order, principal, key, operation, change, *, details=None):
        from kraken_manager.application.errors import ConcurrencyError
        # Preserve the local Python API used before principals were explicit.
        # Hub always passes the actual signed-in principal.
        principal = principal or self.identities.get(order.created_by)
        if principal is None:
            raise ValueError("Учётная запись не найдена")
        def checked(projections):
            current = projections.get_work_order(order.id)
            if current is None:
                raise ValueError("Задание не найдено")
            if current.revision != order.revision:
                raise ConcurrencyError("Work order revision changed")
            if current.state in {WorkOrderState.COMPLETED, WorkOrderState.CANCELLED}:
                raise ValueError("Задание уже закрыто")
            return change(current)
        return record_work_order(
            uow_factory=self._uow(str(order.project_id)), profiles=self.profiles, principal=principal,
            project_id=order.project_id, idempotency_key=key, operation=f"{operation}:{order.id}",
            command={"order_id": order.id, "revision": order.revision, **(details or {})},
            change=checked, encode=encode_model, decode=decode_model, performers=self.performers,
        )

    def _issue_vector_review(self, **kwargs) -> WorkOrder:
        from kraken_manager.infrastructure.work_package import external_package_directory, safe_folder_name

        project = kwargs["project"]
        layer = kwargs["layer"]
        placement: WorkPlacement = kwargs["placement"]
        coordinates = kwargs["coordinates"]
        selection = selection_from_coordinates(tuple(coordinates))
        selection.validate_bounds(width=project.width, height=project.height)
        now = self.clock.now()
        planned = kwargs.get("planned_issue")
        if placement is WorkPlacement.EXTERNAL:
            parent = kwargs["destination_parent"]
            if parent is None or not parent.is_dir():
                raise ValueError("Выберите каталог внешнего накопителя")
            if planned is None:
                destination = external_package_directory(
                    parent, project_name=project.name, kind=WorkKind.VECTOR_REVIEW, now=now
                )
                destination.rmdir()
        elif planned is None:
            destination = self._server_work_directory(project.id, new_uuid())
        batch = self.create_review_batch(
            principal=kwargs["principal"],
            project_id=project.id,
            layer_id=layer.id,
            image_representation_id=kwargs["image_representation_id"],
            vector_representation_id=kwargs["vector_representation_id"],
            coordinates=coordinates,
            assignee_id=kwargs["assignee_id"],
            instructions=kwargs["instructions"],
            due_at=kwargs["due_at"],
            idempotency_key=f"{kwargs['idempotency_key']}:review",
            **({"planned_issue": kwargs["planned_issue"]} if kwargs.get("planned_issue") else {}),
        )
        if planned is not None:
            destination = (
                parent / f"Проверка_{safe_folder_name(project.name)}_{batch.id}"
                if placement is WorkPlacement.EXTERNAL else self._server_work_directory(project.id, batch.id)
            )
            if batch.state.value == "issued":
                from kraken_manager.infrastructure.review import ReviewPackageReader

                manifest = ReviewPackageReader(self._review_keys().public_key).verify_files(destination)
                if manifest.batch_id != batch.id or manifest.package_id != batch.id:
                    raise ValueError("В каталоге находится другой пакет проверки")
        issued = self.export_review_batch(
            progress=kwargs.get("progress"),
            principal=kwargs["principal"],
            batch=batch,
            destination=destination,
            idempotency_key=f"{kwargs['idempotency_key']}:export",
            **({"planned_issue": kwargs["planned_issue"]} if kwargs.get("planned_issue") else {}),
        )
        companions = self._review_companion_plan(
            project.id,
            kwargs["vector_representation_id"],
            kwargs["image_representation_id"],
        ) if kwargs.get("companion_representations") is None else tuple(kwargs["companion_representations"])
        if companions:
            from kraken_manager.infrastructure.work_package import write_companion_images

            def active_version(series_id):
                return self._projection(project.id).get_active_artifact_version(series_id)

            def read_bytes(version_id: str) -> bytes:
                version = self.artifact_version(project.id, version_id)
                if version is None or version.blob is None:
                    raise ValueError("Файл не сохранён в проекте")
                return self.read_project_blob(project.id, version.sha256)

            write_companion_images(
                destination,
                project=project,
                companions=companions,
                selection=selection,
                active_version=active_version,
                read_bytes=read_bytes,
                resume=planned is not None, progress=kwargs.get("progress"),
            )
        order = WorkOrder.create(
            project_id=project.id,
            layer_id=layer.id,
            kind=WorkKind.VECTOR_REVIEW,
            placement=placement,
            assignee_id=kwargs["assignee_id"],
            created_by=kwargs["principal"].id,
            destination=str(destination),
            frame_count=len(tuple(selection.iter_coordinates())),
            selection=selection,
            instructions=kwargs["instructions"],
            due_at=kwargs["due_at"],
            transport="files",
            image_representation_id=kwargs["image_representation_id"],
            vector_representation_id=kwargs["vector_representation_id"],
            capability="frames.vectorize.v1",
            launch_mode="review-package",
            related_batch_id=str(issued.id),
            idempotency_key=kwargs["idempotency_key"],
            created_at=now,
        )
        return self._record_work_order(kwargs["principal"], order, kwargs["idempotency_key"], "issue",
                                       kwargs.get("planned_issue"), kwargs.get("issue_command"))

    def _review_companion_plan(self, project_id, vector_representation_id: str, primary_image_id: str):
        from kraken_manager.domain.layer_board import companion_export_plan, review_image_ids
        from kraken_manager.domain.project import RepresentationKind

        if not vector_representation_id:
            return ()
        ordered = review_image_ids(
            self.history(
                project_id,
                event_types=("LayerPipelineActionRequested",),
                scope_id=str(vector_representation_id),
            ),
            (str(vector_representation_id),),
        )
        names = {}
        layers = {}
        for identifier in ordered:
            representation = self.get_representation(project_id, identifier)
            if representation is None or representation.kind is not RepresentationKind.IMAGE:
                continue
            layer_id = str(representation.layer_id)
            if layer_id not in layers:
                layers[layer_id] = self.get_layer(project_id, layer_id)
            layer = layers[layer_id]
            if layer is not None:
                names[str(representation.id)] = (layer.name, representation.name)
        return companion_export_plan(ordered, primary_image_id=str(primary_image_id or ""), names_by_id=names)

    def _authorize_work(self, principal: Principal, project) -> None:
        with self._uow(str(project.id))() as unit:
            roles = unit.acl.roles_for(project.id, principal.id)
        try:
            AuthorizationPolicy().require(
                principal=principal,
                storage=self.profiles.get(project.storage_profile),
                permission=Permission.ASSIGN_WORK,
                roles=roles,
            )
        except AuthorizationError as exc:
            raise ValueError(str(exc)) from exc

    def _server_work_directory(self, project_id: object, order_id: str) -> Path:
        workspace = self.project_workspace(project_id)
        derived = getattr(workspace, "derived_project_dir", "") if workspace is not None else ""
        if derived and Path(derived).is_dir():
            return Path(derived) / "work-orders" / order_id
        return self.data_dir / "server-work" / str(project_id) / order_id

    def _work_order_for_key(self, project_id: object, idempotency_key: str) -> WorkOrder | None:
        if not idempotency_key:
            return None
        matches = self._projection(project_id).list_work_orders(project_id, idempotency_key=idempotency_key)
        return next(iter(matches), None)

    def _require_work_order(self, order: WorkOrder) -> WorkOrder:
        current = self._projection(order.project_id).get_work_order(order.id)
        if current is None:
            raise ValueError("Задание не найдено")
        if current.state in {WorkOrderState.COMPLETED, WorkOrderState.CANCELLED}:
            raise ValueError("Задание уже закрыто")
        return current
