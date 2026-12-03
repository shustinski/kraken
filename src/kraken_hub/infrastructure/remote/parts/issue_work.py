"""remote_client: issue and track performer work."""

from __future__ import annotations

import urllib.parse
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path

from kraken_manager.infrastructure.work_package import (
    WorkIssueRequest,
    external_package_directory,
    place_work_order,
)
from kraken_manager.domain.common import PerformerId
from kraken_manager.domain.identity import Principal
from kraken_manager.domain.work_orders import WorkKind, WorkOrder, WorkPlacement
from kraken_manager.infrastructure.filesystem._codec import decode_model, encode_model


class IssueWorkMixin:
    def plan_legacy_work_order_migration(self, *, principal, project_id):
        return self._call("GET", f"/api/v1/projects/{project_id}/work-orders/legacy-migration")

    def migrate_legacy_work_orders(self, *, principal, project_id, expected_plan_digest, idempotency_key):
        return self._call("POST", f"/api/v1/projects/{project_id}/work-orders/legacy-migration",
            payload={"expected_plan_digest": expected_plan_digest}, idempotency_key=idempotency_key,
            timeout=max(180, self._http.timeout))

    def _work_order_by_id(self, project_id, order_id):
        query = urllib.parse.urlencode({"order_id": str(order_id)})
        payload = self._call("GET", f"/api/v1/projects/{project_id}/work-orders?{query}")
        # Older servers ignore the query parameter; verify the returned identity before recovery.
        return next((decode_model(WorkOrder, row) for row in payload["items"]
                     if str(row["id"]) == str(order_id) and str(row["project_id"]) == str(project_id)), None)

    def file_work_job_ids(self, project_id, job_ids):
        requested = sorted(set(job_ids))
        found = set()
        for offset in range(0, len(requested), 80):
            batch = requested[offset:offset + 80]
            query = urllib.parse.urlencode({"file_job_id": batch}, doseq=True)
            reply = self._call("GET", f"/api/v1/projects/{project_id}/work-orders?{query}")
            if "job_ids" in reply:
                found.update(reply["job_ids"])
            else:  # Older servers return the work-order collection.
                found.update(order["related_job_id"] for order in reply["items"]
                             if order.get("transport") == "files" and order.get("related_job_id") in batch)
        return frozenset(found)

    def work_orders(
        self, *, projects: Iterable[object] | None = None, assignee_ids: Iterable[object] | None = None
    ) -> tuple[WorkOrder, ...]:
        orders: list[WorkOrder] = []
        assignees = None if assignee_ids is None else tuple(str(item) for item in assignee_ids)
        if assignees is not None and not assignees:
            return ()
        selected = self.list_projects(include_archived=True) if projects is None else projects
        for project in selected:
            query = "" if not assignees else "?" + urllib.parse.urlencode([("assignee_id", item) for item in assignees])
            payload = self._call("GET", f"/api/v1/projects/{project.id}/work-orders{query}")
            items = payload.get("items", ()) if isinstance(payload, Mapping) else ()
            orders.extend(decode_model(WorkOrder, item) for item in items if isinstance(item, Mapping))
        return tuple(sorted(orders, key=lambda item: (item.updated_at, item.id), reverse=True))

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
    ) -> WorkOrder:
        work_placement = WorkPlacement(placement)
        if WorkKind(kind) is WorkKind.VECTORIZE and work_placement is WorkPlacement.EXTERNAL:
            raise ValueError("Для серверного проекта векторизация доступна по HTTP. Выберите размещение на сервере.")
        companions = (
            self._review_companion_plan(project_id, vector_representation_id, image_representation_id)
            if companion_representations is None
            else tuple(companion_representations)
        )
        body = {
            "layer_id": str(layer_id),
            "kind": WorkKind(kind).value,
            "placement": work_placement.value,
            "assignee_id": str(assignee_id),
            "coordinates": [[int(x), int(y)] for x, y in coordinates],
            "image_representation_id": image_representation_id,
            "vector_representation_id": vector_representation_id,
            "instructions": instructions,
            "due_at": None if due_at is None else due_at.isoformat(),
            "transport": transport,
            "companion_representations": [
                {"folder": folder, "representation_id": representation_id}
                for folder, representation_id in companions
            ],
        }
        if work_placement is WorkPlacement.SERVER:
            payload = self._call(
                "POST",
                f"/api/v1/projects/{project_id}/work-orders",
                payload=body,
                idempotency_key=idempotency_key,
            )
            return decode_model(WorkOrder, payload)
        project = self.get_project(project_id)
        layer = self.get_layer(project_id, layer_id)
        if project is None or layer is None:
            raise ValueError("Проект или слой не найден")
        performer = self.get_performer(assignee_id)
        if performer is None or not performer.active:
            raise ValueError("Исполнитель не найден или архивирован")
        if WorkKind(kind) is WorkKind.VECTOR_REVIEW:
            if destination_parent is None:
                raise ValueError("Выберите каталог внешнего накопителя")
            batch = self.create_review_batch(
                principal=principal, project_id=project.id, layer_id=layer.id,
                image_representation_id=image_representation_id,
                vector_representation_id=vector_representation_id, coordinates=coordinates,
                assignee_id=assignee_id, instructions=instructions, due_at=due_at,
                idempotency_key=f"{idempotency_key}:review",
            )
            registering = False
            issued = batch
            try:
                now = datetime.now(UTC)
                destination = external_package_directory(
                    Path(destination_parent), project_name=project.name, kind=WorkKind.VECTOR_REVIEW, now=now,
                )
                destination.rmdir()  # The signed-package exporter owns destination creation.
                issued = self.export_review_batch(
                    principal=principal, batch=batch, destination=destination,
                    idempotency_key=f"{idempotency_key}:export",
                )
                if companions:
                    from kraken_manager.infrastructure.work_package import write_companion_images

                    def read_bytes(version_id: str) -> bytes:
                        return self.read_project_blob(project.id, str(version_id))

                    write_companion_images(
                        destination,
                        project=project,
                        companions=companions,
                        selection=issued.selection,
                        active_version=lambda series_id: self.active_artifact_version(project.id, series_id),
                        read_bytes=read_bytes,
                    )
                order = WorkOrder.create(
                    order_id=str(issued.id), project_id=project.id, layer_id=layer.id,
                    kind=WorkKind.VECTOR_REVIEW, placement=WorkPlacement.EXTERNAL,
                    assignee_id=str(assignee_id), created_by=self.auth.principal.id, destination=str(destination),
                    frame_count=len(issued.items), selection=issued.selection, instructions=instructions,
                    due_at=due_at, transport="files", image_representation_id=image_representation_id,
                    vector_representation_id=vector_representation_id, capability="frames.vectorize.v1",
                    launch_mode="review-package", related_batch_id=str(issued.id),
                    idempotency_key=idempotency_key, created_at=now,
                )
                registering = True
                payload = self._call(
                    "POST", f"/api/v1/projects/{project_id}/work-orders",
                    payload={"record": encode_model(order)}, idempotency_key=idempotency_key,
                )
                return decode_model(WorkOrder, payload)
            except Exception as error:
                if registering:
                    try:
                        recorded = self._work_order_by_id(project.id, batch.id)
                    except Exception as check_error:
                        raise RuntimeError(
                            "Регистрация заказа не подтверждена; пакет сохранён. Проверьте список заданий перед повтором."
                        ) from ExceptionGroup("Registration and status check failed", [error, check_error])
                    if recorded is not None:
                        return recorded
                try:
                    self.cancel_review_batch(
                        principal=principal, batch=issued,
                        idempotency_key=f"{idempotency_key}:rollback",
                    )
                except Exception as cancel_error:
                    raise ExceptionGroup("Work issue and review cancellation failed", [error, cancel_error]) from None
                raise

        def active_version(series_id):
            return self.active_artifact_version(project.id, series_id)

        def read_bytes(version_id: str) -> bytes:
            return self.read_project_blob(project.id, str(version_id))

        order = place_work_order(
            WorkIssueRequest(
                project=project,
                layer=layer,
                kind=WorkKind(kind),
                placement=WorkPlacement.EXTERNAL,
                assignee_id=str(PerformerId(str(assignee_id))),
                created_by=str(principal.id),
                coordinates=tuple(coordinates),
                image_representation_id=image_representation_id,
                vector_representation_id=vector_representation_id,
                instructions=instructions,
                due_at=due_at,
                destination_parent=None if destination_parent is None else Path(destination_parent),
                server_directory_for=lambda _order_id: Path(),
                idempotency_key=idempotency_key,
                transport=transport or "files",
                remote=True,
                now=datetime.now(UTC),
                companion_representations=companions,
            ),
            active_version=active_version,
            read_bytes=read_bytes,
            dataset_version=lambda: next((version for _, _, version in self.artifact_version_catalog(
                project.id, "dataset", layer_id=layer.id,
            )), None),
        )
        payload = self._call(
            "POST",
            f"/api/v1/projects/{project_id}/work-orders",
            payload={"record": encode_model(order)},
            idempotency_key=idempotency_key,
        )
        return decode_model(WorkOrder, payload)

    def _review_companion_plan(self, project_id, vector_representation_id: str, primary_image_id: str):
        from kraken_manager.domain.layer_board import companion_export_plan, review_image_ids
        from kraken_manager.domain.project import RepresentationKind

        if not vector_representation_id or not hasattr(self, "history"):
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

    def mark_work_running(self, order: WorkOrder, *, job_id: str = "", idempotency_key: str, principal=None) -> WorkOrder:
        running = order.mark_running(job_id=job_id)
        payload = self._call(
            "POST",
            f"/api/v1/projects/{order.project_id}/work-orders",
            payload={"record": encode_model(running)},
            idempotency_key=idempotency_key,
            if_match=order.revision,
        )
        return decode_model(WorkOrder, payload)

    def cancel_work_order(self, order: WorkOrder, *, idempotency_key: str, principal=None) -> WorkOrder:
        payload = self._call(
            "POST",
            f"/api/v1/projects/{order.project_id}/work-orders/{order.id}/cancel",
            idempotency_key=idempotency_key,
            if_match=order.revision,
        )
        return decode_model(WorkOrder, payload)

    def complete_work_order(self, order: WorkOrder, *, idempotency_key: str, principal=None) -> WorkOrder:
        payload = self._call(
            "POST",
            f"/api/v1/projects/{order.project_id}/work-orders/{order.id}/complete",
            idempotency_key=idempotency_key,
            if_match=order.revision,
        )
        return decode_model(WorkOrder, payload)
