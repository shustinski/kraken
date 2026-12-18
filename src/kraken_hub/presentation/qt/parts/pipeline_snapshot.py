"""manager_app: pipeline snapshot."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID

from kraken_manager.domain.project import RepresentationKind, RepresentationPurpose, primary_cif
from kraken_manager.presentation.qt import (
    LayerPipelineSnapshot,
    PipelineLane,
    PipelineNode,
)
from kraken_manager.workspace import DerivedRunKind
from kraken_manager.domain.stitching import StitchingKind, stitching_series_id

if TYPE_CHECKING:
    from kraken_hub.application.workspace import ProjectWorkspaceService


@dataclass(frozen=True, slots=True)
class _PropertyEvent:
    event_id: str
    event_type: str
    recorded_at: datetime
    actor: object
    program: object
    payload: Mapping


def _property_event(event):
    # A job manifest can contain thousands of frame inputs. Keep only fields shown in its card.
    payload = event.payload
    values = {
        key: payload[key]
        for key in (
            "plugin_job_id",
            "plugin_id",
            "mode",
            "parameters",
            "plugin_version",
            "publication_sequence",
            "run_id",
            "report",
        )
        if key in payload
    }
    for key, fields in (
        ("manifest", ("plugin_name", "parameters")),
        ("job", ("id", "progress", "error")),
        ("result", ("parameters_applied", "plugin_name")),
    ):
        source = payload.get(key)
        if isinstance(source, Mapping):
            values[key] = {name: source[name] for name in fields if name in source}
    return _PropertyEvent(
        str(event.event_id), event.event_type, event.recorded_at, event.actor, getattr(event, "program", None), values
    )


_PIPELINE_HISTORY_TYPES = (
    "PluginJobCreated",
    "PluginJobFailed",
    "PluginJobCancelled",
    "PluginJobRetried",
    "PluginJobSynchronized",
    "PluginResultImported",
    "LayerPipelineActionRequested",
    "LayerPipelineActionRemoved",
    "LayerStitchingStatusChangedV1",
    "LayerPipelineWorkflowV1",
    "KarakalAnalysisPublished",
    # Representation creation events carry the actor who added each source/series block.
    "RepresentationCreated",
)

_OPERATION_TITLES = {
    "prepare_dataset": "Создание выборки",
    "edit_dataset": "Изменение выборки",
    "frames.dataset.prepare.v1": "Создание выборки",
    "vectorize": "Векторизация изображений",
    "frames.vectorize.v1": "Векторизация изображений",
    "train": "Обучение модели",
    "dataset.model.train.v1": "Обучение модели",
    "recognize": "Бинаризация моделью",
    "recognize_external": "Бинаризация моделью",
    "frames.binary-segment.v1": "Бинаризация моделью",
    "frames.binary-segment.v2": "Бинаризация моделью",
    "karakal": "Карта уверенности",
    "layer.confidence.analyze.v1": "Карта уверенности",
    "frames.confidence.v1": "Получение уверенности",
}

_TERMINAL_JOB_STATES = frozenset({"succeeded", "failed", "cancelled"})

_STATE_TITLES = {
    "queued": "В очереди",
    "running": "Выполняется",
    "launched": "Запущено",
    "succeeded": "Завершено",
    "failed": "Ошибка",
    "cancelled": "Отменено",
    "partial": "Частичный результат",
    "draft": "Подготовка",
    "staging": "Подготовка файлов",
    "waiting_for_user": "Ожидает действий пользователя",
    "importing": "Сохранение результата",
    "recovery_required": "Требуется восстановление",
    "awaiting_authorization": "Ожидает разрешения",
}


class PipelineSnapshotMixin:
    if TYPE_CHECKING:
        service: ProjectWorkspaceService

    def _pipeline_snapshot(self, project_id, layer_id) -> LayerPipelineSnapshot:
        representations = self.service.list_representations(project_id, layer_id)
        project_history = self.service.history(
            project_id,
            scope_id=str(layer_id),
            event_types=_PIPELINE_HISTORY_TYPES,
        )
        histories = [
            event
            for event in project_history
            if event.event_type == "PluginJobCreated"
            and str(event.payload.get("manifest", {}).get("layer_id", "")) == str(layer_id)
        ]
        creators = _representation_creators(project_history)
        latest_job_events = {}
        applied_parameters = {}
        applied_results = {}
        imported_jobs = []
        for event in project_history:
            job = event.payload.get("job", {})
            if not isinstance(job, dict) and not hasattr(job, "get"):
                continue
            job_id = str(event.payload.get("plugin_job_id", job.get("id", "")))
            if job_id and event.event_type == "PluginResultImported" and _linked_version_ids(event):
                imported_jobs.append((event.recorded_at, job_id))
            result = event.payload.get("result", {})
            if job_id and isinstance(result, Mapping) and isinstance(result.get("parameters_applied"), Mapping):
                applied_results[job_id] = event
            if job_id and str(job.get("layer_id", "")) == str(layer_id):
                latest_job_events[job_id] = event
                result = event.payload.get("result", {})
                if result.get("parameters_applied"):
                    applied_parameters[job_id] = dict(result["parameters_applied"])
            if event.event_type == "ArtifactVersionCreated":
                version_job = str(event.payload.get("plugin_job_id", ""))
                if version_job and event.payload.get("parameters"):
                    applied_parameters[version_job] = dict(event.payload["parameters"])
        removed_action_ids = {
            str(event.payload.get("action_event_id", ""))
            for event in project_history
            if event.event_type == "LayerPipelineActionRemoved"
            and str(event.payload.get("layer_id", "")) == str(layer_id)
        }
        action_events = [
            event
            for event in project_history
            if event.event_type == "LayerPipelineActionRequested"
            and str(event.payload.get("layer_id", "")) == str(layer_id)
            and event.event_id not in removed_action_ids
        ]
        histories = [event for event in histories if event.event_id not in removed_action_ids]
        binary_targets = {
            str(event.payload.get("plugin_job_id", "")): str(
                event.payload["manifest"].get("target_representation_id", "")
            )
            for event in histories
            if event.payload["manifest"].get("capability") in {"frames.binary-segment.v1", "frames.binary-segment.v2"}
        }
        binary_producers = {}
        for _, job_id in sorted(imported_jobs, key=lambda item: item[0]):
            if target := binary_targets.get(job_id):
                binary_producers[target] = job_id
        # When a binary target has no imported producer yet (e.g. the job is still
        # running), keep it linked to the latest active binarization job instead of
        # falling back to the source image. Imported producers still win, so this
        # only fills the gap before the first result is imported.
        active_producers: dict[str, tuple[datetime, str]] = {}
        for event in histories:
            job_id = str(event.payload.get("plugin_job_id", ""))
            target = binary_targets.get(job_id)
            if not job_id or not target or target in binary_producers:
                continue
            current_job = latest_job_events.get(job_id, event).payload.get("job", {})
            if current_job.get("state") in _TERMINAL_JOB_STATES:
                continue
            previous = active_producers.get(target)
            if previous is None or event.recorded_at >= previous[0]:
                active_producers[target] = (event.recorded_at, job_id)
        binary_producers.update({target: job_id for target, (_, job_id) in active_producers.items()})
        dataset_job_ids = {
            str(event.payload.get("plugin_job_id", ""))
            for event in histories
            if event.payload.get("manifest", {}).get("capability") == "frames.dataset.prepare.v1"
        }
        dataset_nodes_by_version = {}
        for event in project_history:
            job_id = str(event.payload.get("plugin_job_id", ""))
            if job_id not in dataset_job_ids:
                continue
            for version_id in _linked_version_ids(event):
                dataset_nodes_by_version[version_id] = f"{job_id}:dataset"
        model_job_ids = {
            str(event.payload.get("plugin_job_id", ""))
            for event in histories
            if event.payload.get("manifest", {}).get("capability") == "dataset.model.train.v1"
        }
        model_nodes_by_version: dict[str, str] = {}
        model_nodes_by_hash: dict[str, set[str]] = {}
        for event in project_history:
            job_id = str(event.payload.get("plugin_job_id", ""))
            if job_id not in model_job_ids:
                continue
            model_node_id = f"{job_id}:model"
            for version_id in _linked_version_ids(event):
                model_nodes_by_version[version_id] = model_node_id
            for digest in _linked_digests(event):
                model_nodes_by_hash.setdefault(digest, set()).add(model_node_id)
        recorded_job_ids = {
            str(event.payload.get("plugin_job_id", ""))
            for event in project_history
            if event.event_type == "PluginJobCreated"
        }
        action_events = [
            event
            for event in action_events
            if str(event.payload.get("parameters", {}).get("plugin_job_id", "")) not in recorded_job_ids
        ]
        sources = [
            value
            for value in representations
            if value.kind is RepresentationKind.IMAGE and value.purpose is RepresentationPurpose.SOURCE
        ]
        binaries = [
            value
            for value in representations
            if value.kind is RepresentationKind.IMAGE and value.purpose is RepresentationPurpose.BINARY
        ]
        confidence_images = [
            value
            for value in representations
            if value.kind is RepresentationKind.IMAGE and value.purpose is RepresentationPurpose.CONFIDENCE
        ]
        vectors = [value for value in representations if value.kind is RepresentationKind.VECTOR]
        active_cif = primary_cif(vectors)
        from kraken_manager.application.frame_queries import karakal_analysis_from_event

        publication = next(
            (
                event
                for event in reversed(project_history)
                if event.event_type == "KarakalAnalysisPublished"
                and str(event.payload.get("layer_id")) == str(layer_id)
            ),
            None,
        )
        karakal_run = karakal_analysis_from_event(publication) if publication else None
        workspace_runs = self.service.list_derived_runs(project_id, layer_id)
        stitching_nodes = _stitching_nodes(self.service, project_id, layer_id, project_history)
        if not sources and binaries:
            sources = binaries[:1]
        lane_by_representation = {str(source.id): str(source.id) for source in sources}
        if sources:
            for value in (*binaries, *confidence_images, *vectors):
                lane_by_representation.setdefault(
                    str(value.id),
                    lane_by_representation.get(str(value.source_image_representation_id), str(sources[0].id)),
                )
        lanes: list[PipelineLane] = []
        for source in sources:
            lane_nodes: list[PipelineNode] = [
                PipelineNode(
                    str(source.id),
                    source.name,
                    "source",
                    "Исходные изображения",
                    str(source.id),
                    source.active,
                    details={
                        "источник": (
                            "Файлы сохранены в проекте"
                            if source.source == "managed-import" or not source.source
                            else source.source
                        ),
                        "создан": source.created_at.isoformat(),
                        "автор": creators.get(str(source.id), ""),
                        "note": source.note,
                    },
                )
            ]
            lane_edges: list[tuple[str, str]] = []
            if source is sources[0]:
                lane_nodes.extend(stitching_nodes)
                lane_edges.extend((str(source.id), node.node_id) for node in stitching_nodes)
            lane_binaries = [
                value
                for value in binaries
                if value.id != source.id and lane_by_representation[str(value.id)] == str(source.id)
            ]
            lane_confidence = [
                value
                for value in confidence_images
                if str(value.source_image_representation_id or "") == str(source.id)
            ]
            lane_vectors = [value for value in vectors if lane_by_representation[str(value.id)] == str(source.id)]
            targets = {str(item.id): item for item in (*lane_binaries, *lane_vectors, *lane_confidence)}
            for action_event in action_events:
                action_payload = action_event.payload
                action_parameters = dict(action_payload.get("parameters", {}))
                action_source = str(
                    action_parameters.get("source_representation_id") or action_payload.get("node_id", "")
                )
                if lane_by_representation.get(action_source, action_source) != str(source.id):
                    # Backward-compatible fallback for old layer-level actions
                    # that were recorded before source association existed.
                    if action_source or source is not sources[0]:
                        continue
                if str(action_payload.get("action", "")) == "assign_cif_review_layers":
                    continue
                action_id = f"action:{action_event.event_id}"
                lane_nodes.append(
                    PipelineNode(
                        action_id,
                        _OPERATION_TITLES.get(str(action_payload.get("action", "")), "Обработка слоя"),
                        "job",
                        _STATE_TITLES.get(str(action_payload.get("state", "launched")), "Запущено"),
                        state=str(action_payload.get("state", "")),
                        property_events=(_property_event(action_event),),
                        details={
                            "время": action_event.recorded_at.isoformat(),
                            "автор": action_event.actor.display_name,
                            "программа": action_payload.get("plugin_id", ""),
                            "capability": action_payload.get("capability", ""),
                            "operation": action_payload.get("action", ""),
                            "режим": action_payload.get("mode", ""),
                            "параметры": action_parameters,
                            "pipeline_event_id": action_event.event_id,
                            "deletable": True,
                        },
                    )
                )
                lane_edges.append((action_source or str(source.id), action_id))
                if action_payload.get("action") == "prepare_dataset" and action_parameters.get(
                    "vector_representation_id"
                ):
                    lane_edges.append((str(action_parameters["vector_representation_id"]), action_id))
            if source is sources[0]:
                for run in workspace_runs:
                    job_id = f"workspace-job:{run.run_id}"
                    lane_nodes.append(
                        PipelineNode(
                            job_id,
                            _OPERATION_TITLES.get(run.operation, "Обработка слоя"),
                            "job",
                            _STATE_TITLES.get(run.state.value, run.state.value),
                            state=run.state.value,
                            details={
                                "run_id": run.run_id,
                                "path": run.path,
                                "operation": run.operation,
                                "plugin": run.plugin_id,
                                "создан": run.created_at,
                                "параметры": run.provenance.get("parameters", {}),
                            },
                        )
                    )
                    lane_edges.append((str(source.id), job_id))
                    if run.state.value != "succeeded":
                        continue
                    output_id = f"workspace-output:{run.run_id}"
                    output_kind = {
                        DerivedRunKind.DATASET: "dataset",
                        DerivedRunKind.RESULT: "model",
                        DerivedRunKind.VECTOR: "vector",
                    }[run.kind]
                    output_title = {
                        DerivedRunKind.DATASET: "Выборка Contour",
                        DerivedRunKind.RESULT: "Результат NeuralImage",
                        DerivedRunKind.VECTOR: "Векторы Contour",
                    }[run.kind]
                    lane_nodes.append(
                        PipelineNode(
                            output_id,
                            output_title,
                            output_kind,
                            run.state.value,
                            state=run.state.value,
                            details={
                                "run_id": run.run_id,
                                "path": run.path,
                                "operation": run.operation,
                                "plugin": run.plugin_id,
                            },
                        )
                    )
                    lane_edges.append((job_id, output_id))
            for event in histories:
                manifest = dict(event.payload.get("manifest", {}))
                target_id = str(manifest.get("target_representation_id", ""))
                input_parameters = manifest.get("parameters", {})
                declared_source = str(input_parameters.get("source_representation_id") or "")
                if lane_by_representation.get(declared_source or target_id, str(sources[0].id)) != str(source.id):
                    continue
                job_id = str(event.payload.get("plugin_job_id", event.event_id))
                current_event = latest_job_events.get(job_id, event)
                job = dict(current_event.payload.get("job", event.payload.get("job", {})))
                capability = str(manifest.get("capability", "Задание"))
                parameters = applied_parameters.get(job_id, input_parameters)
                program = getattr(current_event, "program", None)
                property_events = [event]
                applied_event = applied_results.get(job_id)
                if applied_event is not None and applied_event is not event and applied_event is not current_event:
                    property_events.append(applied_event)
                if current_event is not event:
                    property_events.append(current_event)
                card_events = tuple(_property_event(item) for item in property_events)
                output_id = target_id
                output_kind = ""
                output_title = ""
                if capability == "frames.dataset.prepare.v1":
                    output_id = f"{job_id}:dataset"
                    output_kind = "dataset"
                    output_title = "Выборка Contour"
                elif capability == "dataset.model.train.v1":
                    output_id = f"{job_id}:model"
                    output_kind = "model"
                    output_title = "Модель NeuralImage"
                lane_nodes.append(
                    PipelineNode(
                        job_id,
                        _OPERATION_TITLES.get(capability, "Обработка слоя"),
                        "job",
                        _STATE_TITLES.get(str(job.get("state", "queued")), str(job.get("state", "queued"))),
                        property_events=card_events,
                        state=str(job.get("state", "")),
                        details={
                            "время": current_event.recorded_at.isoformat(),
                            "автор": current_event.actor.display_name,
                            "программа": ("" if program is None else f"{program.name} {program.version or ''}".strip()),
                            "состояние": str(job.get("state", "queued")),
                            "прогресс": job.get("progress", 0),
                            "ошибка": job.get("error") or "",
                            "параметры": parameters,
                            "compute_host_ids": input_parameters.get("compute_host_ids", ()),
                            "capability": capability,
                            "pipeline_event_id": event.event_id,
                            "job_id": job_id,
                            "deletable": True,
                        },
                    )
                )
                if capability == "dataset.model.train.v1":
                    dataset_version_id = str(input_parameters.get("dataset_version_id") or "")
                    if not dataset_version_id:
                        inputs = manifest.get("inputs", ())
                        if inputs:
                            dataset_version_id = str(inputs[0].get("artifact_version_id", ""))
                    dataset_node_id = dataset_nodes_by_version.get(dataset_version_id)
                    if dataset_node_id:
                        lane_edges.append((dataset_node_id, job_id))
                else:
                    image_id = declared_source
                    if not image_id:
                        if capability == "frames.dataset.prepare.v1":
                            image_id = target_id
                        elif target := targets.get(target_id):
                            image_id = str(target.source_image_representation_id or "")
                    lane_edges.append((image_id or str(source.id), job_id))
                    if capability == "frames.dataset.prepare.v1" and input_parameters.get("vector_representation_id"):
                        lane_edges.append((str(input_parameters["vector_representation_id"]), job_id))
                if capability == "frames.binary-segment.v2":
                    model_version_id = str(input_parameters.get("model_version_id", ""))
                    input_model_node = model_nodes_by_version.get(model_version_id)
                    if not model_version_id:
                        digest = str(input_parameters.get("model_sha256", "")).lower()
                        matches = model_nodes_by_hash.get(digest, set())
                        if len(matches) == 1:
                            input_model_node = next(iter(matches))
                    if input_model_node:
                        lane_edges.append((input_model_node, job_id))
                if output_kind and str(job.get("state", "")) == "succeeded":
                    output_versions = [
                        version_id
                        for item in project_history
                        if str(item.payload.get("plugin_job_id", "")) == job_id
                        for version_id in _linked_version_ids(item)
                    ]
                    lane_nodes.append(
                        PipelineNode(
                            output_id,
                            output_title,
                            output_kind,
                            str(job.get("state", "")),
                            property_events=card_events,
                            state=str(job.get("state", "")),
                            details={
                                "job_id": job_id,
                                "capability": capability,
                                "создан": current_event.recorded_at.isoformat(),
                                "автор": _actor_name(current_event),
                                "artifact_version_ids": tuple(output_versions),
                                "pipeline_event_id": event.event_id,
                                "deletable": True,
                            },
                        )
                    )
                if job_id in binary_targets and binary_producers.get(target_id) != job_id:
                    continue
                if output_id and (not output_kind or str(job.get("state", "")) == "succeeded"):
                    lane_edges.append((job_id, output_id))
            for value in lane_binaries:
                lane_nodes.append(
                    PipelineNode(
                        str(value.id),
                        value.name,
                        "binary",
                        "Бинарные изображения",
                        str(value.id),
                        value.active,
                        details={
                            "создан": value.created_at.isoformat(),
                            "автор": creators.get(str(value.id), ""),
                            "note": value.note,
                        },
                    )
                )
                if not any(target == str(value.id) for _, target in lane_edges):
                    lane_edges.append((str(value.source_image_representation_id or source.id), str(value.id)))
            for value in lane_vectors:
                lane_nodes.append(
                    PipelineNode(
                        str(value.id),
                        value.name,
                        "vector",
                        "★ Активный CIF" if value == active_cif else "CIF",
                        str(value.id),
                        value == active_cif,
                        details={
                            "создан": value.created_at.isoformat(),
                            "автор": creators.get(str(value.id), ""),
                            "note": value.note,
                        },
                    )
                )
                if not any(target == str(value.id) for _, target in lane_edges):
                    lane_edges.append((str(value.source_image_representation_id or source.id), str(value.id)))
            for value in lane_confidence:
                lane_nodes.append(
                    PipelineNode(
                        str(value.id),
                        "Уверенность модели",
                        "confidence",
                        value.name,
                        str(value.id),
                        value.active,
                        details={
                            "создан": value.created_at.isoformat(),
                            "автор": creators.get(str(value.id), ""),
                            "note": value.note,
                        },
                    )
                )
                if not any(target == str(value.id) for _, target in lane_edges):
                    lane_edges.append((str(source.id), str(value.id)))
            if karakal_run is not None and source is sources[0]:
                karakal_id = f"karakal:{karakal_run.run_id}"
                lane_nodes.append(
                    PipelineNode(
                        karakal_id,
                        "Карта уверенности",
                        "karakal",
                        f"{len(karakal_run.frame_confidence)} кадров",
                        property_events=(_property_event(publication),),
                        details={
                            "время": karakal_run.created_at,
                            "автор": _actor_name(publication),
                            "версия": karakal_run.plugin_version,
                            "параметры": karakal_run.parameters,
                            "отчёт": karakal_run.report,
                        },
                    )
                )
                for value in lane_binaries:
                    lane_edges.append((str(value.id), karakal_id))
            if not lane_vectors:
                missing_id = f"{source.id}:missing-cif"
                lane_nodes.append(PipelineNode(missing_id, "CIF не получен", "missing", "Результат отсутствует"))
                lane_edges.append((str(source.id), missing_id))
            lanes.append(PipelineLane(str(source.id), source.name, tuple(lane_nodes), tuple(lane_edges)))
        workflow_event = next(
            (
                event
                for event in reversed(project_history)
                if event.event_type == "LayerPipelineWorkflowV1"
                and str(event.payload.get("workflow", {}).get("layer_id", "")) == str(layer_id)
            ),
            None,
        )
        if workflow_event is not None:
            workflow = workflow_event.payload["workflow"]
            nodes: list[PipelineNode] = []
            edges: list[tuple[str, str]] = []
            for operation in workflow["definition"]["operations"]:
                execution = workflow.get("nodes", {}).get(operation["id"], {})
                attempts = execution.get("attempts", ())
                latest = attempts[-1] if attempts else {}
                status = execution.get("status", "draft")
                nodes.append(
                    PipelineNode(
                        operation["id"],
                        operation["title"],
                        "operation",
                        _STATE_TITLES.get(status, status),
                        state=status,
                        details={
                            "workflow_operation": True,
                            "capability": operation["capability"],
                            "algorithm_version": operation["algorithm_version"],
                            "attempts": len(attempts),
                            "job_id": latest.get("job_id"),
                            "error": latest.get("error") or execution.get("error"),
                            "artifact_version_ids": latest.get("output_version_ids", ()),
                            "workflow_revision": workflow_event.revision,
                            "approval_required": operation["approval_required"]
                            and not execution.get("approved", False),
                        },
                    )
                )
                edges.extend((dependency, operation["id"]) for dependency in operation["dependencies"])
            lanes.append(PipelineLane(f"workflow:{layer_id}", "Технологический процесс", tuple(nodes), tuple(edges)))
        return LayerPipelineSnapshot(str(project_id), str(layer_id), tuple(lanes))


def _payload(event) -> Mapping:
    payload = getattr(event, "payload", None)
    return payload if isinstance(payload, Mapping) else {}


def _actor_name(event) -> str:
    return str(getattr(getattr(event, "actor", None), "display_name", "") or "")


def _representation_creators(project_history) -> dict[str, str]:
    """Map each representation id to the display name of whoever created it.

    Derived from ``RepresentationCreated`` events; the oldest creation event wins
    so a re-issue never overwrites the original author. Representations with no
    such event (legacy or unknown actors) are simply absent, never fabricated.
    """
    ordered = sorted(
        (event for event in project_history if event.event_type == "RepresentationCreated"),
        key=lambda event: (event.recorded_at, str(event.event_id)),
    )
    creators: dict[str, str] = {}
    for event in ordered:
        identifier = str(_payload(event).get("representation_id", ""))
        name = _actor_name(event)
        if identifier and name:
            creators.setdefault(identifier, name)
    return creators


def _linked_version_ids(event) -> tuple[str, ...]:
    payload = _payload(event)
    found = [str(payload[key]) for key in ("version_id", "artifact_version_id") if payload.get(key)]
    found.extend(str(item) for item in payload.get("artifact_version_ids", ()) or () if item)
    return tuple(found)


def _linked_digests(event) -> tuple[str, ...]:
    payload = _payload(event)
    found = []
    digest = str(payload.get("sha256", "")).lower()
    if digest:
        found.append(digest)
    result = payload.get("result", {})
    if isinstance(result, Mapping):
        for item in result.get("results", ()) or ():
            if not isinstance(item, Mapping):
                continue
            item_digest = str(item.get("sha256", "")).lower()
            if item_digest:
                found.append(item_digest)
    return tuple(found)


def _stitching_nodes(service, project_id, layer_id, project_history) -> list[PipelineNode]:
    try:
        UUID(str(layer_id))
    except TypeError, ValueError:
        return []
    reader = getattr(service, "active_artifact_version", None)
    if not callable(reader):
        return []
    statuses = {
        str(event.payload.get("kind")): bool(event.payload.get("completed"))
        for event in project_history
        if event.event_type == "LayerStitchingStatusChangedV1" and str(event.payload.get("layer_id")) == str(layer_id)
    }
    nodes = []
    for kind in StitchingKind:
        series_id = stitching_series_id(layer_id, kind)
        try:
            primary = reader(project_id, series_id)
        except Exception as exc:
            if getattr(exc, "status", None) == 404 or exc.__class__.__name__ == "NotFoundError":
                continue
            raise
        if primary is None:
            continue
        nodes.append(
            PipelineNode(
                f"stitching:{kind.value}",
                kind.title,
                "stitching",
                "Слой сшит" if statuses.get(kind.value, False) else "Файл загружен",
                details={"файл": primary.filename, "сшит": statuses.get(kind.value, False)},
            )
        )
    return nodes
