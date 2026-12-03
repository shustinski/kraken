"""persistent_services: materialize representation inputs."""
from __future__ import annotations
import functools
import mimetypes
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from kraken_core.safe_files import contained_path, ensure_regular_directory, open_regular_read
from kraken_manager.application.dto import (
    AddArtifactVersionCommand,
    CreateArtifactSeriesCommand,
)
from kraken_manager.application.frame_artifact_import import (
    FrameArtifactImport,
    ImportFrameArtifactsCommand,
)
from kraken_manager.application.errors import (
    NotFoundError as ApplicationNotFoundError,
)
from kraken_manager.domain.artifacts import ArtifactScope
from kraken_manager.domain.common import (
    RepresentationId,
    validate_uuid,
)
from kraken_manager.domain.project import (
    GridOrientation,
    RepresentationKind,
)
from kraken_manager.workspace import (
    FRAME_IMAGE_SUFFIXES,
    WorkspaceValidationError,
    map_frame_positions,
)
from kraken_manager.domain.artifacts import deterministic_frame_series_id
from kraken_server.services import CommandContext, ValidationError

from kraken_server.persistent_services_parts.layer_source_scan import (
    _layer_id,
    _project_id,
    resolve_storage_path,
)


@contextmanager
def _read_chunks(path, root):
    with open_regular_read(path, root=root) as stream:
        yield iter(lambda: stream.read(1024 * 1024), b"")


def _input_directory(service, representation, binding, frame_count: int):
    """Directory and frame map for one image representation.

    The layer's registered folder is the default. Another image set on the same
    layer may point at its own folder; that folder is prepared on its own. A
    layer without a registered folder must point at its own folder.
    """

    source = str(representation.source or "").strip()
    if not source or source == "managed-import":
        if binding is None or not binding.frame_positions:
            raise ValueError("The source layer has no registered image files")
        return ensure_regular_directory(binding.image_directory), dict(binding.frame_positions)
    try:
        candidate = ensure_regular_directory(resolve_storage_path(service, source))
    except (OSError, ValueError):
        raise ValueError(
            "У слоя изображений не указана папка с кадрами. Сохраните изображения в проект."
        ) from None
    if binding is not None and binding.frame_positions:
        registered = ensure_regular_directory(binding.image_directory)
        if candidate == registered:
            return registered, dict(binding.frame_positions)
    images = tuple(
        path
        for path in candidate.iterdir()
        if path.is_file() and not path.is_symlink() and path.suffix.casefold() in FRAME_IMAGE_SUFFIXES
    )
    if not images:
        raise ValueError("В папке дополнительного слоя изображений нет кадров JPG, PNG или BMP")
    return candidate, map_frame_positions(images, maximum=frame_count)


class MaterializeRepresentationInputsMixin:
    def materialize_representation_inputs(
        self, project_id: str, layer_id: str, representation_id: str, context: CommandContext
    ) -> dict[str, int]:
        """Snapshot registered workspace images using the normal artifact handlers."""
        try:
            project = self.projections.get_project(_project_id(project_id))
            layer = self.projections.get_layer(_layer_id(layer_id))
            representation = self.projections.get_representation(
                RepresentationId(validate_uuid(representation_id, field="representation_id"))
            )
            if (
                project is None
                or layer is None
                or str(layer.project_id) != project_id
                or representation is None
                or representation.layer_id != layer.id
                or str(representation.project_id) != project_id
            ):
                raise ApplicationNotFoundError("Source representation was not found in the project")
            if representation.kind is not RepresentationKind.IMAGE:
                raise ValueError("The source representation must contain images")
            files = self.workspace_files
            binding = None if files is None else files.registry.get_layer(project_id, layer_id)
            root, frame_positions = _input_directory(self, representation, binding, project.frame_count)
            application_context = self._application_context(context)
            items = []
            for filename, position in sorted(frame_positions.items(), key=lambda item: item[1]):
                if Path(filename).name != filename or not 1 <= position <= project.frame_count:
                    raise ValueError("Invalid registered image position or filename")
                x = (position - 1) % project.width + 1
                row = (position - 1) // project.width
                y = row + 1 if project.orientation is GridOrientation.Y_DOWN else project.height - row
                frame_id = project.frame_id_at(x, y)
                series_id = deterministic_frame_series_id(representation.id, frame_id)
                key = f"workspace-input:{representation.id}:{frame_id}"
                path = contained_path(root, (filename,))
                items.append(FrameArtifactImport(
                    series=CreateArtifactSeriesCommand(
                        context=replace(application_context, idempotency_key=f"{key}:series"),
                        project_id=project.id,
                        scope=ArtifactScope.FRAME_REPRESENTATION,
                        name=filename,
                        layer_id=layer.id,
                        representation_id=representation.id,
                        frame_id=frame_id,
                        series_id=series_id,
                        file_history="batch",
                        batch_key=f"workspace-input:{representation.id}",
                    ),
                    version=AddArtifactVersionCommand(
                        context=replace(application_context, idempotency_key=f"{key}:version"),
                        project_id=project.id,
                        series_id=series_id,
                        filename=filename,
                        media_type=mimetypes.guess_type(filename)[0] or "application/octet-stream",
                        expected_series_revision=0,
                        parameters={"x": x, "y": y, "source_path": str(path)},
                        file_history="batch",
                        batch_key=f"workspace-input:{representation.id}",
                    ),
                    open_content=functools.partial(_read_chunks, path, root),
                ))
            # One action: rights are checked once for all frames, not per frame.
            prepared = self._import_frame_artifacts(ImportFrameArtifactsCommand(
                context=application_context, project_id=project.id, items=tuple(items),
                on_committed_images=functools.partial(self._prepare_frame_previews, project_id, layer_id),
            ))
            if prepared:
                self._prepare_raster_pages(project_id, layer_id, (str(representation.id),))
            return {"prepared_frames": prepared}
        except (OSError, WorkspaceValidationError) as exc:
            raise ValidationError(f"Не удалось подготовить исходные изображения: {exc}") from exc
        except Exception as exc:
            self._translate_lifecycle_error(exc)
            raise AssertionError("unreachable")
