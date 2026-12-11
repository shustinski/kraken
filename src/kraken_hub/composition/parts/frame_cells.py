"""Local adapter for shared frame read-model policies."""
from kraken_manager.application.frame_queries import FrameQueryService
from kraken_manager.infrastructure.frame_index import ProjectionFrameIndex
from kraken_manager.infrastructure.filesystem import FilesystemEventStore


class FrameCellsMixin:
    def _frame_queries(self, project_id):
        projection = self._projection(project_id)
        return FrameQueryService(projection, events=FilesystemEventStore(self.catalog_root, str(project_id)),
                                 performers=self.list_performers,
                                 frame_index=ProjectionFrameIndex(projection))

    def analysis_frame_versions(self, project_id, layer_id, representation_id, coordinates):
        from kraken_manager.domain.project import RepresentationKind, StructureState

        projection = self._projection(project_id)
        representation = projection.get_representation(representation_id)
        if (representation is None or str(representation.project_id) != str(project_id)
                or str(representation.layer_id) != str(layer_id) or representation.state is StructureState.ARCHIVED
                or representation.kind is not RepresentationKind.IMAGE):
            return None, {}
        return representation, projection.selected_frame_versions(project_id, layer_id, representation_id, coordinates)

    def source_frame_counts(self, project_id, layer_id, representation_id) -> tuple[int, int | None]:
        count = self.representation_frame_count(project_id, layer_id, representation_id)
        binding = self.layer_file_binding(project_id, layer_id)
        return count, None if binding is None else len(binding.frame_positions)

    def representation_frame_count(self, project_id, layer_id, representation_id):
        return self._projection(project_id).representation_frame_count(project_id, layer_id, representation_id)

    def frame_cells(self, project_id, layer_id, representation_id, *, as_of=None, bounds=None, frame_id=None):
        return self._frame_queries(project_id).frame_cells(project_id, layer_id, representation_id,
                                                          as_of=as_of, bounds=bounds, frame_id=frame_id)
