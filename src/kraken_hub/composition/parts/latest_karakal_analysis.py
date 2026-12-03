"""Local adapter for shared published-analysis queries."""
from kraken_manager.application.frame_queries import latest_karakal_analysis, karakal_analysis_from_event
from kraken_manager.infrastructure.filesystem import FilesystemEventStore


class LatestKarakalAnalysisMixin:
    def latest_karakal_analysis(self, project_id, layer_id, *, as_of=None):
        store = FilesystemEventStore(self.catalog_root, str(project_id))
        return latest_karakal_analysis(self.history, project_id, layer_id, as_of=as_of,
                                       latest_event=store.latest_karakal_event)

    _karakal_run_from_event = staticmethod(karakal_analysis_from_event)
