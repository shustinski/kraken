"""manager_app: refresh layer pipeline."""
from __future__ import annotations

from contextvars import copy_context
from functools import partial

from .layer_create_thread import _BackgroundCallThread


class RefreshLayerPipelineMixin:
    def _refresh_layer_pipeline(self, project_id: str, layer_id: str, *, background: bool = False) -> bool:
        dialog = self._layer_dialog
        if dialog is None:
            return False
        if (str(getattr(dialog, "project_id", project_id)) != str(project_id)
                or str(getattr(dialog, "selected_layer_id", layer_id)) != str(layer_id)):
            return False
        self._layer_pipeline_request = getattr(self, "_layer_pipeline_request", 0) + 1
        if background:
            dialog.show_pipeline_loading(layer_id)
            self._layer_pipeline_pending = (dialog, project_id, layer_id, self._layer_pipeline_request)
            self._start_layer_pipeline_read()
            return True
        try:
            snapshot = self._pipeline_snapshot(project_id, layer_id)
        except Exception as exc:
            self._error(f"Не удалось загрузить историю обработки слоя: {exc}")
            return False
        self._layer_dialog.set_pipeline(snapshot)
        return True

    def _start_layer_pipeline_read(self) -> None:
        if getattr(self, "_layer_pipeline_worker", None) is not None:
            return
        pending = getattr(self, "_layer_pipeline_pending", None)
        self._layer_pipeline_pending = None
        if pending is None:
            return
        dialog, project_id, layer_id, request = pending

        def current() -> bool:
            return (self._layer_dialog is dialog and dialog.selected_layer_id == layer_id
                    and self._layer_pipeline_request == request)

        if not current():
            return
        context = copy_context()
        worker = _BackgroundCallThread(partial(context.run, self._pipeline_snapshot, project_id, layer_id), parent=self.shell)
        self._layer_pipeline_worker = worker
        workers = self.__dict__.setdefault("_background_workers", set())
        workers.add(worker)

        def loaded(snapshot):
            if current():
                dialog.set_pipeline(snapshot)

        def failed(message):
            if current():
                dialog.pipeline_status.setText(f"Не удалось загрузить историю обработки слоя: {message}")
                dialog.pipeline_status.show()

        def finished():
            workers.discard(worker)
            self._layer_pipeline_worker = None
            self._start_layer_pipeline_read()

        worker.succeeded.connect(loaded)
        worker.failed.connect(failed)
        worker.finished.connect(finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()
