"""processing_mixin: queue preview processing."""
from __future__ import annotations
from typing import Any
from PyQt6.QtCore import QPointF
from ...infrastructure.filter_application_profiler import FilterApplicationProfile
from ...infrastructure.profiling import (
    filter_application_profiling_enabled,
    write_profile_report,
)
from contour.widget_parts._imports import (
    VIA_SEARCH_MODE_TEMPLATE,
    Path,
    PolygonData,
    PreparedImageRequest,
    PreparedImageRunnable,
    PreviewProcessingRequest,
    build_prepared_image_signature,
    build_preview_request_signature,
    normalize_via_search_mode,
    threading,
)


class QueuePreviewProcessingMixin:
    def _on_neighbor_frame_activated(self: Any, image_path: str, preserve_view: bool = False) -> None:
        if image_path in self._workspace.image_paths:
            # Автосмена следованием за вьюпортом (preserve_view): поле кадров заякорено на
            # текущем кадре, поэтому при смене кадра вся сетка переезжает на шаг и картинка
            # под вьюпортом прыгает. Запоминаем мировую точку под центром вьюпорта, чтобы после
            # ре-анкера вернуть вид в ту же точку — переключение становится бесшовным.
            if preserve_view:
                self._arm_follow_view_anchor(image_path)
                # Вооружаем единственный атомарный коммит ДО load_image, чтобы за ним идущий
                # (единственный) _finish_frame_load_ui применил бесшовный визуал. re-anchor-флаг
                # здесь НЕ трогаем — им владеет _apply_follow_commit_visual внутри транзакции.
                self._follow_commit_in_flight = str(Path(image_path))
                # Новое взведение follow аннулирует незавершённую финализацию предыдущего
                # async-коммита (иначе sync-ветка коммита её не сбросит и она протечёт).
                self._follow_pending_finalize = None
            if self._image_path_in_image_list(image_path):
                self._set_image_list_current_path(image_path, fallback_to_first=False)
            self._workspace._current_image_path = str(Path(image_path))
            self._workspace._current_state = None
            self.load_image(
                image_path,
                preserve_editor_view_position=preserve_view,
                follow_commit=preserve_view,
            )

    def _arm_follow_view_anchor(self: Any, image_path: str) -> None:
        self._follow_view_anchor = None
        editor = getattr(self, "polygon_editor", None)
        if editor is None:
            return
        scene = getattr(editor, "_editor_scene", None)
        if scene is None:
            return
        target_path = str(Path(image_path))
        candidate_rect = None
        for neighbor_path, frame_rect in list(getattr(scene, "_neighbor_frame_bounds", ()) or ()):
            if str(Path(neighbor_path)) == target_path:
                candidate_rect = frame_rect
                break
        if candidate_rect is None:
            return
        viewport = editor.viewport()
        if viewport is None:
            return
        center = editor.mapToScene(viewport.rect()).boundingRect().center()
        # Кандидат переедет в начало координат (его левый верхний угол станет (0,0));
        # встречный сдвиг вьюпорта на тот же угол сохраняет мировую точку под центром.
        self._follow_view_anchor = (
            target_path,
            QPointF(center.x() - candidate_rect.left(), center.y() - candidate_rect.top()),
        )

    def _apply_follow_view_anchor(self: Any, image_path: Any) -> None:
        pending = getattr(self, "_follow_view_anchor", None)
        if pending is None:
            return
        anchor_path, target = pending
        if not image_path or str(Path(anchor_path)) != str(Path(image_path)):
            return
        # Якорь привязан к этому кадру: забираем его только когда применяем, чтобы чужая
        # загрузка не съелаpending-переключение.
        self._follow_view_anchor = None
        editor = getattr(self, "polygon_editor", None)
        if editor is None:
            return
        editor.centerOn(target)
        if hasattr(editor, "_update_navigation_scene_rect"):
            editor._update_navigation_scene_rect()

    def _apply_follow_commit_visual(self: Any, image_path: Any) -> bool:
        """Атомарно применить визуал автосмены кадра в одной no-paint транзакции.

        Вызывается из ``_finish_frame_load_ui``: если для этого кадра идёт follow-коммит
        (``_follow_commit_in_flight``), в одной no-paint транзакции подменяем ГЛАВНОЕ
        изображение кандидата и редактируемый слой. Дальше два варианта, чтобы поле и
        вьюпорт перестроились ровно КОГДА главный кадр реально встал в (0,0):
        - СИНХРОННО (пиксма кандидата уже в кэше → main подменён сразу): прямо здесь, внутри
          этой же внешней транзакции, делаем НАСТОЯЩИЙ in-place ре-анкер поля
          (``_sync_neighbor_frames`` при ``_follow_reanchor_in_place``: без очист, продвигает
          ``_neighbor_sync_image_path`` и пересчитывает specs относительно нового current)
          и возвращаем вьюпорт в запомненную мировую точку;
        - АСИНХРОННО (main отложен на display-ready): откладываем финализацию
          (``_follow_pending_finalize``) — её выполнит ``_flush_pending_editor_frame_apply``
          внутри suspend-транзакции приземления main, в той же отрисовке, что и подмена кадра.
        Так не было ни пустоты, ни преждевременного скачка вьюпорта. Возвращает True, когда
        визуал применён (вызывающий должен пропустить штатный путь поля), иначе False.
        """
        pending = getattr(self, "_follow_commit_in_flight", None)
        if pending is None or str(Path(pending)) != str(Path(image_path)):
            return False

        def _reanchor_in_place_and_anchor() -> None:
            # 2) НАСТОЯЩИЙ in-place ре-анкер поля на новом current: ``_sync_neighbor_frames``
            #    при этом флаге НЕ чистит поле, продвигает ``_neighbor_sync_image_path`` и
            #    пересчитывает specs относительно нового кадра (вызывая apply_cached на месте).
            self._follow_reanchor_in_place = True
            self._sync_neighbor_frames()
            # ``_sync_neighbor_frames`` может выйти рано (до сброса) — гарантированно снимаем,
            # чтобы не оставить «залипший» режим in-place.
            self._follow_reanchor_in_place = False
            # 3) Вьюпорт в запомненную мировую точку: кандидат теперь в (0,0).
            self._apply_follow_view_anchor(image_path)

        def _commit() -> None:
            # 1) Подменяем ГЛАВНОЕ изображение кандидата и ре-таргетим редактируемый слой,
            #    БЕЗ очистки поля (clear_neighbors=False) и БЕЗ отдельного запроса синка
            #    соседей (sync_neighbors=False) — перестройку поля на месте делает шаг ниже.
            self._apply_frame_to_editor(
                defer_neighbors=True,
                defer_heavy_overlays=True,
                preserve_view=True,
                clear_neighbors=False,
                sync_neighbors=False,
            )
            # Развилка sync/async по факту: остался ли главный кадр в подвешенном состоянии.
            pending_apply = getattr(self, "_pending_editor_frame_apply", None)
            if pending_apply is not None and str(Path(pending_apply[0])) == str(Path(image_path)):
                # main отложен на display-ready → финализируй (поле+якорь) там, в одной
                # отрисовке с приземлением main, чтобы не было преждевременного скачка.
                self._follow_pending_finalize = str(Path(image_path))
            else:
                # main уже в (0,0) → финализируй сейчас, внутри этой же внешней транзакции.
                _reanchor_in_place_and_anchor()

        self._suspend_editor_viewport_updates(_commit)
        self._follow_commit_in_flight = None
        return True

    def _abort_in_flight_interactive_processing(self: Any, *, preview: bool, prepared: bool) -> None:
        self._geometry_validation_generation = int(getattr(self, "_geometry_validation_generation", 0)) + 1
        self._preview_update_timer.stop()
        if preview:
            if self._preview_run_cancel is not None:
                self._preview_run_cancel.set()
            self._preview_pending_request = None
            self._preview_pending_signature = None
            self._preview_pending_save_result = False
            self._preview_running_save_result = False
        if prepared:
            if self._prepared_image_run_cancel is not None:
                self._prepared_image_run_cancel.set()
            self._prepared_image_pending_request = None
            self._prepared_image_pending_signature = None
        self._refresh_busy_indicator()

    def _queue_prepared_image_update(self: Any, image_path: str, source_image) -> None:
        request = PreparedImageRequest(
            image_path=image_path,
            source_image=source_image,
            pipeline_config=self.get_pipeline(),
        )
        signature = self._prepared_image_request_signature(request)
        if signature == self._prepared_image_running_signature or signature == self._prepared_image_pending_signature:
            self._refresh_busy_indicator()
            return
        if self._prepared_image_run_cancel is not None:
            self._prepared_image_run_cancel.set()
        self._prepared_image_pending_request = request
        self._prepared_image_pending_signature = signature
        self._refresh_busy_indicator()
        self._start_pending_prepared_image_update()

    def _start_pending_prepared_image_update(self: Any) -> None:
        if self._prepared_image_pending_request is None:
            return
        if self._preview_running_request_id is not None:
            if self._preview_run_cancel is not None:
                self._preview_run_cancel.set()
            return
        if self._prepared_image_running_request_id is not None:
            if self._prepared_image_run_cancel is not None:
                self._prepared_image_run_cancel.set()
            return
        request = self._prepared_image_pending_request
        self._prepared_image_pending_request = None
        request_signature = self._prepared_image_pending_signature
        self._prepared_image_pending_signature = None
        self._prepared_image_request_serial += 1
        request_id = self._prepared_image_request_serial
        self._prepared_image_running_request_id = request_id
        self._prepared_image_running_signature = request_signature
        cancel = threading.Event()
        self._prepared_image_run_cancel = cancel
        worker = PreparedImageRunnable(
            request_id=request_id,
            request=request,
            cancel_event=cancel,
            profile=filter_application_profiling_enabled(),
        )
        worker.signals.profile.connect(self._on_filter_application_profile)
        worker.signals.result.connect(self._on_prepared_image_result)
        worker.signals.error.connect(self._on_prepared_image_error)
        worker.signals.finished.connect(self._on_prepared_image_finished)
        self._prepared_image_thread_pool.start(worker)
        self._refresh_busy_indicator()

    def _on_filter_application_profile(
        self: Any,
        request_id: int,
        profile: FilterApplicationProfile,
        status: str,
    ) -> None:
        if request_id != self._prepared_image_running_request_id:
            status = "superseded"
        write_profile_report(profile.format_summary(status=status), profile.format_stats())

    def _build_preview_request(self: Any) -> PreviewProcessingRequest | None:
        if not self._workspace.current_image_path:
            return None
        source_image = None
        preprocessed_image = None
        current_state = self._workspace.current_state
        pipeline_config = self.get_pipeline()
        if current_state is not None and current_state.image_path == self._workspace.current_image_path:
            source_image = current_state.source_image
            if current_state.preprocessed_image is not None and current_state.pipeline_config == pipeline_config:
                preprocessed_image = current_state.preprocessed_image
        passthrough: tuple[PolygonData, ...] | None = None
        if hasattr(self, "recognition_mode_combo") and str(self.recognition_mode_combo.currentData() or "") == "disabled":
            passthrough = tuple(polygon.clone() for polygon in self.get_polygons())
        return PreviewProcessingRequest(
            image_path=self._workspace.current_image_path,
            pipeline_config=pipeline_config,
            contour_settings=self._current_contour_settings(),
            source_image=source_image,
            preprocessed_image=preprocessed_image,
            passthrough_polygons=passthrough,
        )

    def _preview_request_signature(self: Any, request: PreviewProcessingRequest) -> tuple[str, str, str, int]:
        return build_preview_request_signature(request)

    def _prepared_image_request_signature(self: Any, request: PreparedImageRequest) -> tuple[str, str]:
        return build_prepared_image_signature(request)

    def _queue_preview_processing(self: Any, *, debounced: bool, save_result: bool = False) -> None:
        request = self._build_preview_request()
        if request is None:
            self._append_log(self._tr("no_image_selected_log"))
            return
        if (
            normalize_via_search_mode(request.contour_settings.via_search_mode) == VIA_SEARCH_MODE_TEMPLATE
            and not list(getattr(request.contour_settings, "via_template_images", []) or [])
        ):
            self._append_log("Для режима поиска по шаблону добавьте хотя бы один шаблон")
        if hasattr(self, "recognition_mode_combo"):
            self._set_recognition_status("updating")
        signature = self._preview_request_signature(request)
        contact_session = self._contact_profile_waiting_for_preview()
        force_contact_rerun = bool(
            contact_session is not None and contact_session.waiting_for_preview
        )
        if signature == self._preview_running_signature and not force_contact_rerun:
            self._preview_running_save_result = self._preview_running_save_result or save_result
            self._refresh_busy_indicator()
            return
        if signature == self._preview_pending_signature:
            self._preview_pending_save_result = self._preview_pending_save_result or save_result
            self._refresh_busy_indicator()
            return
        self._start_image_recognition_profile(request)
        self._preview_update_timer.stop()
        if self._preview_run_cancel is not None:
            self._preview_run_cancel.set()
            self._preview_running_save_result = False
        self._preview_pending_request = request
        self._preview_pending_signature = signature
        self._preview_pending_save_result = bool(save_result)
        self._refresh_busy_indicator()
        if debounced:
            self._preview_update_timer.start()
            return
        self._preview_update_timer.stop()
        self._start_pending_preview_processing()
