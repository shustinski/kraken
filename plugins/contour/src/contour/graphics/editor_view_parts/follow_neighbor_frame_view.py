"""editor_view: follow the viewport to the dominant frame in the neighbor-frame field."""
from __future__ import annotations

from time import perf_counter

from PyQt6.QtCore import QRectF

from contour.application.frame_lod import dominant_follow_candidate
from contour.graphics.editor_view_parts.module_state import _NEIGHBOR_FRAME_FOLLOW_GRACE_MS

# Ключ текущего (главного) кадра в карте прямоугольников кандидата: путь к нему вью не знает,
# да и не нужен — переключение только на соседа.
_FOLLOW_MAIN_KEY = "\x00main"


class FollowNeighborFrameViewMixin:
    def _neighbor_follow_active(self) -> bool:
        if self.pyramid_mode_enabled():
            return False
        return bool(getattr(self._editor_scene, "_neighbor_frame_bounds", None))

    def _neighbor_follow_grace_pending(self) -> bool:
        return perf_counter() < float(getattr(self, "_neighbor_frame_follow_grace_until", 0.0))

    def _schedule_neighbor_frame_follow(self, *_args) -> None:
        if not self._neighbor_follow_active() or self._neighbor_follow_grace_pending():
            self._neighbor_frame_follow_timer.stop()
            return
        if self._neighbor_follow_candidate() is None:
            self._neighbor_frame_follow_timer.stop()
            return
        self._neighbor_frame_follow_timer.start()

    def _neighbor_follow_candidate(self) -> str | None:
        scene = self._editor_scene
        bounds = list(getattr(scene, "_neighbor_frame_bounds", ()))
        if not bounds:
            return None
        viewport = self._pyramid_viewport_scene_rect()
        rects: dict[str, QRectF] = {}
        for image_path, frame_rect in bounds:
            key = str(image_path)
            if key not in rects:
                rects[key] = QRectF(frame_rect)
        rects[_FOLLOW_MAIN_KEY] = scene.main_image_rect()
        chosen = dominant_follow_candidate(rects, viewport, _FOLLOW_MAIN_KEY)
        return None if chosen is None or chosen == _FOLLOW_MAIN_KEY else chosen

    def _on_neighbor_frame_follow_timeout(self) -> None:
        if not self._neighbor_follow_active() or self._neighbor_follow_grace_pending():
            return
        if self._neighbor_frame_follow_dialog_open:
            # Диалог сохранения ведёт модальный цикл событий, таймеры в нём продолжают
            # срабатывать; повторные тики игнорируем.
            return
        candidate = self._neighbor_follow_candidate()
        if candidate is None:
            return
        if self._pointer_buttons_down():
            # Жест панорамирования с удерживаемой кнопкой: ждём отпускания.
            self._neighbor_frame_follow_timer.start()
            return
        self._neighbor_frame_follow_dialog_open = True
        try:
            confirmed = self._confirm_frame_navigation()
        finally:
            self._neighbor_frame_follow_dialog_open = False
        if not confirmed:
            return
        # Смена кадра перестраивает сетку соседей под вьюпортом; окно grace не даёт
        # этой перестройке вызвать вторую автосмену каскадом.
        self._neighbor_frame_follow_grace_until = perf_counter() + _NEIGHBOR_FRAME_FOLLOW_GRACE_MS / 1000.0
        # preserve_view=True: автосмена следованием за вьюпортом не должна двигать сцену —
        # кадр уже под курсором, ре-центрирование «прыгнуло» бы картинкой под ногами.
        self.neighborFrameActivated.emit(candidate, True)
