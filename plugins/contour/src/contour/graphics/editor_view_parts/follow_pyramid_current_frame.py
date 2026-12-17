"""editor_view: follow the viewport to the dominant frame in the frame field."""
from __future__ import annotations
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtWidgets import QApplication, QWidget


class FollowPyramidCurrentFrameMixin:
    def _pointer_buttons_down(self) -> bool:
        if QApplication.mouseButtons() == Qt.MouseButton.NoButton:
            return False
        viewport = self.viewport()
        # Только нажатие внутри этого редактора (или схваченный им перетаскиванием)
        # откладывает переключение; кнопки в боковых панелях — нет.
        return bool(viewport.underMouse() or QWidget.mouseGrabber() is viewport)

    def _pyramid_follow_candidate(self) -> int | None:
        layout = self._pyramid_layout
        if layout is None:
            return None
        return layout.follow_candidate_frame_id(
            self._pyramid_viewport_scene_rect(), self._pyramid_current_lod, self._pyramid_current_frame_id
        )

    def _schedule_pyramid_frame_follow(self, viewport_rect: QRectF) -> None:
        layout = self._pyramid_layout
        if layout is None or not self._pyramid_enabled:
            self._pyramid_frame_follow_timer.stop()
            return
        candidate = layout.follow_candidate_frame_id(
            viewport_rect, self._pyramid_current_lod, self._pyramid_current_frame_id
        )
        if candidate is None:
            self._pyramid_frame_follow_timer.stop()
        else:
            self._pyramid_frame_follow_timer.start()

    def _on_pyramid_frame_follow_timeout(self) -> None:
        if not self.pyramid_mode_enabled():
            return
        if self._pyramid_frame_follow_dialog_open:
            # The save dialog runs a modal event loop and timers keep firing in it;
            # ignore re-entrant ticks.  A further viewport change re-arms the timer.
            return
        candidate = self._pyramid_follow_candidate()
        if candidate is None or candidate == self._pyramid_current_frame_id:
            return
        if self._pointer_buttons_down():
            # A pan gesture paused mid-drag: wait for the release.  Further viewport
            # changes re-arm the timer anyway, so a vanished candidate stops the poll.
            self._pyramid_frame_follow_timer.start()
            return
        self._pyramid_frame_follow_dialog_open = True
        try:
            confirmed = self._confirm_frame_navigation()
        finally:
            self._pyramid_frame_follow_dialog_open = False
        if not confirmed:
            return
        self.set_current_frame_id(candidate, center=False, emit_signal=True)
        self.frameNavigationRequested.emit(candidate)
