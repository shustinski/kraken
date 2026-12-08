"""View the original image for each assigned frame without exporting a work package."""
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from PIL.ImageQt import ImageQt
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QDialog, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
)

from kraken_manager.domain.project import RepresentationKind
from kraken_manager.domain.planning import WorkScope
from kraken_hub.presentation.qt.parts.send_selection_review import _run_issue_io


def _assigned_images(service, project_id, scope):
    if len(scope.layer_ids) != 1:
        raise ValueError("Для просмотра нужен один слой.")
    layer_id = scope.layer_ids[0]
    images = [rep for rep in service.list_representations(project_id, layer_id)
              if rep.kind is RepresentationKind.IMAGE]
    active = [rep for rep in images if rep.active]
    choices = active or images
    if len(choices) != 1:
        raise ValueError("Для просмотра выберите текущее представление изображений в слое задачи.")
    filters = {"frame_id": scope.frame_ids[0]} if len(scope.frame_ids) == 1 else {}
    cells = service.frame_cells(project_id, layer_id, choices[0].id, **filters)
    if not scope.frame_ids:
        available = tuple(cell for cell in cells if cell.artifact_version_id)
        if not available:
            raise ValueError("В слое задачи нет изображений для просмотра.")
        return sorted(available, key=lambda cell: (cell.y, cell.x))
    wanted = set(scope.frame_ids)
    selected = {cell.frame_id: cell for cell in cells if cell.frame_id in wanted and cell.artifact_version_id}
    if missing := len(wanted - selected.keys()):
        raise ValueError(f"В слое отсутствуют изображения для {missing} кадров задачи.")
    return tuple(selected[frame_id] for frame_id in scope.frame_ids)


def _load_image(service, project_id, cell):
    version = service.artifact_version(project_id, cell.artifact_version_id)
    if version is None or version.sha256 != cell.sha256:
        raise ValueError(f"Недоступна версия изображения кадра {cell.x}, {cell.y}.")
    with TemporaryDirectory(prefix="kraken-frame-view-") as directory:
        target = Path(directory) / ("frame" + Path(version.filename).suffix)
        service.export_artifact_version(project_id, version, target)
        with Image.open(target) as image:
            if image.mode.startswith("I;16"):
                return ImageQt(image.convert("I").point(lambda v: v / 256).convert("L")).copy()
            return ImageQt(image.convert("RGB")).copy()


def open_work_frames(controller, project_id: str, scope: WorkScope) -> bool:
    service = controller.service
    try:
        cells = _run_issue_io(controller, "Подготовка кадров задачи…",
                              lambda: _assigned_images(service, project_id, scope), title="Кадры задачи")
    except (ValueError, OSError, RuntimeError) as exc:
        controller._error(str(exc))
        return False

    dialog = QDialog(controller.shell)
    dialog.setWindowTitle("Кадры задачи")
    dialog.resize(950, 720)
    layout = QVBoxLayout(dialog)
    scene = QGraphicsScene(dialog)
    view = QGraphicsView(scene)
    view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
    layout.addWidget(view)
    if scope.frame_ids and len(cells) > 1:
        layout.addWidget(QLabel("Чтобы подтвердить просмотр диапазона, откройте каждый назначенный кадр."))
    controls = QHBoxLayout()
    layout.addLayout(controls)
    previous = QPushButton("Предыдущий")
    caption = QLabel()
    caption.setObjectName("workFramePosition")
    following = QPushButton("Следующий")
    fit = QPushButton("Вписать")
    actual_size = QPushButton("1:1")
    for widget in (previous, caption, following, fit, actual_size):
        controls.addWidget(widget)
    index = 0
    viewed = set()

    def fit_image():
        view.fitInView(scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def show_frame(position):
        nonlocal index
        cell = cells[position]
        try:
            image = _run_issue_io(controller, "Открытие изображения…", lambda: _load_image(service, project_id, cell),
                                  title="Кадры задачи")
        except (ValueError, OSError, RuntimeError) as exc:
            controller._error(str(exc))
            return False
        index = position
        viewed.add(index)
        scene.clear()
        scene.setSceneRect(scene.addPixmap(QPixmap.fromImage(image)).boundingRect())
        fit_image()
        caption.setText(f"Кадр {cell.x}, {cell.y} · {index + 1} из {len(cells)}")
        previous.setEnabled(index > 0)
        following.setEnabled(index + 1 < len(cells))
        return True

    previous.clicked.connect(lambda: show_frame(index - 1))
    following.clicked.connect(lambda: show_frame(index + 1))
    actual_size.clicked.connect(view.resetTransform)
    fit.clicked.connect(fit_image)
    if not show_frame(0):
        dialog.deleteLater()
        return False
    dialog.show()
    fit_image()
    dialog.exec()
    dialog.deleteLater()
    return not scope.frame_ids or len(viewed) == len(cells)
