from __future__ import annotations

import os
import copy
from pathlib import Path

from neuralimage.application.dto import clone_main_window_state
from neuralimage.application.services import (
    ActiveTaskMutationError,
    TaskRuntimeContext,
    build_processing_start_error_message,
    build_workflow_parameters,
)
from neuralimage.application.services.training_artifacts import build_training_artifact_dir
from neuralimage.infrastructure.config.state_store import WORKFLOW_SNAPSHOT_FILENAME, save_workflow_snapshot
from neuralimage.lib.data_interfaces import WorkMode


def on_start_requested(presenter) -> None:
    presenter._save_windows_to_qsettings()
    presenter._update_main_window_state()
    presenter._update_settings_window_state()
    validation_error = build_processing_start_error_message(
        presenter.main_window_state,
        presenter.settings_state,
    )
    configuration_errors = getattr(getattr(presenter, "settings_panel", None), "_configuration_errors", ())
    if configuration_errors:
        validation_error = "\n".join(
            filter(
                None,
                (
                    validation_error,
                    *(message for _key, message in configuration_errors),
                ),
            )
        )
    if validation_error:
        presenter.view.show_warning.emit(validation_error)
        presenter.message_bus.publish("logging", validation_error.replace("\n", " | "))
        return

    task = presenter._processing_session.enqueue_task(
        main_state=clone_main_window_state(presenter.main_window_state),
        settings_state=copy.deepcopy(presenter.settings_state),
    )
    from neuralimage.remote.ui import remote_url

    # Kraken already selected the execution host and staged its private inputs.
    selected_url = None if getattr(presenter, "kraken_recognition_inputs", None) else remote_url()
    task.runtime.execution_mode = "remote" if selected_url is not None else "local"
    task.runtime.remote_url = selected_url or ""
    presenter.message_bus.publish("logging", f"Задача #{task.task_id} добавлена в очередь.")
    presenter._refresh_queue_view(selected_task_id=task.task_id)
    presenter._start_next_task_if_possible()


def on_stop_requested(presenter) -> None:
    if presenter.neuaral_handler is None:
        return
    presenter.neuaral_handler.stop()
    active_task = presenter._processing_session.request_stop()
    if active_task is not None:
        presenter.message_bus.publish("logging", f"Остановлена активная задача #{active_task.task_id}.")


def on_queue_pause_continue_requested(presenter, row: int) -> None:
    task = presenter._processing_session.get_task_by_index(row)
    if task is None:
        return
    if presenter._processing_session.active_task is task:
        presenter._processing_session.request_pause_active()
        if presenter.neuaral_handler is not None:
            pause = getattr(presenter.neuaral_handler, "pause", None)
            if callable(pause):
                pause()
            else:
                presenter.neuaral_handler.stop()
        presenter.message_bus.publish("logging", f"Для задачи #{task.task_id} запрошена пауза.")
        presenter._refresh_queue_view(selected_task_id=task.task_id)
        return
    resumed = presenter._processing_session.resume_task_by_index(row)
    if resumed is None:
        return
    presenter.message_bus.publish("logging", f"Задача #{resumed.task_id} снята с паузы.")
    presenter._refresh_queue_view(selected_task_id=resumed.task_id)
    presenter._start_next_task_if_possible()


def remove_queue_row(presenter, row: int) -> None:
    task = presenter._processing_session.get_task_by_index(row)
    if task is not None and presenter._processing_session.active_task is task:
        presenter._processing_session.request_stop()
        if presenter.neuaral_handler is not None:
            presenter.neuaral_handler.stop()
        presenter.message_bus.publish("logging", f"Остановлена активная задача #{task.task_id}.")
        presenter._refresh_queue_view(selected_row=row)
        return
    try:
        task = presenter._processing_session.remove_task_by_index(row)
    except ActiveTaskMutationError as error:
        presenter.message_bus.publish("logging", f"Нельзя убрать активную задачу #{error.task_id}.")
        return
    if task is None:
        return
    presenter.message_bus.publish("logging", f"Задача #{task.task_id} удалена из очереди.")
    queue_size = len(presenter._processing_session.queue_snapshot())
    presenter._refresh_queue_view(selected_row=min(row, queue_size - 1))


def on_queue_properties_requested(presenter, row: int, *, dialog_cls) -> None:
    task = presenter._processing_session.get_task_by_index(row)
    snapshot = presenter._processing_session.queue_snapshot()
    if task is None or row < 0 or row >= len(snapshot):
        return

    dialog = dialog_cls(
        task_id=task.task_id,
        status=snapshot[row].status,
        paused=task.paused,
        main_window_state=task.main_window_state,
        settings_state=task.settings_state,
        parent=presenter.view,
    )
    dialog.restore_requested.connect(presenter._on_task_restore_requested)
    dialog.exec()


def on_task_restore_requested(presenter, main_state, settings_state) -> None:
    presenter._restore_task_state_to_ui(main_state, settings_state)


def on_queue_pause_toggle_requested(presenter) -> None:
    row = presenter.view.get_selected_queue_row()
    try:
        task = presenter._processing_session.toggle_pause_by_index(row)
    except ActiveTaskMutationError as error:
        presenter.message_bus.publish("logging", f"Нельзя поставить на паузу активную задачу #{error.task_id}.")
        return
    if task is None:
        return
    state = "поставлена на паузу" if task.paused else "снята с паузы"
    presenter.message_bus.publish("logging", f"Задача #{task.task_id} {state}.")
    presenter._refresh_queue_view(selected_task_id=task.task_id)
    presenter._start_next_task_if_possible()


def on_queue_task_name_changed(presenter, row: int, display_name: str) -> None:
    presenter._processing_session.rename_task_by_index(row, display_name)
    presenter._refresh_queue_view(selected_row=row)


def on_queue_retry_requested(presenter, row: int) -> None:
    task = presenter._processing_session.restart_task_by_index(row)
    if task is None:
        return
    presenter.message_bus.publish("logging", f"Задача #{task.task_id} перезапущена с начала.")
    presenter._refresh_queue_view(selected_task_id=task.task_id)
    presenter._start_next_task_if_possible()


def on_queue_move_requested(presenter, row: int, direction: int) -> None:
    try:
        task = (
            presenter._processing_session.move_task_up_by_index(row)
            if direction < 0
            else presenter._processing_session.move_task_down_by_index(row)
        )
    except ActiveTaskMutationError as error:
        presenter.message_bus.publish("logging", f"Нельзя переместить активную задачу #{error.task_id}.")
        return
    if task is None:
        presenter._refresh_queue_view()
        return
    presenter._refresh_queue_view(selected_task_id=task.task_id)


def on_queue_rows_reordered(presenter, source_row: int, target_row: int) -> None:
    try:
        task = presenter._processing_session.move_task_by_index(source_row, target_row)
    except ActiveTaskMutationError as error:
        presenter.message_bus.publish("logging", f"Нельзя переместить активную задачу #{error.task_id}.")
        presenter._refresh_queue_view()
        return
    presenter._refresh_queue_view(selected_task_id=None if task is None else task.task_id)


def on_queue_report_requested(presenter, row: int) -> None:
    task = presenter._processing_session.get_task_by_index(row)
    snapshot = presenter._processing_session.queue_snapshot()
    if task is None or row < 0 or row >= len(snapshot):
        return
    message = snapshot[row].error_message or "Причина ошибки не сохранена."
    presenter.view.show_warning.emit(message)


def on_metrics_message(presenter, data) -> None:
    if not isinstance(data, dict):
        return
    metric_type = data.get("type")
    if metric_type == "workflow_phase":
        active_task = presenter._processing_session.active_task
        if active_task is not None:
            active_task.runtime.phase = str(data.get("phase", "") or "")
        return
    if metric_type == "training_completed":
        active_task = presenter._processing_session.active_task
        if active_task is not None:
            active_task.runtime.training_completed = True
            active_task.runtime.trained_model_path = Path(str(data.get("model_path", "")))
            active_task.runtime.training_checkpoint = Path(str(data.get("checkpoint_path", "")))
        return
    if metric_type == "training_paused":
        active_task = presenter._processing_session.active_task
        if active_task is not None:
            active_task.runtime.training_checkpoint = Path(str(data.get("checkpoint_path", "")))
            active_task.runtime.next_epoch = int(data.get("epoch", 0) or 0)
            active_task.runtime.next_batch = int(data.get("next_batch", 0) or 0)
        return
    if metric_type == "recognition_completed":
        active_task = presenter._processing_session.active_task
        if active_task is not None:
            active_task.runtime.last_recognized_file = str(data.get("source_path", "") or "")
        return
    if metric_type not in {
        "train_epoch_progress",
        "train_batch_progress",
        "validation_progress",
        "recognition_progress",
    }:
        return
    current = int(data.get("current", 0) or 0)
    total = int(data.get("total", 0) or 0)
    if metric_type in {"train_epoch_progress", "train_batch_progress", "validation_progress"}:
        presenter._processing_session.update_active_training_progress(metric_type, current, total)
    else:
        presenter._processing_session.update_active_progress(current, total)
    active_task = presenter._processing_session.active_task
    if active_task is not None:
        active_task.runtime.phase = metric_type
        if metric_type == "train_epoch_progress":
            presenter.view.update_task_queue_item_training_progress(
                active_task.task_id,
                epoch_current=current,
                epoch_total=total,
            )
        elif metric_type == "train_batch_progress":
            presenter.view.update_task_queue_item_training_progress(
                active_task.task_id,
                batch_current=current,
                batch_total=total,
            )
        elif metric_type == "validation_progress":
            presenter.view.update_task_queue_item_training_progress(
                active_task.task_id,
                validation_current=current,
                validation_total=total,
            )
        else:
            presenter.view.update_task_queue_item_progress(
                active_task.task_id,
                current,
                total,
                metric_type,
            )


def on_error_message(presenter, data) -> None:
    active_task = presenter._processing_session.active_task
    if active_task is None:
        return
    presenter._processing_session.set_active_error(str(data) if data is not None else "")
    presenter._refresh_queue_view(selected_task_id=active_task.task_id)


def _format_work_mode_label(presenter, work_mode: str) -> str:
    texts = presenter.view._main_texts()
    mapping = {
        WorkMode.train_and_recognition.value: texts.get("mode_train_and_rec", "Train and recognize"),
        WorkMode.recognition_only.value: texts.get("mode_rec", "Recognition only"),
        WorkMode.train_only.value: texts.get("mode_train", "Training only"),
        WorkMode.continue_training.value: texts.get("mode_continue_training", "Continue training"),
        WorkMode.further_training.value: texts.get("mode_ft_and_rec", "Continue training and recognize"),
    }
    return str(mapping.get(work_mode, work_mode))


def refresh_queue_view(presenter, *, selected_row: int = -1, selected_task_id: int | None = None) -> None:
    items: list[dict] = []
    resolved_selected_row = selected_row
    texts = presenter.view._main_texts()
    status_map = {
        "waiting": texts.get("queue_status_waiting", "waiting"),
        "pausing": texts.get("queue_status_pausing", "pausing"),
        "paused": texts.get("queue_status_paused", "paused"),
        "stopped": texts.get("queue_status_stopped", "stopped"),
        "in_progress": texts.get("queue_status_in_progress", "in progress"),
        "finished_success": texts.get("queue_status_finished_success", "finished successfully"),
        "finished_error": texts.get("queue_status_finished_error", "finished with error"),
    }
    for index, task in enumerate(presenter._processing_session.queue_snapshot()):
        status = status_map.get(task.status, task.status)
        items.append(
            {
                "task_id": task.task_id,
                "work_mode": task.work_mode,
                "work_mode_label": _format_work_mode_label(presenter, task.work_mode),
                "display_name": task.display_name,
                "status": task.status,
                "status_label": status,
                "error_message": task.error_message,
                "progress_current": task.progress_current,
                "progress_total": task.progress_total,
                "progress_kind": task.progress_kind,
                "epoch_progress_current": task.epoch_progress_current,
                "epoch_progress_total": task.epoch_progress_total,
                "batch_progress_current": task.batch_progress_current,
                "batch_progress_total": task.batch_progress_total,
                "validation_progress_current": task.validation_progress_current,
                "validation_progress_total": task.validation_progress_total,
            }
        )
        if selected_task_id is not None and task.task_id == selected_task_id:
            resolved_selected_row = index
    presenter.view.set_task_queue_items(items, resolved_selected_row)


def start_next_task_if_possible(presenter) -> None:
    handler = presenter.neuaral_handler
    is_running = False
    if handler is not None:
        is_running_method = getattr(handler, "isRunning", None)
        if callable(is_running_method):
            is_running = bool(is_running_method())

    decision = presenter._processing_session.next_task_to_start(worker_running=is_running)
    if decision.worker_busy:
        return
    next_task = decision.task
    if next_task is None:
        presenter.view.toggle_start_stop.emit(False)
        return

    presenter._refresh_queue_view(selected_task_id=next_task.task_id)
    presenter.view.toggle_start_stop.emit(True)
    presenter._start_task(next_task)


def start_task(
    presenter,
    task,
    *,
    handler_thread_cls,
    workflow_builder=build_workflow_parameters,
    artifact_dir_builder=build_training_artifact_dir,
    workflow_snapshot_saver=save_workflow_snapshot,
    workflow_snapshot_filename: str = WORKFLOW_SNAPSHOT_FILENAME,
) -> None:
    from neuralimage.remote.ui import remote_url

    runtime = getattr(task, "runtime", None)
    if runtime is None:
        runtime = TaskRuntimeContext()
        task.runtime = runtime
    url = task.runtime.remote_url or remote_url()
    if task.runtime.execution_mode is not None:
        url = task.runtime.remote_url if task.runtime.execution_mode == "remote" else None
    managed_inputs = getattr(presenter, "kraken_recognition_inputs", None)
    if managed_inputs:
        url = None
    if url is not None:
        from neuralimage.remote.qt_worker import RemoteJobThread

        presenter.neuaral_handler = RemoteJobThread(
            url=url,
            main_state=task.main_window_state,
            settings_state=task.settings_state,
            message_bus=presenter.message_bus,
            job_id=task.runtime.remote_job_id,
            request_key=task.runtime.remote_request_key,
        )
        task.runtime.remote_url = url
        presenter.neuaral_handler.job_created.connect(lambda job: setattr(task.runtime, "remote_job_id", job))
        presenter.neuaral_handler.ask.connect(presenter._thread_ask)
        presenter.neuaral_handler.finished.connect(presenter._on_task_finished)
        presenter.neuaral_handler.start()
        return
    os.environ["NEURALIMAGE_TORCH_COMPILE"] = "1" if task.settings_state.torch_compile_enabled else "0"
    presenter.message_bus.publish(
        "logging",
        f"torch.compile {'enabled' if task.settings_state.torch_compile_enabled else 'disabled'} by UI setting.",
    )
    work_mode, training_settings, recognition_parameters = workflow_builder(
        task.main_window_state,
        task.settings_state,
    )
    if managed_inputs and work_mode == WorkMode.recognition_only:
        recognition_parameters.source_files = list(managed_inputs)
        recognition_parameters.binarize_output = True
        recognition_parameters.lossless_binary_png = True
    if (
        runtime.training_completed
        and work_mode in (WorkMode.train_and_recognition, WorkMode.further_training)
        and runtime.trained_model_path is not None
    ):
        work_mode = WorkMode.recognition_only
        recognition_parameters.model = runtime.trained_model_path
    if work_mode is None:
        presenter.message_bus.publish("error", f"Задача #{task.task_id}: не удалось определить режим работы.")
        presenter._processing_session.drop_task(task.task_id)
        presenter.view.toggle_start_stop.emit(False)
        presenter._refresh_queue_view()
        presenter._start_next_task_if_possible()
        return

    if work_mode in (
        WorkMode.train_only,
        WorkMode.continue_training,
        WorkMode.train_and_recognition,
        WorkMode.further_training,
    ):
        try:
            artifact_dir = runtime.artifact_dir
            if artifact_dir is None:
                kraken_output = getattr(presenter, "kraken_training_output_directory", None)
                if kraken_output is not None or getattr(presenter, "kraken_dataset_source", None) is not None:
                    artifact_dir = Path(kraken_output or task.main_window_state.result_folder)
                    artifact_dir.mkdir(parents=True, exist_ok=True)
                else:
                    artifact_dir = artifact_dir_builder(
                        task.main_window_state,
                        task.settings_state,
                        work_mode,
                    )
                runtime.artifact_dir = artifact_dir
            training_settings.artifact_dir = artifact_dir
            training_settings.resume_from_checkpoint = bool(runtime.training_checkpoint)
            snapshot_path = workflow_snapshot_saver(
                task.main_window_state,
                task.settings_state,
                destination=artifact_dir / workflow_snapshot_filename,
                workflow_snapshot=(work_mode, training_settings, recognition_parameters),
            )
            presenter.message_bus.publish("logging", f"Артефакты запуска будут сохранены в {artifact_dir}.")
            presenter.message_bus.publish("logging", f"Параметры запуска сохранены в {snapshot_path}.")
        except OSError as error:
            presenter.message_bus.publish("error", f"Не удалось сохранить параметры запуска: {error}")

    if recognition_parameters is not None:
        manifest_path = Path(recognition_parameters.result_folder) / ".neuralimage-recognition-progress.json"
        recognition_parameters.resume_manifest_path = manifest_path
        recognition_parameters.resume_from_manifest = bool(runtime.recognition_manifest)
        if runtime.recognition_manifest is None:
            runtime.recognition_manifest = manifest_path

    source_arguments = {}
    if getattr(presenter, "kraken_dataset_source", None) is not None:
        source_arguments["dataset_source"] = presenter.kraken_dataset_source
    presenter.neuaral_handler = handler_thread_cls(
        work_mode=work_mode,
        recognition_parameters=recognition_parameters,
        tranining_parameters=training_settings,
        message_bus=presenter.message_bus,
        callback=presenter._on_stop_requested,
        **source_arguments,
    )
    presenter.neuaral_handler.ask.connect(presenter._thread_ask)
    presenter.neuaral_handler.finished.connect(presenter._on_task_finished)
    presenter.neuaral_handler.start()
    presenter.message_bus.publish("logging", f"Запущена задача #{task.task_id}.")


def on_task_finished(presenter) -> None:
    remote_status = getattr(presenter.neuaral_handler, "remote_status", None)
    if remote_status == "paused":
        presenter._processing_session.request_pause_active()
    elif remote_status == "cancelled":
        presenter._processing_session.request_stop()
    result = presenter._processing_session.complete_active_task()
    if result.task is not None:
        if result.paused:
            presenter.message_bus.publish("logging", f"Задача #{result.task.task_id} поставлена на паузу.")
        elif result.stop_requested:
            presenter.message_bus.publish("logging", f"Задача #{result.task.task_id} остановлена.")
        elif result.task.error_message:
            presenter.message_bus.publish("logging", f"Задача #{result.task.task_id} завершена с ошибкой.")
        else:
            presenter.message_bus.publish("logging", f"Задача #{result.task.task_id} завершена.")
    presenter.neuaral_handler = None
    presenter._refresh_queue_view()
    presenter._start_next_task_if_possible()
