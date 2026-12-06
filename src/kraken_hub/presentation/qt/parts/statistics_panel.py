"""manager_app: statistics panel."""

from __future__ import annotations
from kraken_hub.application.workspace import ProjectWorkspaceService


def _statistics_panel(
    service: ProjectWorkspaceService,
    principal=None,
    *,
    background_workers=None,
    async_reads=False,
    defer_until_shown=False,
):
    from datetime import UTC, datetime

    from PyQt6.QtCore import QDateTime, Qt
    from PyQt6.QtWidgets import (
        QComboBox,
        QDateTimeEdit,
        QDialog,
        QDialogButtonBox,
        QFileDialog,
        QGridLayout,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QMenu,
        QMessageBox,
        QPushButton,
        QScrollArea,
        QStackedWidget,
        QTableWidget,
        QTableWidgetItem,
        QTabWidget,
        QVBoxLayout,
        QWidget,
    )

    from kraken_manager.infrastructure.reports import (
        ActivityRecord,
        METRIC_DEFINITIONS,
        ReportFilters,
        ReportGranularity,
        ReportService,
        format_metric_value,
        metric_definition,
        present_metrics,
    )

    from kraken_hub.presentation.qt.statistics_widgets import MetricChartWidget

    host = QWidget()
    layout = QVBoxLayout(host)
    controls = QHBoxLayout()
    project = QComboBox()
    project.setObjectName("statisticsProjectFilter")
    project.addItem("Все проекты", None)
    initial_projects = () if async_reads else service.list_projects(include_archived=True)
    for item in sorted(
        initial_projects,
        key=lambda value: (value.name.casefold(), str(value.id)),
    ):
        archived = item.state.value == "archived"
        project.addItem(
            f"{item.name} (архивный)" if archived else item.name,
            str(item.id),
        )
    start = QDateTimeEdit(QDateTime.currentDateTime().addDays(-30))
    end = QDateTimeEdit(QDateTime.currentDateTime())
    start.setObjectName("statisticsStart")
    end.setObjectName("statisticsEnd")
    start.setDisplayFormat("dd.MM.yyyy HH:mm")
    end.setDisplayFormat("dd.MM.yyyy HH:mm")
    start.setCalendarPopup(True)
    end.setCalendarPopup(True)
    refresh_button = QPushButton("Обновить")
    export_button = QPushButton("Экспорт")
    export_menu = QMenu(export_button)
    export_button.setMenu(export_menu)
    csv_action = export_menu.addAction("CSV")
    xlsx_action = export_menu.addAction("XLSX")
    controls.addWidget(QLabel("Проект"))
    controls.addWidget(project)
    controls.addWidget(QLabel("Период с"))
    controls.addWidget(start)
    controls.addWidget(QLabel("По"))
    controls.addWidget(end)
    controls.addWidget(refresh_button)
    controls.addWidget(export_button)
    controls.addStretch(1)
    layout.addLayout(controls)

    tabs = QTabWidget()
    tabs.setObjectName("statisticsTabs")
    table = QTableWidget(0, 2)
    table.setObjectName("statisticsSummary")
    table.setHorizontalHeaderLabels(("Показатель", "Значение"))
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
    summary = QWidget()
    summary_layout = QVBoxLayout(summary)
    highlights = QHBoxLayout()
    highlight_titles = {
        "reported_effort_hours": "Учтено часов",
        "overdue": "События с просрочкой",
        "changes_requested": "Возвраты на доработку",
        "accepted": "Принято за период",
    }
    highlight_buttons = {}
    for key, title in highlight_titles.items():
        button = QPushButton(f"{title}\n—")
        button.setObjectName(f"statisticsMetric_{key}")
        button.setEnabled(False)
        button.setToolTip(metric_definition(key).description)
        button.clicked.connect(lambda _checked=False, metric=key: open_metric(metric))
        highlight_buttons[key] = button
        highlights.addWidget(button, 1)
    summary_layout.addLayout(highlights)
    accepted_definition = next(definition for definition in METRIC_DEFINITIONS if definition.key == "accepted")
    accepted_chart = MetricChartWidget(accepted_definition, title="Принято по неделям")
    accepted_chart.setObjectName("statisticsAcceptedOverview")
    accepted_chart.setMinimumHeight(144)
    accepted_chart.setMaximumHeight(180)
    summary_layout.addWidget(accepted_chart)
    metrics_toggle = QPushButton("Все показатели")
    metrics_toggle.setCheckable(True)
    metrics_toggle.toggled.connect(table.setVisible)
    table.hide()
    summary_layout.addWidget(metrics_toggle, 0, Qt.AlignmentFlag.AlignLeft)
    summary_layout.addWidget(table, 1)
    summary_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
    tabs.addTab(summary, "Сводка")

    granularities = (
        (ReportGranularity.DAY, "По дням"),
        (ReportGranularity.WEEK, "По неделям"),
        (ReportGranularity.MONTH, "По месяцам"),
        (ReportGranularity.YEAR, "По годам"),
    )
    charts: dict[ReportGranularity, dict[str, MetricChartWidget]] = {}
    dynamics = QWidget()
    dynamics_layout = QVBoxLayout(dynamics)
    grouping = QComboBox()
    grouping.setObjectName("statisticsGrouping")
    grouping.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
    dynamics_layout.addWidget(grouping, 0, Qt.AlignmentFlag.AlignLeft)
    series_stack = QStackedWidget()
    dynamics_layout.addWidget(series_stack, 1)
    for granularity, title in granularities:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        chart_host = QWidget()
        chart_layout = QGridLayout(chart_host)
        chart_layout.setContentsMargins(8, 8, 8, 8)
        chart_layout.setSpacing(10)
        granularity_charts: dict[str, MetricChartWidget] = {}
        for index, definition in enumerate(METRIC_DEFINITIONS):
            chart = MetricChartWidget(definition)
            chart.setObjectName(f"statisticsChart_{granularity.value}_{definition.key}")
            chart_layout.addWidget(chart, index // 2, index % 2)
            granularity_charts[definition.key] = chart
        chart_layout.setColumnStretch(0, 1)
        chart_layout.setColumnStretch(1, 1)
        scroll.setWidget(chart_host)
        grouping.addItem(title)
        series_stack.addWidget(scroll)
        charts[granularity] = granularity_charts
    grouping.currentIndexChanged.connect(series_stack.setCurrentIndex)
    tabs.addTab(dynamics, "Динамика")
    layout.addWidget(tabs)
    reports = ReportService()
    local_timezone = datetime.now().astimezone().tzinfo or UTC

    def filters() -> ReportFilters:
        start_at = datetime.fromtimestamp(start.dateTime().toSecsSinceEpoch(), UTC).replace(
            second=0,
            microsecond=0,
        )
        end_at = datetime.fromtimestamp(end.dateTime().toSecsSinceEpoch(), UTC).replace(
            second=59,
            microsecond=999999,
        )
        selected_project = project.currentData()
        project_ids = frozenset((str(selected_project),)) if selected_project else frozenset()
        return ReportFilters(start_at, end_at, project_ids=project_ids)

    host._report_worker = None
    host._project_catalog_loaded = not async_reads
    calculated_filters = None
    calculated_metrics = None
    calculated_records = None

    def sync_metric_buttons():
        try:
            current = calculated_filters == filters()
        except ValueError:
            current = False
        enabled = current and host._report_worker is None
        for button in highlight_buttons.values():
            button.setEnabled(enabled)
            if calculated_filters is not None:
                button.setStatusTip("" if current else "Обновите статистику для выбранного проекта и периода")

    project.currentIndexChanged.connect(sync_metric_buttons)
    start.dateTimeChanged.connect(sync_metric_buttons)
    end.dateTimeChanged.connect(sync_metric_buttons)

    def run(call, success, title):
        if not async_reads:
            try:
                success(call())
            except Exception as exc:
                QMessageBox.warning(host, title, str(exc))
            return
        if host._report_worker is not None:
            return
        from kraken_hub.presentation.qt.parts.layer_create_thread import _BackgroundCallThread

        worker = _BackgroundCallThread(call, parent=host)
        host._report_worker = worker
        sync_metric_buttons()
        for control in (refresh_button, export_button, project, start, end):
            control.setEnabled(False)
        if background_workers is not None:
            background_workers.add(worker)

        def loaded(value):
            try:
                success(value)
            except Exception as exc:
                QMessageBox.warning(host, title, str(exc))

        worker.succeeded.connect(loaded)
        worker.failed.connect(lambda message: QMessageBox.warning(host, title, message))

        def finished():
            if background_workers is not None:
                background_workers.discard(worker)
            host._report_worker = None
            for control in (refresh_button, export_button, project, start, end):
                control.setEnabled(True)
            sync_metric_buttons()

        worker.finished.connect(finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def project_history(report_filters):
        if report_filters.project_ids:
            project_id = next(iter(report_filters.project_ids))
            return tuple(
                event if isinstance(event, ActivityRecord) else ActivityRecord.from_event(event)
                for event in service.history(project_id, as_of=report_filters.end)
            )
        return tuple(service.activity_records(as_of=report_filters.end))

    def refresh() -> None:
        try:
            selected_filters = filters()
            selected_project = project.currentData()
        except Exception as exc:
            QMessageBox.warning(host, "Не удалось рассчитать статистику", str(exc))
            return

        def calculate():
            projects = tuple(service.list_projects(include_archived=True)) if not host._project_catalog_loaded else None
            records = None
            server_statistics = getattr(service, "statistics", None)
            if selected_project and callable(server_statistics) and service.is_remote_project(selected_project):
                metrics, remote_series = server_statistics(
                    selected_project,
                    start=selected_filters.start,
                    end=selected_filters.end,
                    timezone=local_timezone,
                )
                series_by_granularity = {
                    granularity: remote_series[granularity.value] for granularity, _title in granularities
                }
                if "reported_effort_hours" in metrics.values:
                    return metrics, series_by_granularity, projects, selected_filters, records
                # Older servers still expose the original events needed to compute the new metric.
                records = project_history(selected_filters)
            if records is None:
                records = project_history(selected_filters)
            metrics = reports.aggregate(records, selected_filters)
            series_by_granularity = {
                granularity: reports.aggregate_series(
                    records,
                    selected_filters,
                    granularity,
                    timezone=local_timezone,
                )
                for granularity, _title in granularities
            }
            return metrics, series_by_granularity, projects, selected_filters, records

        run(calculate, show_metrics, "Не удалось рассчитать статистику")

    def show_metrics(result):
        nonlocal calculated_filters, calculated_metrics, calculated_records
        metrics, series_by_granularity, projects, calculated_filters, calculated_records = result
        calculated_metrics = metrics
        if projects is not None:
            for item in sorted(projects, key=lambda value: (value.name.casefold(), str(value.id))):
                project.addItem(
                    f"{item.name} (архивный)" if item.state.value == "archived" else item.name, str(item.id)
                )
            host._project_catalog_loaded = True
        presented = present_metrics(metrics.values)
        accepted_chart.set_series(
            series_by_granularity[ReportGranularity.WEEK].buckets, metrics.values.get("accepted", 0)
        )
        table.setRowCount(len(presented))
        for row, metric in enumerate(presented):
            key = metric.definition.key
            if key in highlight_buttons:
                highlight_buttons[key].setText(f"{highlight_titles[key]}\n{metric.formatted_value}")
            name_item = QTableWidgetItem(metric.definition.label)
            name_item.setToolTip(metric.definition.description)
            value_item = QTableWidgetItem(metric.formatted_value)
            value_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            table.setItem(row, 0, name_item)
            table.setItem(row, 1, value_item)
        for granularity, series in series_by_granularity.items():
            for definition in METRIC_DEFINITIONS:
                charts[granularity][definition.key].set_series(
                    series.buckets,
                    metrics.values.get(definition.key, 0),
                )
        sync_metric_buttons()

    def open_metric(key):
        if not highlight_buttons[key].isEnabled():
            return
        report_filters = calculated_filters
        event_ids = calculated_metrics.event_ids_by_metric.get(key)
        project_name = project.currentText()
        project_names = {project.itemData(index): project.itemText(index) for index in range(project.count())}
        title = highlight_titles[key]
        effort_metric = key == "reported_effort_hours"
        definition = metric_definition(key)

        def load_rows():
            if not event_ids and not calculated_metrics.values.get(key):
                return (), None
            records = calculated_records if calculated_records is not None else project_history(report_filters)
            # Servers predating overdue drill-down return its count without event IDs.
            ids = event_ids
            if ids is None:
                ids = reports.aggregate(records, report_filters).event_ids_by_metric[key]
                if key == "overdue" and len(ids) != calculated_metrics.values[key]:
                    raise ValueError("Состав событий изменился. Обновите статистику.")
            requested = set(ids)
            matching = {
                record.event_id: record
                for record in records
                if record.event_id in requested and report_filters.matches(record)
            }
            if matching.keys() != requested:
                raise ValueError("Часть событий отчёта недоступна. Обновите статистику и повторите попытку.")
            effort = reports.recorded_work_effort(records, report_filters) if effort_metric else {}
            works: dict[tuple[str, str], tuple[str, datetime, float]] = {}
            for event_id in ids:
                record = matching[event_id]
                if effort_metric:
                    contribution = effort[event_id]
                    work_id, work_name = contribution.item_id, contribution.title
                    value = contribution.hours
                else:
                    batch_id = record.payload.get("review_batch_id") or record.payload.get("work_order_id")
                    work_id = str(batch_id or record.payload.get("item_id") or event_id)
                    work_name = record.payload.get("title")
                    if not work_name:
                        work_name = "Работа с просрочкой" if key == "overdue" else "Результат проверки"
                        if batch_id:
                            work_name = f"Пакет проверки {str(batch_id)[:8]}"
                    value = 1
                identity = (record.project_id, work_id)
                previous = works.get(identity)
                works[identity] = (str(work_name), record.recorded_at, value + (previous[2] if previous else 0))
            rows = [
                (
                    name,
                    project_names.get(project_id, project_id),
                    at.astimezone().strftime("%d.%m.%Y %H:%M"),
                    format_metric_value(definition, value),
                )
                for (project_id, _), (name, at, value) in works.items()
            ]
            return rows, records

        def show_rows(result):
            nonlocal calculated_records
            rows, records = result
            if records is not None:
                calculated_records = records
            dialog = QDialog(host)
            dialog.setObjectName("statisticsMetricDetails")
            dialog.setWindowTitle(title)
            dialog.setWindowModality(Qt.WindowModality.WindowModal)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            dialog.resize(710, 430)
            details_layout = QVBoxLayout(dialog)
            begin, finish = (
                at.astimezone().strftime("%d.%m.%Y %H:%M") for at in (report_filters.start, report_filters.end)
            )
            scope = QLabel(f"Проект: {project_name}\nПериод: {begin} — {finish}")
            scope.setTextFormat(Qt.TextFormat.PlainText)
            scope.setObjectName("statisticsMetricScope")
            details_layout.addWidget(scope)
            if rows:
                details = QTableWidget(len(rows), 4, dialog)
                details.setObjectName("statisticsMetricWorks")
                details.setHorizontalHeaderLabels(
                    ("Работа", "Проект", "Последняя запись", "Часы" if effort_metric else "Событий")
                )
                details.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
                details.verticalHeader().hide()
                details.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
                details.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
                for row, values in enumerate(rows):
                    for column, value in enumerate(values):
                        details.setItem(row, column, QTableWidgetItem(value))
                details_layout.addWidget(details, 1)
            else:
                details_layout.addWidget(QLabel("За этот период в расчёт не вошло ни одной работы."), 1)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            buttons.rejected.connect(dialog.reject)
            details_layout.addWidget(buttons)
            dialog.show()

        run(load_rows, show_rows, "Не удалось открыть список работ")

    def export(extension: str) -> None:
        destination, _ = QFileDialog.getSaveFileName(
            host,
            "Экспорт статистики",
            f"kraken-report.{extension}",
            f"{extension.upper()} (*.{extension})",
            options=QFileDialog.Option.DontUseNativeDialog,
        )
        if not destination:
            return
        try:
            selected_filters = filters()
        except Exception as exc:
            QMessageBox.warning(host, "Не удалось экспортировать отчёт", str(exc))
            return

        cached_records = calculated_records if selected_filters == calculated_filters else None

        def write():
            records = cached_records if cached_records is not None else project_history(selected_filters)
            if extension == "csv":
                return reports.write_csv(destination, records, selected_filters, assume_sorted=True)
            else:
                return reports.write_xlsx(
                    destination,
                    records,
                    selected_filters,
                    assume_sorted=True,
                    include_series=True,
                    timezone=local_timezone,
                )

        run(write, lambda result: None, "Не удалось экспортировать отчёт")

    refresh_button.clicked.connect(refresh)
    csv_action.triggered.connect(lambda: export("csv"))
    xlsx_action.triggered.connect(lambda: export("xlsx"))

    if defer_until_shown:
        from kraken_hub.presentation.qt.parts.my_work_panel import _load_on_first_show

        _load_on_first_show(host, refresh)
    else:
        refresh()
    return host
