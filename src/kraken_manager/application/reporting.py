"""Storage-independent statistics policies and application result values.

The application service accepts both the public, stable activity names and the
CamelCase domain-event names emitted by the application layer.  Classification
of the generic ``ArtifactVersionCreated`` event is deliberately based on its
provenance/format payload: creating a version is not necessarily an import or a
vectorization.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, time, timedelta, tzinfo
from enum import StrEnum
from typing import Any, Iterable, Iterator, Mapping


@dataclass(frozen=True, slots=True)
class ActivityRecord:
    event_id: str
    recorded_at: datetime
    event_type: str
    project_id: str
    layer_id: str | None = None
    layer_type: str | None = None
    representation_id: str | None = None
    frame_id: str | None = None
    actor_id: str | None = None
    performer_id: str | None = None
    tool: str | None = None
    status: str | None = None
    bytes_count: int = 0
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.recorded_at.tzinfo is None:
            raise ValueError("Activity timestamps must be timezone-aware")
        if isinstance(self.bytes_count, bool) or not isinstance(self.bytes_count, int):
            raise ValueError("Activity bytes_count must be an integer")

    @classmethod
    def from_event(cls, event: Any) -> ActivityRecord:
        """Build a report row from a domain ``EventEnvelope``.

        ``Any`` is intentional here: the reports extra is an infrastructure
        adapter and does not require callers to import the domain type merely
        to convert a stored/upcast event.
        """

        payload = dict(event.payload)
        representation_snapshot = payload.get("representation")
        if not isinstance(representation_snapshot, Mapping):
            representation_snapshot = {}
        program = getattr(event, "program", None)
        actor = getattr(event, "actor", None)
        raw_size = payload.get("size_bytes", payload.get("bytes_count", 0))
        size = raw_size if isinstance(raw_size, int) and not isinstance(raw_size, bool) else 0
        return cls(
            event_id=str(event.event_id),
            recorded_at=event.recorded_at,
            event_type=str(event.event_type),
            project_id=str(event.project_id),
            layer_id=_optional_text(payload.get("layer_id") or representation_snapshot.get("layer_id")),
            layer_type=_optional_text(payload.get("layer_type")),
            representation_id=_optional_text(
                payload.get("representation_id")
                or payload.get("target_representation_id")
                or representation_snapshot.get("id")
            ),
            frame_id=_optional_text(payload.get("frame_id")),
            actor_id="" if actor is None else str(actor.principal_id),
            performer_id=_optional_text(getattr(event, "performer_id", None)),
            tool=(
                _optional_text(getattr(program, "name", None))
                or _optional_text(payload.get("tool_name"))
                or _optional_text(payload.get("tool"))
            ),
            status=_optional_text(payload.get("status")),
            bytes_count=size,
            payload=payload,
        )


@dataclass(frozen=True, slots=True)
class ReportFilters:
    start: datetime
    end: datetime
    project_ids: frozenset[str] = frozenset()
    layer_ids: frozenset[str] = frozenset()
    layer_types: frozenset[str] = frozenset()
    representation_ids: frozenset[str] = frozenset()
    performer_ids: frozenset[str] = frozenset()
    actor_ids: frozenset[str] = frozenset()
    tools: frozenset[str] = frozenset()
    event_types: frozenset[str] = frozenset()
    statuses: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise ValueError("Report timestamps must be timezone-aware")
        if self.end < self.start:
            raise ValueError("Report end must not precede its start")

    def matches(self, item: ActivityRecord) -> bool:
        if not self.start <= item.recorded_at <= self.end:
            return False
        comparisons = (
            (self.project_ids, item.project_id),
            (self.layer_ids, item.layer_id),
            (self.layer_types, item.layer_type),
            (self.representation_ids, item.representation_id),
            (self.performer_ids, item.performer_id),
            (self.actor_ids, item.actor_id),
            (self.tools, item.tool),
            (self.event_types, item.event_type),
            (self.statuses, item.status),
        )
        return all(not accepted or value in accepted for accepted, value in comparisons)


@dataclass(frozen=True, slots=True)
class ReportMetrics:
    values: Mapping[str, int | float]
    by_project: Mapping[str, Mapping[str, int]]
    by_performer: Mapping[str, Mapping[str, int]]
    by_vector_layer: Mapping[str, Mapping[str, int]]
    event_ids_by_metric: Mapping[str, tuple[str, ...]]


class MetricValueKind(StrEnum):
    COUNT = "count"
    BYTES = "bytes"
    RATE = "rate"
    DURATION = "duration"
    HOURS = "hours"


class MetricChartKind(StrEnum):
    BAR = "bar"
    LINE = "line"


class ReportGranularity(StrEnum):
    DAY = "day"
    WEEK = "week"
    MONTH = "month"
    YEAR = "year"


@dataclass(frozen=True, slots=True)
class MetricDefinition:
    key: str
    label: str
    description: str
    value_kind: MetricValueKind = MetricValueKind.COUNT
    chart_kind: MetricChartKind = MetricChartKind.BAR


@dataclass(frozen=True, slots=True)
class PresentedMetric:
    definition: MetricDefinition
    raw_value: int | float
    formatted_value: str


@dataclass(frozen=True, slots=True)
class ReportBucket:
    start: datetime
    end: datetime
    label: str
    metrics: ReportMetrics


@dataclass(frozen=True, slots=True)
class ReportSeries:
    granularity: ReportGranularity
    buckets: tuple[ReportBucket, ...]


METRIC_DEFINITIONS: tuple[MetricDefinition, ...] = (
    MetricDefinition("imported_files", "Импортировано файлов", "Количество импортированных файлов."),
    MetricDefinition(
        "imported_bytes",
        "Объём импортированных данных",
        "Суммарный размер импортированных файлов.",
        MetricValueKind.BYTES,
    ),
    MetricDefinition(
        "created_artifact_versions",
        "Создано версий файлов",
        "Количество созданных версий файлов и результатов обработки.",
    ),
    MetricDefinition(
        "binary_representations",
        "Создано бинарных представлений",
        "Количество созданных бинарных представлений изображений.",
    ),
    MetricDefinition(
        "vectorization_operations",
        "Операций векторизации",
        "Общее количество выполненных операций векторизации.",
    ),
    MetricDefinition(
        "unique_first_vectorized_frames",
        "Впервые векторизовано кадров",
        "Количество кадров, впервые векторизованных в выбранном периоде.",
    ),
    MetricDefinition("work_issued", "Выдано заданий", "Количество выданных заданий на проверку."),
    MetricDefinition(
        "returned_changed",
        "Возвращено с изменениями",
        "Количество результатов, возвращённых исполнителем с изменениями.",
    ),
    MetricDefinition(
        "returned_unchanged",
        "Возвращено без изменений",
        "Количество результатов, возвращённых без изменений.",
    ),
    MetricDefinition(
        "returned_missing",
        "Возвращено как отсутствующие",
        "Количество результатов, отмеченных исполнителем как отсутствующие.",
    ),
    MetricDefinition("accepted", "Принято", "Количество принятых результатов проверки."),
    MetricDefinition(
        "changes_requested",
        "Отправлено на доработку",
        "Количество результатов, для которых запрошена доработка.",
    ),
    MetricDefinition(
        "backlog",
        "Выдано минус принято за период",
        "Разница между событиями выдачи и принятия за выбранный период; не текущее число ожидающих заданий.",
    ),
    MetricDefinition(
        "rework_rate",
        "Доля доработок",
        "Доля запросов на доработку среди принятых и возвращённых на доработку результатов.",
        MetricValueKind.RATE,
        MetricChartKind.LINE,
    ),
    MetricDefinition(
        "average_turnaround_seconds",
        "Среднее время выполнения",
        "Среднее время от выдачи задания до возврата результата.",
        MetricValueKind.DURATION,
        MetricChartKind.LINE,
    ),
    MetricDefinition("overdue", "Просрочено", "Количество событий с просроченным статусом."),
    MetricDefinition(
        "incomplete_jobs",
        "Незавершённых заданий",
        "Количество частично выполненных заданий и заданий, требующих восстановления.",
    ),
    MetricDefinition("plugin_failures", "Ошибок плагинов", "Количество завершившихся ошибкой заданий плагинов."),
    MetricDefinition(
        "reported_effort_hours",
        "Учтено часов",
        "Прирост фактических часов, внесённый в работы за выбранный период.",
        MetricValueKind.HOURS,
    ),
)

_METRIC_DEFINITIONS_BY_KEY = {definition.key: definition for definition in METRIC_DEFINITIONS}
_MONTH_NAMES = (
    "",
    "январь",
    "февраль",
    "март",
    "апрель",
    "май",
    "июнь",
    "июль",
    "август",
    "сентябрь",
    "октябрь",
    "ноябрь",
    "декабрь",
)


# Dotted values are the stable activity taxonomy. CamelCase values are the
# corresponding domain events already emitted (or reserved) by application use
# cases. Generic events receive additional payload-aware classification below.
_METRIC_EVENT_TYPES: dict[str, frozenset[str]] = {
    "created_artifact_versions": frozenset(
        {
            "ArtifactVersionCreated",
            "ArtifactVersionImported",
            "ArtifactImported",
            "artifact.version.created",
            "artifact.vector.created",
            "artifact.imported",
        }
    ),
    "vectorization_operations": frozenset(
        {"VectorizationCompleted", "FrameVectorized", "artifact.vector.created", "frame.vectorized"}
    ),
    "binary_representations": frozenset({"BinaryRepresentationCreated", "representation.binary.created"}),
    "imported_files": frozenset({"ArtifactImported", "ArtifactVersionImported", "artifact.imported"}),
    "work_issued": frozenset({"WorkBatchIssued", "ReviewBatchIssued", "work_batch.issued", "review_batch.issued"}),
    "returned_changed": frozenset({"ReviewReturnedChanged", "review.returned_changed"}),
    "returned_unchanged": frozenset({"ReviewReturnedUnchanged", "review.returned_unchanged"}),
    "returned_missing": frozenset({"ReviewReturnedMissing", "review.returned_missing"}),
    "accepted": frozenset({"ReviewAccepted", "ReviewCandidateAccepted", "ReviewBatchAccepted", "review.accepted"}),
    "changes_requested": frozenset({"ReviewChangesRequested", "review.changes_requested"}),
    "plugin_failures": frozenset({"PluginJobFailed", "plugin_job.failed"}),
    "incomplete_jobs": frozenset(
        {"PluginJobPartial", "PluginJobRecoveryRequired", "plugin_job.partial", "plugin_job.recovery_required"}
    ),
}


def _optional_text(value: object) -> str | None:
    return None if value is None else str(value)


def _semantic_values(item: ActivityRecord) -> frozenset[str]:
    fields = (
        "activity_type",
        "operation",
        "origin",
        "source",
        "kind",
        "artifact_kind",
        "representation_kind",
        "pixel_format",
        "purpose",
    )
    return frozenset(str(item.payload[key]).strip().casefold() for key in fields if item.payload.get(key) is not None)


def _is_vector_artifact(item: ActivityRecord) -> bool:
    if item.payload.get("candidate"):
        return False
    semantic = _semantic_values(item)
    if semantic.intersection({"vector", "vectorized", "vectorization", "contour"}):
        return True
    media_type = str(item.payload.get("media_type", "")).casefold()
    filename = str(item.payload.get("filename", "")).casefold()
    return "cif" in media_type or filename.endswith(".cif")


def _is_binary_representation(item: ActivityRecord) -> bool:
    semantic = _semantic_values(item)
    if bool(item.payload.get("binary")):
        return True
    return bool(
        semantic.intersection({"binary", "binary_image", "binary-image", "neuralimage", "1-bit", "0/255", "0,255"})
    )


def _is_import(item: ActivityRecord) -> bool:
    parameters = item.payload.get("parameters", {})
    if isinstance(parameters, Mapping) and (
        parameters.get("source_path") or parameters.get("mapping") == "preflight"
    ):
        return True
    semantic = _semantic_values(item)
    return any(
        value in {"import", "imported", "managed_copy", "external_link"} or value.startswith("import:")
        for value in semantic
    )


def _metric_categories(item: ActivityRecord) -> frozenset[str]:
    categories = {metric for metric, names in _METRIC_EVENT_TYPES.items() if item.event_type in names}
    if item.event_type in {"ArtifactVersionCreated", "artifact.version.created"}:
        if _is_vector_artifact(item):
            categories.add("vectorization_operations")
        if _is_import(item):
            categories.add("imported_files")
    if item.event_type in {"RepresentationCreated", "representation.created"} and _is_binary_representation(item):
        categories.add("binary_representations")
    if item.event_type == "ReviewReturnCommitted":
        for comparison in item.payload.get("comparisons", ()):
            metric = {
                "changed": "returned_changed",
                "unchanged": "returned_unchanged",
                "missing": "returned_missing",
            }.get(comparison.get("status"))
            if metric is not None:
                categories.add(metric)
    return frozenset(categories)


@dataclass(frozen=True, slots=True)
class _EffortUpdate:
    work_key: tuple[str, str, str]
    revision: int
    event_id: str
    recorded_at: datetime
    title: str
    total_hours: float
    selected: bool


@dataclass(frozen=True, slots=True)
class _EffortContribution:
    item_id: str
    title: str
    hours: float
    recorded_at: datetime


def _effort_update(record: ActivityRecord, *, selected: bool) -> _EffortUpdate | None:
    if record.event_type != "work_plan.record_progress":
        return None
    plan = record.payload["plan"]
    item_id = record.payload["command"]["arguments"]["item_id"]
    work = next(item for item in plan["items"] if item["id"] == item_id)
    return _EffortUpdate(
        (record.project_id, plan["id"], item_id),
        plan["revision"],
        record.event_id,
        record.recorded_at,
        work["title"],
        float(work["progress"]["actual_effort_hours"]),
        selected,
    )


def _effort_contributions(updates: Iterable[_EffortUpdate]) -> dict[str, _EffortContribution]:
    totals: dict[tuple[str, str, str], float] = {}
    contributions = {}
    # Revision order resolves events with identical timestamps and includes the
    # cumulative hours already recorded before the selected period.
    for update in sorted(updates, key=lambda item: (item.work_key, item.revision)):
        increment = update.total_hours - totals.get(update.work_key, 0.0)
        totals[update.work_key] = update.total_hours
        if update.selected and increment > 0:
            contributions[update.event_id] = _EffortContribution(
                update.work_key[2], update.title, increment, update.recorded_at
            )
    return contributions


class _MetricsAccumulator:
    """One-pass aggregate builder; only required drill-down IDs are retained."""

    def __init__(
        self,
        filters: ReportFilters,
        *,
        first_vectorization: Mapping[tuple[str, str, str], ActivityRecord] | None = None,
        effort_contributions: Mapping[str, _EffortContribution] | None = None,
    ) -> None:
        self.filters = filters
        self.counts: Counter[str] = Counter()
        self.drill_down: dict[str, list[tuple[datetime, str]]] = defaultdict(list)
        self.first_vectorization = dict(first_vectorization or {})
        self.project_counters: dict[str, Counter[str]] = defaultdict(Counter)
        self.performer_counters: dict[str, Counter[str]] = defaultdict(Counter)
        self.vector_layer_counters: dict[str, Counter[str]] = defaultdict(Counter)
        self.imported_bytes = 0
        self.issued = 0
        self.accepted = 0
        self.rework = 0
        self.turnaround_total = 0.0
        self.turnaround_count = 0
        self.review_issued_at: dict[str, datetime] = {}
        self.effort_updates: list[_EffortUpdate] = []
        self.effort_contributions = effort_contributions
        self.reported_effort_hours = 0.0

    def add(self, item: ActivityRecord) -> bool:
        categories = _metric_categories(item)
        batch_id = str(item.payload.get("review_batch_id", ""))
        if batch_id and "work_issued" in categories:
            self.review_issued_at[batch_id] = item.recorded_at
        if "vectorization_operations" in categories and item.frame_id is not None and item.layer_id is not None:
            key = (
                item.project_id,
                item.representation_id or item.layer_id,
                item.frame_id,
            )
            existing = self.first_vectorization.get(key)
            if existing is None or (item.recorded_at, item.event_id) < (existing.recorded_at, existing.event_id):
                self.first_vectorization[key] = item

        selected = self.filters.matches(item)
        if self.effort_contributions is None:
            update = _effort_update(item, selected=selected)
            if update is not None:
                self.effort_updates.append(update)
        elif selected and item.event_id in self.effort_contributions:
            self.reported_effort_hours += self.effort_contributions[item.event_id].hours
            self.drill_down["reported_effort_hours"].append((item.recorded_at, item.event_id))
        if not selected:
            return False

        for metric in categories:
            if item.event_type == "ReviewReturnCommitted" and metric.startswith("returned_"):
                self.counts[metric] += sum(
                    comparison.get("status") == metric.removeprefix("returned_")
                    for comparison in item.payload.get("comparisons", ())
                )
            else:
                self.counts[metric] += 1
            self.drill_down[metric].append((item.recorded_at, item.event_id))
        if "imported_files" in categories:
            self.imported_bytes += max(0, item.bytes_count)
        self.issued += "work_issued" in categories
        self.accepted += "accepted" in categories
        self.rework += "changes_requested" in categories
        if item.status == "overdue":
            self.drill_down["overdue"].append((item.recorded_at, item.event_id))
        if categories.intersection({"returned_changed", "returned_unchanged", "returned_missing"}):
            duration = item.payload.get("turnaround_seconds")
            if duration is None and batch_id in self.review_issued_at:
                duration = max(0.0, (item.recorded_at - self.review_issued_at[batch_id]).total_seconds())
            if isinstance(duration, (int, float)) and not isinstance(duration, bool):
                self.turnaround_total += float(duration)
                self.turnaround_count += 1

        self.project_counters[item.project_id][item.event_type] += 1
        if item.performer_id:
            self.performer_counters[item.performer_id][item.event_type] += 1
        if item.representation_id:
            # Count every occurrence. A vector layer may pass the same workflow
            # stage repeatedly and each pass remains visible in statistics.
            self.vector_layer_counters[item.representation_id][item.event_type] += 1
        return True

    def finish(self) -> ReportMetrics:
        values: dict[str, int | float] = {metric: self.counts[metric] for metric in _METRIC_EVENT_TYPES}
        drill_down: dict[str, tuple[str, ...]] = {
            metric: tuple(event_id for _, event_id in sorted(self.drill_down[metric])) for metric in _METRIC_EVENT_TYPES
        }

        # "First" is determined over the complete supplied history, not merely
        # over the report period.  The earliest event is then tested against all
        # filters, including the selected period/performer/tool.
        first_in_scope = sorted(
            (item for item in self.first_vectorization.values() if self.filters.matches(item)),
            key=lambda item: (item.recorded_at, item.event_id),
        )
        values["unique_first_vectorized_frames"] = len(first_in_scope)
        drill_down["unique_first_vectorized_frames"] = tuple(item.event_id for item in first_in_scope)
        values["imported_bytes"] = self.imported_bytes
        hours = self.reported_effort_hours
        effort_events = self.drill_down["reported_effort_hours"]
        if self.effort_contributions is None:
            contributions = _effort_contributions(self.effort_updates)
            hours = sum(contribution.hours for contribution in contributions.values())
            effort_events = [(contribution.recorded_at, event_id) for event_id, contribution in contributions.items()]
        values["reported_effort_hours"] = hours
        drill_down["reported_effort_hours"] = tuple(event_id for _, event_id in sorted(effort_events))
        values["backlog"] = max(0, self.issued - self.accepted)
        values["rework_rate"] = (
            0.0 if not self.accepted and not self.rework else self.rework / (self.accepted + self.rework)
        )
        drill_down["overdue"] = tuple(event_id for _, event_id in sorted(self.drill_down["overdue"]))
        values["overdue"] = len(drill_down["overdue"])
        values["average_turnaround_seconds"] = (
            0.0 if not self.turnaround_count else self.turnaround_total / self.turnaround_count
        )
        return ReportMetrics(
            values=values,
            by_project={key: dict(value) for key, value in self.project_counters.items()},
            by_performer={key: dict(value) for key, value in self.performer_counters.items()},
            by_vector_layer={key: dict(value) for key, value in self.vector_layer_counters.items()},
            event_ids_by_metric=drill_down,
        )


def metric_definition(key: str) -> MetricDefinition:
    try:
        return _METRIC_DEFINITIONS_BY_KEY[key]
    except KeyError as exc:
        raise KeyError(f"Unknown report metric: {key}") from exc


def _format_decimal(value: float) -> str:
    rendered = f"{value:.1f}".rstrip("0").rstrip(".")
    return rendered.replace(".", ",")


def format_metric_value(definition: MetricDefinition, value: int | float) -> str:
    if definition.value_kind is MetricValueKind.COUNT:
        return f"{int(value):,}".replace(",", " ")
    if definition.value_kind is MetricValueKind.HOURS:
        hours = f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ",")
        return f"{hours} ч"
    if definition.value_kind is MetricValueKind.RATE:
        return f"{_format_decimal(float(value) * 100.0)} %"
    if definition.value_kind is MetricValueKind.BYTES:
        amount = max(0.0, float(value))
        units = ("Б", "КБ", "МБ", "ГБ", "ТБ")
        unit_index = 0
        while amount >= 1024.0 and unit_index < len(units) - 1:
            amount /= 1024.0
            unit_index += 1
        rendered = str(int(amount)) if unit_index == 0 else _format_decimal(amount)
        return f"{rendered} {units[unit_index]}"
    seconds = max(0, int(round(float(value))))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    parts = []
    if hours:
        parts.append(f"{hours} ч")
    if minutes:
        parts.append(f"{minutes} мин")
    if seconds or not parts:
        parts.append(f"{seconds} с")
    return " ".join(parts)


def present_metrics(values: Mapping[str, int | float]) -> tuple[PresentedMetric, ...]:
    return tuple(
        PresentedMetric(
            definition=definition,
            raw_value=values.get(definition.key, 0),
            formatted_value=format_metric_value(definition, values.get(definition.key, 0)),
        )
        for definition in METRIC_DEFINITIONS
    )


def _period_start(value: datetime, granularity: ReportGranularity) -> datetime:
    if granularity is ReportGranularity.DAY:
        period_date = value.date()
    elif granularity is ReportGranularity.WEEK:
        period_date = value.date() - timedelta(days=value.weekday())
    elif granularity is ReportGranularity.MONTH:
        period_date = value.date().replace(day=1)
    else:
        period_date = value.date().replace(month=1, day=1)
    return datetime.combine(period_date, time.min, value.tzinfo)


def _next_period(value: datetime, granularity: ReportGranularity) -> datetime:
    if granularity is ReportGranularity.DAY:
        return datetime.combine(value.date() + timedelta(days=1), time.min, value.tzinfo)
    if granularity is ReportGranularity.WEEK:
        return datetime.combine(value.date() + timedelta(days=7), time.min, value.tzinfo)
    if granularity is ReportGranularity.MONTH:
        year = value.year + (1 if value.month == 12 else 0)
        month = 1 if value.month == 12 else value.month + 1
        return datetime(year, month, 1, tzinfo=value.tzinfo)
    return datetime(value.year + 1, 1, 1, tzinfo=value.tzinfo)


def _period_label(start: datetime, end: datetime, granularity: ReportGranularity) -> str:
    if granularity is ReportGranularity.DAY:
        return start.strftime("%d.%m.%Y")
    if granularity is ReportGranularity.WEEK:
        last_day = (end - timedelta(microseconds=1)).date()
        return f"{start:%d.%m}–{last_day:%d.%m.%Y}"
    if granularity is ReportGranularity.MONTH:
        return f"{_MONTH_NAMES[start.month]} {start.year}"
    return str(start.year)


def _first_vectorizations(records: Iterable[ActivityRecord]) -> dict[tuple[str, str, str], ActivityRecord]:
    first: dict[tuple[str, str, str], ActivityRecord] = {}
    for item in records:
        if "vectorization_operations" not in _metric_categories(item) or item.frame_id is None or item.layer_id is None:
            continue
        key = (item.project_id, item.representation_id or item.layer_id, item.frame_id)
        existing = first.get(key)
        if existing is None or (item.recorded_at, item.event_id) < (existing.recorded_at, existing.event_id):
            first[key] = item
    return first


class ReportService:
    def recorded_work_effort(
        self, records: Iterable[ActivityRecord], filters: ReportFilters
    ) -> dict[str, _EffortContribution]:
        updates = (
            update
            for record in records
            if (update := _effort_update(record, selected=filters.matches(record))) is not None
        )
        return _effort_contributions(updates)

    def aggregate_work_plans(self, events, **request):
        from kraken_manager.application.work_plan_analytics import WorkPlanAnalytics

        return WorkPlanAnalytics.report(events, **request)

    def iter_selected(self, records: Iterable[ActivityRecord], filters: ReportFilters) -> Iterator[ActivityRecord]:
        """Filter without buffering; callers supply canonical event order."""

        return (item for item in records if filters.matches(item))

    def select(self, records: Iterable[ActivityRecord], filters: ReportFilters) -> tuple[ActivityRecord, ...]:
        return tuple(sorted(self.iter_selected(records, filters), key=lambda item: (item.recorded_at, item.event_id)))

    def aggregate(self, records: Iterable[ActivityRecord], filters: ReportFilters) -> ReportMetrics:
        accumulator = _MetricsAccumulator(filters)
        for item in records:
            accumulator.add(item)
        return accumulator.finish()

    def aggregate_series(
        self,
        records: Iterable[ActivityRecord],
        filters: ReportFilters,
        granularity: ReportGranularity,
        *,
        timezone: tzinfo,
    ) -> ReportSeries:
        source = tuple(records)
        local_start = filters.start.astimezone(timezone)
        local_end = filters.end.astimezone(timezone)
        calendar_start = _period_start(local_start, granularity)
        seeded_first = _first_vectorizations(source)
        effort = self.recorded_work_effort(source, filters)
        bucket_data: list[tuple[datetime, datetime, str, _MetricsAccumulator]] = []
        accumulators_by_start: dict[datetime, _MetricsAccumulator] = {}

        current = calendar_start
        while current <= local_end:
            following = _next_period(current, granularity)
            bucket_start = max(filters.start, current.astimezone(UTC))
            bucket_end = min(filters.end, following.astimezone(UTC) - timedelta(microseconds=1))
            if bucket_start <= bucket_end:
                accumulator = _MetricsAccumulator(
                    replace(filters, start=bucket_start, end=bucket_end),
                    first_vectorization=seeded_first,
                    effort_contributions=effort,
                )
                bucket_data.append(
                    (
                        bucket_start,
                        bucket_end,
                        _period_label(current, following, granularity),
                        accumulator,
                    )
                )
                accumulators_by_start[current] = accumulator
            current = following

        for item in source:
            if not filters.start <= item.recorded_at <= filters.end:
                continue
            key = _period_start(item.recorded_at.astimezone(timezone), granularity)
            selected_accumulator = accumulators_by_start.get(key)
            if selected_accumulator is not None:
                selected_accumulator.add(item)

        return ReportSeries(
            granularity=granularity,
            buckets=tuple(
                ReportBucket(start, end, label, accumulator.finish()) for start, end, label, accumulator in bucket_data
            ),
        )


__all__ = ["ActivityRecord", "ReportFilters", "ReportMetrics", "ReportService"]
