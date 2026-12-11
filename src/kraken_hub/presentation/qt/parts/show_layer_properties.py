"""manager_app: show layer properties."""
from __future__ import annotations
from kraken_manager.presentation.qt import (
    ObjectHistoryEntry,
    ObjectPropertiesSnapshot,
)

from kraken_hub.presentation.qt.parts.event_matches_node import (
    _creator,
    _event_belongs_to_layer,
    _event_payload,
    _history_entries,
)


class ShowLayerPropertiesMixin:
    def _show_layer_properties(self, layer_id: str) -> None:
        project_id = self._project_id
        layer = self.service.get_layer(project_id, layer_id)
        if layer is None:
            self._error("Слой больше не доступен")
            return
        binding = self.service.layer_file_summary(project_id, layer_id)
        events = tuple(
            event
            for event in self.service.history(project_id, scope_id=str(layer_id), event_types=("LayerCreated",))
            if _event_belongs_to_layer(event, layer_id)
        )
        created_events = tuple(
            event
            for event in events
            if str(getattr(event, "event_type", "")) == "LayerCreated"
            and str(_event_payload(event).get("layer_id", "")) == str(layer_id)
        )
        actor, created_at = _creator(created_events or events)
        properties: list[tuple[str, object]] = [
            ("Название", layer.name),
            ("Тип объекта", "Слой"),
            ("Идентификатор", str(layer.id)),
            ("Идентификатор проекта", str(layer.project_id)),
            ("Тип слоя", layer.type.value),
            ("Порядок", layer.order),
            ("Состояние", layer.state.value),
            (
                "Путь",
                None if binding is None else binding["image_directory"],
            ),
            ("Количество файлов", None if binding is None else binding["file_count"]),
            ("Кто добавил", actor),
            ("Когда добавлен", created_at if created_at != "—" else layer.created_at.isoformat()),
        ]
        if binding is not None:
            properties.extend(
                (
                    ("Режим хранения", binding["mode"]),
                    ("Каталог SSC", binding["ssc_directory"]),
                    ("Каталог PRV", binding["prv_directory"]),
                    ("Вспомогательный каталог", binding["aux_directory"]),
                    ("Известно кадров", binding["frame_count"]),
                    ("Параметры преобразования", binding["conversion"]),
                )
            )
        content = self._scope_content(
            project_id,
            layer_id=layer.id,
            deferred=True,
        )

        def layer_history():
            return tuple(event for event in self.service.history(project_id, scope_id=str(layer_id))
                         if _event_belongs_to_layer(event, layer_id))

        def temporal(entry: ObjectHistoryEntry):
            from datetime import datetime

            moment = datetime.fromisoformat(entry.recorded_at)
            value = self.service.get_layer(project_id, layer.id, as_of=moment, include_archived=True)
            if value is None:
                return None
            return ObjectPropertiesSnapshot(
                title=f"{value.name} — на {entry.recorded_at}",
                object_kind="layer-temporal",
                properties=(
                    ("Название", value.name),
                    ("Идентификатор", str(value.id)),
                    ("Тип слоя", value.type.value),
                    ("Порядок", value.order),
                    ("Состояние", value.state.value),
                    ("Ревизия", value.revision),
                    ("Создан", value.created_at.isoformat()),
                ),
                history=tuple(
                    history
                    for history in _history_entries(layer_history())
                    if history.recorded_at <= entry.recorded_at
                ),
            )

        self._open_properties(
            ObjectPropertiesSnapshot(
                title=layer.name,
                object_kind="layer",
                properties=tuple(properties),
                history_loader=lambda: _history_entries(layer_history()),
                temporal_loader=temporal,
                **content,
            )
        )
