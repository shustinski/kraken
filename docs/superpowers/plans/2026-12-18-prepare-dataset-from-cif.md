# Подготовка выборки Contour с блока CIF — план реализации

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Действие «Подготовить выборку в Contour» запускается с блока конкретного CIF и передаёт его `vector_representation_id` в задание; на блоке изображений при ≥2 CIF в дорожке пункт неактивен с подсказкой.

**Architecture:** Меню блоков графа слоя (`PipelineNodeItem`) получает число CIF-блоков своей дорожки из `PipelineGraphView._rebuild`; обработчик действия `LayerManagerActionMixin._layer_manager_action` для узла `kind == "vector"` кладёт ID CIF в параметры задания. Остальной путь (`submit_agent_action.py`, `pipeline_snapshot.py`, интерактивный запуск Contour) параметр `vector_representation_id` уже поддерживает — не менять.

**Tech Stack:** PyQt6, pytest + pytest-qt, паттерны тестов из `tests/test_pipeline_graph_interaction.py` (monopatch `QMenu.exec`, `SimpleNamespace`-заглушки для контроллера).

**Spec:** `docs/superpowers/specs/2026-12-18-prepare-dataset-from-cif-design.md`

## Global Constraints

- Тексты по-русски; точная формулировка подсказки: «Выберите данное действие с одного из блоков CIF».
- Ровно один фрагмент журнала `changes/prepare-dataset-from-cif.feature.md` — один абзац по-русски, без заголовков (формат как в `changes/dataset-composition-during-creation.feature.md`).
- Не менять серверный контракт, плагин Contour, поведение «Изменить выборку» и логику множественного выбора.
- Блоки `kind == "missing"` не считаются CIF и не получают новых действий.
- Проверки прав (`action_availability`) сохраняют приоритет: неактивный пункт из-за прав ведёт себя как сейчас (в т.ч. скрытие при «Недостаточно прав…»).

## Review Focus

- Дорожки: CIF из чужой дорожки (другого источника изображений) не должен блокировать пункт своего источника — считать только `lane.nodes` своей дорожки.
- Схлопнутая дорожка (blackbox): число CIF считается по `lane.nodes`, а не по видимым блокам — CIF-блоки видны и в схлопнутом состоянии, но источник берётся из полной дорожки.
- Блок `missing` в дорожке не увеличивает счётчик и его меню остаётся без действия.
- Меню множественного выбора (`selection_menu`) не должно показывать новый пункт — оно полностью заменяет `actions`, проверять, что ветка `multi` не обходит это.
- Пользователь без права на `prepare_dataset` видит то же, что сейчас (в т.ч. скрытый пункт при «Недостаточно прав»), даже при ≥2 CIF.

---

### Task 1: Меню блоков — пункт на CIF и блокировка на источнике при ≥2 CIF

**Files:**
- Modify: `src/kraken_manager/presentation/qt/layer_management_parts/pipeline_node_item.py`
- Modify: `src/kraken_manager/presentation/qt/layer_management_parts/pipeline_graph_view.py:119-134`
- Test: `tests/test_pipeline_graph_interaction.py`

**Interfaces:**
- Consumes: ничего из предыдущих задач.
- Produces: конструктор `PipelineNodeItem(..., lane_cif_count: int = 0)` — keyword-only; код действия `"prepare_dataset"` эмитится из `nodeActionRequested` для узлов `kind in {"source", "vector"}`; текст подсказки `SELECT_CIF_PREPARE_HINT = "Выберите данное действие с одного из блоков CIF"` (модуль `pipeline_node_item`).

- [ ] **Step 1: Написать падающие тесты меню в `tests/test_pipeline_graph_interaction.py`**

Три теста в стиле существующих (`graph()` фикстура, `monkeypatch.setattr(QMenu, "exec", …)`):

1. `test_cif_menu_offers_prepare_dataset`: один узел `PipelineNode("cif-id", "CIF", "vector", representation_id="cif-id")`; в `choose` найти действие `text() == "Подготовить выборку в Contour"`, вернуться им; после `contextMenuEvent` — `observed == [("cif-id", "prepare_dataset")]` и действие `isEnabled()`.
2. `test_source_menu_disables_prepare_dataset_with_multiple_cifs`: дорожка `[source("images", representation_id="images"), cif("cif-a", "cif-a"), cif("cif-b", "cif-b")]` (helper-узел `kind="vector"`); `choose` для узла `"images"`: действие по тексту не `isEnabled()`, `toolTip() == "Выберите данное действие с одного из блоков CIF"`, и оно есть в `menu.actions()` (не скрыто); вернуть `None`. Для `"cif-a"` — то же действие `isEnabled() is True`.
3. `test_source_menu_keeps_prepare_enabled_with_single_cif`: дорожка `[source + один vector + один PipelineNode(kind="missing")]`; действие `isEnabled() is True`, `toolTip()` не равен подсказке (`missing` не считается CIF); у `missing`-узла меню не содержит «Подготовить выборку в Contour».
4. `test_prepare_dataset_disabled_only_in_own_lane`: snapshot из двух дорожек — `lane` (через `graph()`) содержит `source + cif-a`, вторая дорожка `lane-2` содержит `cif-b`; открыть меню `source` → действие активно (в своей дорожке один CIF). Затем перестроить snapshot, добавив `cif-b` в ту же дорожку, что и `source` → действие неактивно с подсказкой.
5. `test_source_prepare_dataset_hidden_without_permission_even_with_cifs`: как тест 2, но `view = PipelineGraphView(settings, action_availability=lambda _code: (False, "Недостаточно прав"))`; «Подготовить выборку в Contour» отсутствует в `menu.actions()` (поведение прав сохраняет приоритет).

- [ ] **Step 2: Запустить тесты, убедиться, что падают**

Run: `python -m pytest tests/test_pipeline_graph_interaction.py -k "prepare_dataset" -v`
Expected: FAIL (пункт отсутствует в меню vector-узла / активен у source с двумя CIF).

- [ ] **Step 3: Реализовать в `pipeline_node_item.py`**

- Добавить константу `SELECT_CIF_PREPARE_HINT = "Выберите данное действие с одного из блоков CIF"` на уровне модуля.
- В `__init__` добавить keyword-only параметр `lane_cif_count: int = 0` после `selected_nodes`, сохранить в `self._lane_cif_count`.
- В `contextMenuEvent` в словарь `actions`: у `"source"` пункт `("Подготовить выборку в Contour", "prepare_dataset")` уже есть; в tuple `"vector"` добавить его вторым — после `("Выдать работу…", "issue_work")`.
- В `add_entry`: после вычисления `enabled, reason` (и после ветки «Недостаточно прав», т.е. только когда `enabled is True`) добавить правило: если `code == "prepare_dataset"` и `self.node.kind == "source"` и `self._lane_cif_count >= 2`, то `enabled, reason = False, SELECT_CIF_PREPARE_HINT`. Существующие строки `setEnabled`/`setToolTip`/`setStatusTip` подхватят.

- [ ] **Step 4: Реализовать подсчёт в `pipeline_graph_view.py::_rebuild`**

В цикле `for lane in snapshot.lanes:` (перед `for node in visible_nodes:`) посчитать
`lane_cif_count = sum(1 for node in lane.nodes if node.kind == "vector")`
и передать `lane_cif_count=lane_cif_count` в конструктор `PipelineNodeItem` (рядом с `action_availability=`). Счёт по полной `lane.nodes`, не по `visible_nodes`.

- [ ] **Step 5: Прогнать тесты меню и соседние регрессионные**

Run: `python -m pytest tests/test_pipeline_graph_interaction.py tests/test_layer_menu_permissions.py tests/test_layer_menu_profiling.py tests/test_layer_management_features.py -v`
Expected: все PASS (в т.ч. `test_dataset_edit_is_offered_only_for_dataset_nodes`, `test_cif_menu_offers_removal`).

- [ ] **Step 6: Коммит**

```bash
git add src/kraken_manager/presentation/qt/layer_management_parts/pipeline_node_item.py src/kraken_manager/presentation/qt/layer_management_parts/pipeline_graph_view.py tests/test_pipeline_graph_interaction.py
git commit -m "feat(ui): подготовка выборки Contour с блока CIF, блокировка источника при нескольких CIF"
```

### Task 2: Обработчик передаёт vector_representation_id от CIF-узла

**Files:**
- Modify: `src/kraken_hub/presentation/qt/parts/layer_manager_action.py:210` (после `parameters: dict[str, object] = {}`)
- Test: `tests/test_pipeline_graph_interaction.py`

**Interfaces:**
- Consumes: код действия `"prepare_dataset"` от узла `kind == "vector"` (Task 1 — но тест вызвает миксин напрямую, без UI).
- Produces: при запуске с CIF-узла `_submit_agent_action(parameters=…)` получает `parameters["vector_representation_id"] == str(node.representation_id)`; запись `record_layer_pipeline_action(parameters=…)` содержит тот же параметр.

- [ ] **Step 1: Написать падающий тест обработчика**

В стиле `test_continue_partial_remote_job_reopens_contour`: контроллер `LayerManagerActionMixin()`, заглушки:
`_project_id`, `session = SimpleNamespace(principal="actor")`,
`_action_availability = lambda _action: (True, "")`,
`_action_requirement = lambda _action: ("contour", "frames.dataset.prepare.v1", "interactive")`,
`_pipeline_snapshot` → `SimpleNamespace(lanes=[SimpleNamespace(lane_id="source-rep", nodes=(vector_node,))])`,
`_ensure_agent_source_ready = lambda **_kwargs: True`,
`_error = pytest.fail`,
`shell = SimpleNamespace(statusBar=lambda: SimpleNamespace(showMessage=lambda *_a: None))`,
`_layer_dialog = None`,
`service = SimpleNamespace(record_layer_pipeline_action=lambda **kwargs: recorded.append(kwargs))`,
`_submit_agent_action = lambda **kwargs: submitted.append(kwargs) or SimpleNamespace(id="job-1")`.
Вызов: `controller._layer_manager_action("layer", PipelineNode("cif-id", "CIF", "vector", representation_id="cif-id"), "prepare_dataset")`.
Утверждения: `submitted[0]["parameters"]["vector_representation_id"] == "cif-id"`; `submitted[0]["source_representation_id"] == "source-rep"`; в `recorded[0]["parameters"]` тот же `vector_representation_id`.
Второй вызов того же действия для `PipelineNode("images", "Images", "source", representation_id="images")`: в параметрах **нет** ключа `vector_representation_id` (источник работает как раньше).

- [ ] **Step 2: Запустить тест, убедиться, что падает**

Run: `python -m pytest tests/test_pipeline_graph_interaction.py -k "prepare_dataset_from" -v`
Expected: FAIL (ключа `vector_representation_id` нет).

- [ ] **Step 3: Реализовать в `layer_manager_action.py`**

Сразу после `parameters: dict[str, object] = {}` (строка ~210):

```python
if action == "prepare_dataset" and _node.kind == "vector" and _node.representation_id:
    parameters["vector_representation_id"] = str(_node.representation_id)
```

- [ ] **Step 4: Прогнать тесты обработчика и регрессионные**

Run: `python -m pytest tests/test_pipeline_graph_interaction.py tests/test_layer_management_features.py -v`
Expected: все PASS.

- [ ] **Step 5: Коммит**

```bash
git add src/kraken_hub/presentation/qt/parts/layer_manager_action.py tests/test_pipeline_graph_interaction.py
git commit -m "feat(hub): задание подготовки выборки получает CIF выбранного блока"
```

### Task 3: Фрагмент журнала и итоговая проверка

**Files:**
- Create: `changes/prepare-dataset-from-cif.feature.md`

**Interfaces:**
- Consumes: всё предыдущее.
- Produces: фрагмент журнала для `scripts/release.py`.

- [ ] **Step 1: Создать `changes/prepare-dataset-from-cif.feature.md`**

Один абзац по-русски, без заголовков, описывающий изменение для сотрудника: «Подготовить выборку в Contour» теперь запускается из меню нужного блока CIF — выборка строится на разметке этого блока. Если у слоя изображений несколько CIF, пункт на блоке изображений становится неактивным с подсказкой выбрать один из блоков CIF; при одном CIF или без CIF блок изображений работает как раньше.

- [ ] **Step 2: Прогнать связанные тесты и формат журнала**

Run: `python -m pytest tests/test_pipeline_graph_interaction.py tests/test_layer_menu_permissions.py tests/test_layer_menu_profiling.py -v`
Expected: все PASS.
Run: `python scripts/release.py check`
Expected: успех проверки формата всех записей (включая новую).

- [ ] **Step 3: Обновить граф знаний**

Run: `graphify update .`
Expected: без ошибок.

- [ ] **Step 4: Коммит**

```bash
git add changes/prepare-dataset-from-cif.feature.md
git commit -m "docs(changes): подготовка выборки Contour с блока CIF"
```
