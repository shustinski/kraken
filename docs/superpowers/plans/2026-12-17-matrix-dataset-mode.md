# Режим «Выборка» и редактирование состава — план реализации

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Матрица кадров подсвечивает кадры по принадлежности выборкам (цвет на выборку, как исполнители), а блок «Создание выборки» получает «Изменить выборку» с панелью состава в Contour и сохранением новой версии той же выборки.

**Architecture:** Contour кладёт в zip выборки `manifest/frames.json` (кадр → файлы). Сервер при импорте публикации пишет членство в таблицу `dataset_member`, проекция матрицы отдаёт для ячеек `datasets`, общий компонент матрицы красит режим `dataset`. Редактирование — управляемая сессия Contour того же операции `frames.dataset.prepare.v1` с параметром `edit_of` (version id): вход = кадры-участники последней версии, результат = новая версия того же представления.

**Tech Stack:** Python 3.11+, PyQt6, SQLAlchemy/Alembic (postgres), pytest (offscreen Qt), плагины в `plugins/contour`.

**Spec:** `docs/superpowers/specs/2026-12-17-matrix-dataset-mode-design.md`

## Global Constraints

- Ветка `feature/matrix-dataset-mode` от `main`; merge `--no-ff` в `main`; **никогда не push**.
- Каждое видимое сотруднику изменение — фрагмент `changes/<slug>.feature.md` (русский); при сдаче `python scripts/release.py check --base main` → exit 0.
- TDD: сначала падающий тест. Тесты Qt — offscreen (`QT_QPA_PLATFORM=offscreen`), из `plugins/contour` своей pytest-конфигурацией (`-m fast`).
- Python: `C:\code\kraken\.venv\Scripts\python.exe`, `PYTHONPATH=C:\code\kraken\src`.
- Перед чтением кода — `graphify` (`outline/callers/query`); после изменений кода — `graphify update .`.
- Не трогать: чужие незакоммиченные файлы (`defects.docx`, `test.py`, `docs/plans/`, чужие спеки `docs/superpowers/*contour-frame-follow*`), `dist/`, живой процесс сервера пользователя.
- Формат подписи выборки — как даты пайплайн-блоков: `дд.мм.гггг` («Выборка от 17.12.2026»).
- Старые выборки (без манифеста) не подсвечиваются; ретро-заполнения нет.

## Review Focus

- Выборка, созданная старой версией плагина (zip без `manifest/frames.json`) → импорт обязан пройти, членство не записать, тишины об ошибке нет.
- Манифест с чужим/удалённым frame_id (кадр не принадлежит слою/проекту задачи) → импорт не падает, подозрительные записи отбрасываются с явной метрикой/логом.
- Кадр в двух выборках → цвет самой новой; оба в тултипе; при удалении версии-лидера цвет переключается на следующую.
- Удаление кадра из проекта, пока он в составе выборки → панель состава показывает его помеченным, переключение на такое поле не кидает исключение, удаление из состава работает.
- Пустой состав после удалений → «Передать результаты» отказывает с понятным текстом (нельзя опубликовать пустую выборку).

---

### Task 1: Манифест состава в экспорте выборки (Contour)

**Files:**
- Modify: `plugins/contour/src/contour/kraken_bridge.py` (`ContourKrakenSession._dataset_result`, ~290-340)
- Test: `plugins/contour/tests/unit/test_dataset_result_manifest.py` (new)

**Interfaces:**
- Produces: zip выборки содержит `manifest/frames.json`: `{"schema_version": 1, "items": [{"frame_id": str, "image": "images/<stem>.<ext>", "cif": "cif/<stem>.cif"}]}` — только кадры, чей `frame_id` известен из манифеста задачи (`manifest.inputs` + `vector["frame_id"]`, см. lines 203-216); несопоставленные файлы в items не попадают (но остаются в zip).
- Correspondence stem↔frame_id: берётся из того же сопоставления, что строит матрицу сессии (CIF-вектор входа ↔ кадр); имя файла изображения — stem CIF.

- [ ] **Step 1:** Тест: сессия prepare c 2 кадрами/2 CIF → `_dataset_result()` собирает `dataset.zip`, в нём `manifest/frames.json` с обоими frame_id и правильными путями; файл без CIF-пары в items отсутствует. Падает.
- [ ] **Step 2:** Реализация: перед/при упаковке zip писать `manifest/frames.json` (тот же atomic-подход, что zip; в zip — отдельным `writestr`).
- [ ] **Step 3:** Прогнать `plugins/contour/tests/unit/` (fast) — зелено; `ruff` на изменённом файле.
- [ ] **Step 4:** Commit `feat(contour): манифест состава выборки в экспорте`.

### Task 2: Таблица `dataset_member` и запись при импорте публикации (сервер)

**Files:**
- Create: `migrations/versions/<rev>_dataset_member.py`
- Modify: `src/kraken_server/persistent_services_parts/append_pipeline_event.py` (или иной узел применения публикации, где создаётся версия артефакта выборки — найти `graphify callers` от импорта publications; якорь: строка, где роль `dataset` становится версией)
- Test: `tests/test_server_dataset_members.py` (in-memory services как в существующих серверных тестах)

**Interfaces:**
- Produces: таблица `dataset_member(dataset_artifact_version_id TEXT, frame_id TEXT, created_at, PRIMARY KEY(dataset_artifact_version_id, frame_id))`; функция `record_dataset_members(engine, dataset_artifact_version_id, blob_reader, *, known_frame_ids: set[str]) -> int` читает zip-блоб, извлекает `manifest/frames.json`, вставляет только известные frame_id, возвращает число записей; отсутствующий/битый манифест → 0 и warning-лог без исключения.
- Consumes: загруженный blob zip-архива публикации (sha256 из outputs).

- [ ] **Step 1:** Тесты: полный zip → записи; без манифеста → 0 без ошибки; чужой frame_id → отброшен; битый JSON → 0 + warning. Падают.
- [ ] **Step 2:** Миграция + реализация в узле применения публикации; встроить вызов там же, где фиксируется версия dataset.
- [ ] **Step 3:** `pytest tests/test_server_dataset_members.py` + смежные серверные тесты публикаций — зелено.
- [ ] **Step 4:** Commit `feat(server): членство кадров выборки в каталоге`.

### Task 3: Проекция матрицы отдаёт `datasets` (сервер)

**Files:**
- Modify: `src/kraken_server/persistent_services_parts/matrix_viewport.py` (рядом с `performer_color`, ~348)
- Test: `tests/test_server_matrix_datasets.py`

**Interfaces:**
- Produces: в metadata ячейки ключ `datasets`: `list[{"id": <artifact_version_id самой новой версии выборки>, "label": "Выборка от дд.мм.гггг", "created_at": ISO str}]`, только последняя версия каждой выборки (одна выборка — одна строка; выборки группируются по идентификатору представления/блока пайплайна), для кадров слоя; сортировка по `created_at` desc.
- Consumes: `dataset_member` + версии артефактов выборки.

- [ ] **Step 1:** Тест: кадр в двух выборках → две строки, свежая первой; кадр в двух версиях одной выборки → одна строка (последняя версия). Падает.
- [ ] **Step 2:** Реализация join'а в проекции.
- [ ] **Step 3:** Тесты зелено; commit `feat(server): принадлежность кадров выборкам в проекции матрицы`.

### Task 4: Режим `dataset` в общем компоненте матрицы

**Files:**
- Modify: `src/kraken_core/frame_matrix/qt_parts/cell_visual_color.py` (режимы + `_cell_visual_color`)
- Modify: `src/kraken_core/frame_matrix/qt_parts/apply_viewport_result.py`, `construction.py` (~307 payload), `viewport_tile_item.py`, `poll_background_results.py` — проброска `datasets` как `performer_color`
- Test: `tests/test_frame_matrix_dataset_mode.py`

**Interfaces:**
- Produces: `set_visual_modes` принимает `"dataset"` для border и fill; цвет ячейки = `QColor` из общей палитры по хешу `datasets[0]["id"]` (палитра — константа ≥8 различимых цветов, цикл); при `datasets == []` — базовый цвет (как `none` для рамки / transparent для fill); тултип ячейки дописывает строки всех `datasets[*].label`.

- [ ] **Step 1:** Тесты: border/fill `dataset` красят по первому id; пустой список не красит; тултип перечисляет выборки. Падает.
- [ ] **Step 2:** Реализация + проброска payload-цепочки (5 файлов выше — по образцу `performer_color`).
- [ ] **Step 3:** `pytest -m "fast or full"` по frame_matrix-тестам — зелено; commit `feat(core): режим «Выборка» для рамки и заполнения ячеек`.

### Task 5: Пункт меню в Hub

**Files:**
- Modify: `src/kraken_manager/presentation/qt/shell.py` (~209-226: labels, border/fill кортежи)
- Test: `tests/test_hub_shell_dataset_mode.py`

**Interfaces:**
- Produces: меню «Рамка ячейки» и «Заполнение ячейки» содержат «Выборка» (data=`dataset`); выбор сохраняется в `matrix/<channel>-mode` как прежде; сигнал `cellVisualModeChanged` с `("border"|"fill", "dataset")`.

- [ ] **Step 1:** Тест: пункты есть, выбор/сигнал работают, persisted round-trip. Падает.
- [ ] **Step 2:** Реализация. Шаг: `_set_matrix_visual_mode` в hub уже пробрасывает (`load_representations.py:40`) — проверить только.
- [ ] **Step 3:** Commit `feat(hub): режим отображения «Выборка» в меню матрицы` + фрагмент `changes/matrix-dataset-highlight.feature.md`.

### Task 6: Запуск редактирования из пайплайна (`edit_of`)

**Files:**
- Modify: контекстное меню блока пайплайна (`src/kraken_manager/presentation/qt/layer_management_parts/…` — меню с «Изменить заметку…», `graphify query "Изменить заметку"` найдет) — пункт «Изменить выборку» для узлов `kind == dataset`
- Modify: `src/kraken_manager/application/plugin_jobs_parts/submit_plugin_job_handler.py` — параметр `edit_of` для `frames.dataset.prepare.v1`: валидация (версия принадлежит проекту, роль dataset), inputs = frame_id из `dataset_member` последней версии (детерминированный порядок), пин файлов CIF последней версии как `vector_inputs` (по образцу стр. 175-223)
- Test: `tests/test_edit_dataset_submit.py`

**Interfaces:**
- Produces: отправка интерактивной задачи `frames.dataset.prepare.v1` с `parameters={"edit_of": <artifact_version_id>, ...}`; целевое представление = представление редактируемой выборки (новая версия того же блока, не новый блок).

- [ ] **Step 1:** Тесты: submit с `edit_of` собирает inputs из членов, пинит CIF последней версии, сохраняет target_representation_id; некорректный `edit_of` → ошибка валидации. Падает.
- [ ] **Step 2:** Реализация; пункт меню вызывает существующий путь запуска интерактивной задачи с этими параметрами.
- [ ] **Step 3:** Commit `feat(manager): запуск редактирования выборки из пайплайна`.

### Task 7: Сессия редактирования и панель состава в Contour

**Files:**
- Modify: `plugins/contour/src/contour/kraken_bridge.py` — при `parameters.edit_of`: перед открытием разворачивать `images/`+`cif/` редактируемой версии в dataset-каталог staging; соответствие stem↔frame_id брать из `manifest/frames.json` редактируемой версии; при экспорте удалённые кадры исключаются из zip и из манифеста
- Create: `plugins/contour/src/contour/widget_parts/dataset_composition_panel.py` + wiring в widget/UI
- Test: `plugins/contour/tests/unit/test_dataset_composition_panel.py`, `…/test_edit_dataset_session.py`

**Interfaces:**
- Produces: панель «Состав выборки» (QListWidget в существующем стиле вкладок/доков Contour): строки = файлы состава (`<stem>`, tooltip label кадра); double-click → переход текущего кадра к совпадающему; context menu «Удалить из выборки» → убрать файлы `images/<stem>.*`+`cif/<stem>.cif` из dataset-каталога и из списка; кадр, отсутствующий в проекте, помечается `(нет в проекте)` и не активен для перехода. Пустой состав → `_dataset_result()` бросает `KrakenBridgeError` с текстом про пустую выборку (уже: существующая проверка пар).

- [ ] **Step 1:** Тесты панели (offscreen): список по составу; удаление убирает файлы и строку; double-click выбирает кадр; отсутствующий кадр помечен. Падает.
- [ ] **Step 2:** Реализация панели + инициализация из dataset-редактируемой сессии (bridge разворачивает zip редактируемой версии в staging до открытия — точка: `ContourKrakenSession.load`, stream-режим стр. 177-225).
- [ ] **Step 3:** Тест сессии: `edit_of` → workspace открыт с составом, повторная публикация даёт zip с манифестом без удалённых.
- [ ] **Step 4:** Commit `feat(contour): редактирование состава выборки` + фрагмент `changes/dataset-edit.feature.md`.

### Task 8: Промежуточная стабилизация и live-проверка

- [ ] Полный `pytest` kraken (кроме postgres-gated) + contour fast/full; `ruff`; `python scripts/release.py check --base main` → exit 0.
- [ ] Merge `--no-ff` в `main`; `graphify update .`.
- [ ] Пользователь перезапускает Hub/сервер: проверить живьём — правка выборки через «Изменить выборку», подсветка «Выборка» в рамке/заполнении на реальном проекте Atmega1 (для старых выборок подсветки нет — ожидаемо).
