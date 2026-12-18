# Бесшовная автосмена текущего кадра (contour) — план реализации

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** сделать автосмену «текущего» кадра при панораме поля кадров бесшовной — без скачка позиции и без мигания пустотой.

**Architecture:** коммит кадра только на паузе покоя; во время движения сцена не меняется. Сам коммит сворачивается в одну no-paint транзакцию (`_suspend_editor_viewport_updates`): перепривязка видимой мозаики соседей без предварительной очистки + подмена главного изображения + возврат вьюпорта мировым якорем. Поздняя догрузка полного кадра идёт облегчённо (только главный слой) и не перестраивает поле.

**Tech Stack:** Python 3.14, PyQt6, pytest (`-m "fast or full"`), Qt offscreen.

**Spec:** `docs/superpowers/specs/2026-12-18-contour-seamless-frame-follow-design.md`

## Global Constraints
- Тесты гонять с `-m "fast or full"`; python — `.\.venv\Scripts\python.exe`; pytest из `plugins/contour`.
- Изменения общего пути (`finish_frame_load_ui`, `sync_neighbor_frames`, `_apply_frame_to_editor`) гасить только признаком follow-коммита; поведение ручного переключения, двойного клика, зума, матрицы не меняется.
- После каждого коммита — `graphify update .`; запись `changes/*.fix.md` не нужна (это качество ещё не выпущенной фичи follow; текст уже в `changes/contour-frame-follow-viewport.feature.md`).
- Глубина бесшовности = A: гарантируем «нет пустоты» и «нет скачка позиции»; смена вида (превью→полный кадр) в момент коммита допустима.

## Review Focus
(классы входов/состояний, которые не покрываются явными тестами задач, но могут укусить; для каждой — тест в задаче-владельце)
- Поздняя догрузка полного кадра не должна вызывать очистку поля/ре-центрирование/перестройку мозаики → Task 3.
- Гонка: новый коммит пока предыдущий ещё грузится → «последний отдых побеждает», без двойного коммита и залипшего pending → Task 4.
- Отсутствие превью кандидата → не коммитим на устаревшие пиксели (отложить раунд) → Task 4.
- Ручное переключение/двойной клик/зум не регрессируют (очистка/центрирование остались для них) → Task 5.
- Пирамидный режим не затронут (`enabled=False`) → Task 5.

---

### Task 1: Перепривязка мозаики соседей без предварительной очистки (in-place)

**Files:**
- Modify: `plugins/contour/src/contour/widget_parts/processing_mixin_parts/sync_neighbor_frames.py` (`_sync_neighbor_frames`, строки ~85-87)
- Test: `plugins/contour/tests/unit/test_full_neighbor_field.py`

**Interfaces:**
- Consumes: признак `self._follow_reanchor_in_place: bool` (ставится Task 4).
- Produces: `_sync_neighbor_frames()` при `self._follow_reanchor_in_place is True` не вызывает `scene.clear_neighbor_frames()` (строка 87), а позволяет `_apply_cached_neighbor_frames()` переставить существующие элементы на новые относительные координаты; после — сбрасывает флаг.

- [ ] **Step 1: Написать падающий тест**

В `test_full_neighbor_field.py` — собрать вид с мозаикой (несколько соседей), зафиксировать непустой `scene._neighbor_frame_items`, выставить `widget._follow_reanchor_in_place = True`, вызвать `_sync_neighbor_frames()` для соседнего кадра и проверить, что очистка не обнулила элементы и не было момента «пусто»:

```python
def test_follow_reanchor_keeps_neighbor_items_in_place(qtbot, widget, neighbor_paths):
    widget._neighbor_frames_enabled = lambda: True
    widget.show_neighbor_vectors_checkbox.setChecked(False)
    widget.polygon_editor._sync_neighbor_frames()
    qtbot.waitUntil(lambda: widget.polygon_editor._editor_scene._neighbor_frame_items)
    widget._follow_reanchor_in_place = True
    # переключаем текущий на соседа и синхронизируем поле заново
    widget._workspace._current_image_path = neighbor_paths[1]
    widget._sync_neighbor_frames()
    scene = widget.polygon_editor._editor_scene
    assert scene._neighbor_frame_items  # не пусто после перепривязки
    assert widget._follow_reanchor_in_place is False
```

- [ ] **Step 2: Прогнать — должно упасть** (`AttributeError`/флаг не учтён).

Run: `.\.venv\Scripts\python.exe -m pytest plugins/contour/tests/unit/test_full_neighbor_field.py::test_follow_reanchor_keeps_neighbor_items_in_place -m "fast or full" -v`

- [ ] **Step 3: Реализовать** — в `_sync_neighbor_frames` заменить безусловною `scene.clear_neighbor_frames()` на условную: очищать только если `not self._follow_reanchor_in_place`. `scene._pending_neighbor_frames = None` оставить. После `_apply_cached_neighbor_frames()` — `self._follow_reanchor_in_place = False`.

- [ ] **Step 4: Прогнать — зелёный.**

- [ ] **Step 5: Коммит** `git commit -m "fix(contour): re-anchor neighbor field in place for follow commits"`.

---

### Task 2: Атомарный follow-коммит в одной no-paint транзакции

**Files:**
- Modify: `plugins/contour/src/contour/widget_parts/processing_mixin_parts/finish_frame_load_ui.py` (хвост, после применения кадра)
- Modify: `plugins/contour/src/contour/widget_parts/processing_mixin_parts/queue_preview_processing.py` (`_apply_follow_view_anchor`)
- Test: `plugins/contour/tests/unit/test_widget_interactions.py` (mixin `frame_matrix_navigation.py`)

**Interfaces:**
- Consumes: `self._follow_view_anchor: tuple[str, QPointF]` (уже есть); новый `self._follow_commit_in_flight: str | None` (путь кадра, ставится Task 4).
- Produces: `_apply_follow_commit_visual(self, image_path)` — если `_follow_commit_in_flight == str(Path(image_path))`, в одном `_suspend_editor_viewport_updates`: (1) `_apply_cached_neighbor_frames()` с `self._follow_reanchor_in_place=True` (задание флага до вызова), (2) `_apply_follow_view_anchor(image_path)`. Возвращает `True`, если транзакция выполнена (чтобы вызвать ранний выход из штатного хвоста с очисткой).

- [ ] **Step 1: Написать падающий тест.** Проверяем, что follow-коммит вызывает ровно однуsuspend-транзакцию, в которой перестройка поля и `centerOn` идут вместе, и НЕ трогает штатный `_center_editor_on_current_main_image`:

```python
def test_follow_commit_visual_is_atomic(self):
    widget = self.widget
    target = QPointF(-50.0, 40.0)
    path = r"d:\frames\right.png"
    widget._follow_commit_in_flight = str(Path(path))
    widget._follow_view_anchor = (str(Path(path)), target)
    editor = widget.polygon_editor
    with patch.object(widget, "_apply_cached_neighbor_frames") as sync, \
         patch.object(editor, "centerOn") as center_on, \
         patch.object(widget, "_center_editor_on_current_main_image") as recenter, \
         patch.object(widget, "_suspend_editor_viewport_updates", side_effect=lambda cb: cb()) as susp:
        applied = widget._apply_follow_commit_visual(path)
    assert applied is True
    susp.assert_called_once()
    sync.assert_called_once()
    center_on.assert_called_once_with(target)
    recenter.assert_not_called()
```

- [ ] **Step 2: Прогнать — падает** (нет метода).

Run: `.\.venv\Scripts\python.exe -m pytest plugins/contour/tests/unit/test_widget_interactions.py -k follow_commit_visual -m "fast or full" -v`

- [ ] **Step 3: Реализовать** `_apply_follow_commit_visual` в `queue_preview_processing.py`: по флагу выполнить последовательность внутри `_suspend_editor_viewport_updates`, затем сбросить `_follow_commit_in_flight=None`. В `finish_frame_load_ui` в хвосте, до штатной очистки/центрирования, вставить: `if self._apply_follow_commit_visual(image_result.image_path): return` (сохранив обязательные хвостовые шаги — выбрать место так, чтобы применить кадр, но не запускать `_request_neighbor_frame_sync` со штатной очисткой; детали — по invariant-тесту).

- [ ] **Step 4: Прогнать — зелёный.**

- [ ] **Step 5: Коммит** `git commit -m "feat(contour): atomic no-paint follow frame commit transaction"`.

---

### Task 3: Облегчённая поздняя догрузка полного кадра

**Files:**
- Modify: `plugins/contour/src/contour/widget_parts/processing_mixin_parts/finish_frame_load_ui.py`
- Test: `plugins/contour/tests/unit/test_widget_interactions.py`

**Interfaces:**
- Consumes: `self._follow_light_swap: str | None` — путь кадра, чей полный кадр догружается после превью-коммита (ставится Task 4).
- Produces: если `finish_frame_load_ui` завершает загрузку пути, равного `_follow_light_swap`, то применяется только подмена главного изображения (`_apply_frame_to_editor(preserve_view=True, defer_neighbors=True, clear_neighbors=False, sync_neighbors=False)`), без `_center_editor_on_current_main_image` и без `_request_neighbor_frame_sync`; флаг сбрасывается.

- [ ] **Step 1: Написать падающий тест** — догрузка с `_follow_light_swap` не дёргает очистку/центрирование/синк:

```python
def test_follow_light_late_load_only_swaps_main(self):
    widget = self.widget
    path = r"d:\frames\right.png"
    widget._follow_light_swap = str(Path(path))
    with patch.object(widget, "_center_editor_on_current_main_image") as recenter, \
         patch.object(widget, "_request_neighbor_frame_sync") as resync, \
         patch.object(widget, "_apply_frame_to_editor") as apply_frame:
        # вызов хвоста finish для light-swap (эмулируем ранний выход по флагу)
        handled = widget._apply_follow_light_late_load(path)
    assert handled is True
    kwargs = apply_frame.call_args.kwargs
    assert kwargs["clear_neighbors"] is False
    assert kwargs["sync_neighbors"] is False
    recenter.assert_not_called()
    resync.assert_not_called()
```

- [ ] **Step 2: Прогнать — падает.**

Run: `.\.venv\Scripts\python.exe -m pytest plugins/contour/tests/unit/test_widget_interactions.py -k follow_light_late_load -m "fast or full" -v`

- [ ] **Step 3: Реализовать** `_apply_follow_light_late_load(self, image_path) -> bool` и вызов его в начале `finish_frame_load_ui` (если флаг совпал — применить только главный слой, сбросить флаг, вернуться).

- [ ] **Step 4: Прогнать — зелёный.**

- [ ] **Step 5: Коммит** `git commit -m "feat(contour): late full-frame load after follow commit swaps main only"`.

---

### Task 3: ОТМЕНЕНА (superseded) — лёгкая поздняя догрузка не нужна

**Grounding по коду (решение координатора):** одно `load_image` даёт РОВНО ОДИН
`_finish_frame_load_ui` (sync-кэш-ветка `begin_frame_load.py:54` XOR async `_on_result:129`;
supersede-guard `begin_frame_load.py:112-128` вообще не вызывает finish для устаревшей загрузки).
`_on_neighbor_frame_activated` до `load_image` выставляет `_current_image_path` на кандидата,
поэтому единственный штатный finish уже несёт его реальное состояние, и атомарный коммит (Task 2)
единолично укладывает кадр + ре-анкерит поле + возвращает якорь. Второй full-res finish через
finish НЕ происходит (поздняя пиксма — через `_on_display_ready`, вне finish, допустимо по
глубине A). Ранний «облегчённый» return в начале finish ЛОМАН: затеняет коммит, теряет ре-анкер
поля/возврат якоря/сброс `_loading_image_path`/prefetch. **Решение: светлый путь НЕ вводим;
коммит остаётся единственным follow-обработчиком.** Реализация Task 3 откатывается фикс-коммитом.
Защитный тест (Task 5): finish с `_follow_commit_in_flight == путь` обязан выполнить именно коммит.

### Task 4: Проводка follow-переключения на атомарный коммит + гонка

**Files:**
- Modify: `plugins/contour/src/contour/widget_parts/processing_mixin_parts/queue_preview_processing.py` (`_on_neighbor_frame_activated`)
- Modify: `plugins/contour/src/contour/graphics/editor_view_parts/follow_neighbor_frame_view.py`
- Test: `plugins/contour/tests/unit/test_widget_interactions.py`

**Interfaces:**
- Consumes: `_arm_follow_view_anchor` (есть), `_apply_follow_commit_visual` (Task 2), `_apply_follow_light_late_load` (Task 3), `_follow_reanchor_in_place` (Task 1).
- Produces: `_on_neighbor_frame_activated(path, preserve_view=True)` ставит `_follow_commit_in_flight=path`, `_follow_reanchor_in_place=True`, `_follow_light_swap=path`, делает логическую загрузку; при повторном коммите ранее незавершённый сбрасывается (последний отдых побеждает). `_neighbor_follow_candidate` возвращает `None`, если превью кандидата нет в кэше превью (не коммитим на устаревшие пиксели).

- [ ] **Step 1: Написать падающие тесты**: (а) `preserve_view=True` ставит три флага и путь в `_follow_commit_in_flight`; (б) новый вызов перезаписывает `_follow_commit_in_flight` (последний побеждает); (в) при отсутствии превью кандидата коммит не вооружается.

```python
def test_follow_activation_arms_atomic_commit(self):
    widget = self.widget
    path = r"d:\frames\right.png"
    widget.load_image = lambda *a, **k: None
    widget._on_neighbor_frame_activated(path, True)
    assert widget._follow_commit_in_flight == str(Path(path))
    assert widget._follow_reanchor_in_place is True
    assert widget._follow_light_swap == str(Path(path))
```

- [ ] **Step 2: Прогнать — падает.**

Run: `.\.venv\Scripts\python.exe -m pytest plugins/contour/tests/unit/test_widget_interactions.py -k "follow_activation_arms_atomic or follow_commit_supersede" -m "fast or full" -v`

- [ ] **Step 3: Реализовать** установку флагов в `_on_neighbor_frame_activated` (ветка `preserve_view`) и проверку готовности превью кандидата перед вооружением. Инициализировать атрибуты в конструкторе виджета (`widget.py`) значениями `None`/`False`.

- [ ] **Step 4: Прогнать — зелёный.**

- [ ] **Step 5: Коммит** `git commit -m "feat(contour): wire viewport-follow to atomic commit with race handling"`.

---

### Task 5: Защита от регрессий ручных путей и пирамиды

**Files:**
- Test: `plugins/contour/tests/unit/test_widget_interactions.py`, `plugins/contour/tests/unit/test_editor_defects.py`

**Interfaces:**
- Consumes: всё выше.
- Produces: тесты-страховки (без нового кода, кроме явных дыр).

- [ ] **Step 1: Написать/дополнить тесты**: (а) ручное переключение (`_on_frame_navigation_requested`) и двойной клик (`preserve_view=False`) по-прежнему центрируют/перестраивают поле (флаги follow не выставлены → штатный путь); (б) `_neighbor_follow_active()` возвращает `False` при `pyramid_mode_enabled()`.

- [ ] **Step 2: Прогнать целевые наборы**: `.\.venv\Scripts\python.exe -m pytest plugins/contour/tests/unit/test_widget_interactions.py plugins/contour/tests/unit/test_editor_defects.py plugins/contour/tests/unit/test_full_neighbor_field.py plugins/contour/tests/unit/test_neighbor_overview.py plugins/contour/tests/unit/test_neighbor_vector_async.py plugins/contour/tests/unit/test_frame_lod_pyramid.py -m "fast or full" -q`.

- [ ] **Step 3: Полный быстрый набор** `.\.venv\Scripts\python.exe -m pytest plugins/contour/tests -q` — все зелёные.

- [ ] **Step 4: `graphify update .`** и коммит тестов `git commit -m "test(contour): guard seamless follow against manual/pyramid regressions"`.

- [ ] **Step 5: Ручная проверка пользователем** (визуальный инвариант бесшовности — обязателен, в автотестах не проверяем).

---

## Открытое место реализации (не решать вслепую)
Ядро — корректное место вставки `_apply_follow_commit_visual` в хвост `finish_frame_load_ui`, чтобы применить кадр и мозаику атомарно, но не запустить штатную очистку/`_request_neighbor_frame_sync`. Если invariant-тесты Task 2/3 зелёные, но глазами остаётся артефакт — это сигнал пересмотреть коалесинг (или вернуться к варианту абсолютной мозаики из spec, approach 2).
