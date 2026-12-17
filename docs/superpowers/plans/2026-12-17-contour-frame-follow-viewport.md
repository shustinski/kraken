# Автосмена текущего кадра при перемещении по полю кадров — план реализации

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** В режиме поля кадров (пирамида) contour после остановки панорамирования автоматически переключает текущий кадр на кадр с наибольшей площадью пересечения с видимым прямоугольником сцены, с диалогом сохранения как при клике.

**Architecture:** Чистая геометрия кандидата — метод `FixedGridFrameLayout.follow_candidate_frame_id`. Проводка вью — новый mixin `FollowPyramidCurrentFrameMixin` (паттерн «файл на группу методов» в `editor_view_parts`): планирование по одиночному таймеру-дебаунсу из уже дебаунснутого `_refresh_pyramid_visible_frames`, переключение тем же путём, что клик (`_confirm_frame_navigation` → `set_current_frame_id` → `frameNavigationRequested`).

**Tech Stack:** PyQt6, pytest (offscreen `_qt_application` фикстура).

**Spec:** `docs/superpowers/specs/2026-12-17-contour-frame-follow-viewport-design.md`

## Global Constraints

- Код только в `plugins/contour/`; новые файлы следуют паттерну `editor_view_parts/*.py` с mixin-классом.
- Запись изменений: `changes/<slug>.feature.md` по-русски; при сдаче `python scripts/release.py check --base main`.
- После изменений кода — `graphify update .`.
- Не менять поведение кликовой навигации и Ctrl+стрелок.

## Review Focus

- Вьюпорт целиком в щели/маргине между кадрами — переключения нет (Task 1).
- Равные площади пересечения — текущий кадр не «перепрыгивает»; среди равных кандидатов — ближайший к центру вьюпорта (Task 1).
- Несохранённые правки + отмена диалога — кадр не сменился, повторного диалога без нового движения вида нет (Task 2).
- Пауза жеста при удерживаемой кнопке мыши — переключение отложено, таймер перезаряжается (Task 2).
- Инициализация пирамиды с центрированием — ложного переключения нет: при доминировании/равенстве текущего кадра планирование не запускается (Task 2).

---

### Task 1: `FixedGridFrameLayout.follow_candidate_frame_id` (чистая геометрия)

**Files:**
- Modify: `plugins/contour/src/contour/application/frame_lod.py` (в класс `FixedGridFrameLayout`, после `frame_ids_intersecting`)
- Test: `plugins/contour/tests/unit/test_frame_lod_pyramid.py`

**Interfaces:**
- Consumes: `FixedGridFrameLayout.frame_ids_intersecting(rect, lod, buffer_cells=0)`, `frame_id_to_scene_rect(frame_id, lod)`.
- Produces: `FixedGridFrameLayout.follow_candidate_frame_id(self, viewport_rect: QRectF, lod: int, current_frame_id: int | None) -> int | None` — кадр-кандидат для автосмены или `None`.

- [ ] **Step 1: Написать падающие тесты** (в `test_frame_lod_pyramid.py`; `FakePyramidStore`: 12 кадров 64×48, gap=4 → шаг 68×52)

```python
def _grid_layout() -> FixedGridFrameLayout:
    return FixedGridFrameLayout(frame_count=12, columns=4, frame_store=FakePyramidStore(), gap=4)


def test_follow_candidate_prefers_frame_covering_viewport_better() -> None:
    # Кадр 0 (x 0..64) виден на 24 px, кадр 1 (x 68..132) — целиком.
    assert _grid_layout().follow_candidate_frame_id(QRectF(40.0, 0.0, 100.0, 48.0), 0, 0) == 1


def test_follow_candidate_keeps_current_on_area_tie() -> None:
    # Кадры 1 и 2 видны целиком одинаково; текущий — 1.
    assert _grid_layout().follow_candidate_frame_id(QRectF(68.0, 0.0, 132.0, 48.0), 0, 1) is None


def test_follow_candidate_breaks_area_ties_toward_viewport_center() -> None:
    # Кадры 1,2,3 целиком; центр вьюпорта x=168 совпадает с центром кадра 2.
    assert _grid_layout().follow_candidate_frame_id(QRectF(68.0, 0.0, 200.0, 48.0), 0, 0) == 2


def test_follow_candidate_returns_none_when_viewport_in_gap() -> None:
    # Щель x 200..204 между кадрами 2 и 3.
    assert _grid_layout().follow_candidate_frame_id(QRectF(200.0, 0.0, 4.0, 48.0), 0, 0) is None
```

- [ ] **Step 2: Прогнать — убедиться, что падают** (`AttributeError: ... follow_candidate_frame_id`)

Run: `python -m pytest plugins/contour/tests/unit/test_frame_lod_pyramid.py -k follow_candidate -v`

- [ ] **Step 3: Реализовать метод** (алгоритм: среди `frame_ids_intersecting(viewport_rect, lod, buffer_cells=0)` площадь пересечения `viewport_rect.intersected(frame_id_to_scene_rect(...))`; площадь `> 0`; равные площади (eps `1e-6`) сравниваются по квадрату расстояния центров пересечения до `viewport_rect.center()`; вернуть кандидата с максимальной площадью, только если она строго больше площади пересечения `current_frame_id` больше чем на eps, иначе `None`)

- [ ] **Step 4: Прогнать — tests pass**

Run: `python -m pytest plugins/contour/tests/unit/test_frame_lod_pyramid.py -k follow_candidate -v`

- [ ] **Step 5: Commit** `git add -A plugins/contour && git commit -m "feat(contour): geometry for viewport-dominant frame follow"`

### Task 2: Проводка вью — дебаунс-таймер, guard, сигнал

**Files:**
- Modify: `plugins/contour/src/contour/graphics/editor_view_parts/module_state.py` (рядом с `_PYRAMID_VISIBLE_UPDATE_MS`)
- Create: `plugins/contour/src/contour/graphics/editor_view_parts/follow_pyramid_current_frame.py`
- Modify: `plugins/contour/src/contour/graphics/editor_view_parts/construction.py` (таймер после `_pyramid_visible_timer`, импорт константы)
- Modify: `plugins/contour/src/contour/graphics/editor_view.py` (импорт и база `FollowPyramidCurrentFrameMixin`)
- Modify: `plugins/contour/src/contour/graphics/editor_view_parts/refresh_pyramid_visible_frames.py` (в `_refresh_pyramid_visible_frames` после `editorViewportChanged.emit(viewport_rect)` вызвать `self._schedule_pyramid_frame_follow(viewport_rect)`)
- Modify: `plugins/contour/src/contour/graphics/editor_view_parts/pyramid_frame_store.py` (в `set_pyramid_frame_store` первым делом `self._pyramid_frame_follow_timer.stop()`)
- Test: `plugins/contour/tests/unit/test_frame_lod_pyramid.py`

**Interfaces:**
- Consumes: `FixedGridFrameLayout.follow_candidate_frame_id` (Task 1); `PolygonEditorView._pyramid_viewport_scene_rect()`, `_confirm_frame_navigation()`, `set_current_frame_id(frame_id, *, center, emit_signal)`, сигнал `frameNavigationRequested`.
- Produces: `_FollowPyramidCurrentFrameMixin` → методы `_schedule_pyramid_frame_follow(viewport_rect: QRectF) -> None`, `_on_pyramid_frame_follow_timeout() -> None`, шов `_pointer_buttons_down() -> bool`; атрибут `_pyramid_frame_follow_timer` (QTimer single-shot); константа `_PYRAMID_FRAME_FOLLOW_MS = config_int("editor", "pyramid_frame_follow_ms", 250, minimum=0)`.

Логика (определяющая, остальное — по существующим pattern'ам файла):
- `_schedule_pyramid_frame_follow`: если пирамида выключена или `follow_candidate_frame_id(viewport_rect, self._pyramid_current_lod, self._pyramid_current_frame_id)` — `None`, остановить таймер; иначе `start()`.
- `_on_pyramid_frame_follow_timeout`: не пирамида → выход; `_pointer_buttons_down()` → `start()` (отложить) и выход; кандидат из свежего `_pyramid_viewport_scene_rect()`; нет кандидата → выход; `not self._confirm_frame_navigation()` → выход (без переключения); иначе `set_current_frame_id(candidate, center=False, emit_signal=True)` и `frameNavigationRequested.emit(candidate)` — в точности как `mouse_press_event.py:233-241`.
- `_pointer_buttons_down`: `QApplication.mouseButtons() != Qt.MouseButton.NoButton` (шов для теста).

- [ ] **Step 1: Написать падающие тесты** (`FakePyramidStore` сцена lod0: 268×152; вью 200×160; `centerOn(QPointF(168,24))` даёт вьюпорт x 68..268, y -56..104 — кадры 1,2,3,5,6,7 целиком равной площади, центр кадра 2 совпадает с центром вьюпорта)

```python
def _pyramid_view_following(_qt_application):
    view = PolygonEditorView()
    store = FakePyramidStore()
    view.set_pyramid_frame_store(store, frame_count=store.frame_count(), columns=4, enabled=True)
    view.resize(200, 160)
    view.show()
    _qt_application.processEvents()
    view.set_current_frame_id(0, center=False, emit_signal=False)
    emitted: list[object] = []
    view.frameNavigationRequested.connect(emitted.append)
    view.centerOn(QPointF(168.0, 24.0))
    _qt_application.processEvents()
    view._refresh_pyramid_visible_frames()
    return view, emitted


def test_viewport_follow_switches_to_dominant_frame_after_settle(_qt_application) -> None:
    view, emitted = _pyramid_view_following(_qt_application)
    assert view._pyramid_frame_follow_timer.isActive()
    view._on_pyramid_frame_follow_timeout()
    assert emitted == [2]
    assert view.current_frame_id() == 2
    assert not view._pyramid_frame_follow_timer.isActive()


def test_viewport_follow_respects_navigation_guard_cancel(_qt_application) -> None:
    view, emitted = _pyramid_view_following(_qt_application)
    view.set_frame_navigation_guard(lambda: False)
    view._on_pyramid_frame_follow_timeout()
    assert emitted == []
    assert view.current_frame_id() == 0
    assert not view._pyramid_frame_follow_timer.isActive()


def test_viewport_follow_defers_while_pointer_buttons_down(_qt_application) -> None:
    view, emitted = _pyramid_view_following(_qt_application)
    monkeypatch-шов: view._pointer_buttons_down = lambda: True
    view._on_pyramid_frame_follow_timeout()
    assert emitted == []
    assert view._pyramid_frame_follow_timer.isActive()  # отложен до отпускания


def test_viewport_follow_stays_when_current_frame_dominates(_qt_application) -> None:
    # Тот же setup, но centerOn на кадр 0 (QPointF(32, 24)): кадр 0 целен,
    # кадр 1 целен (равная площадь) → планирование не запускается.
    ...
    assert not view._pyramid_frame_follow_timer.isActive()
```

- [ ] **Step 2: Прогнать — падают** (`AttributeError: _pyramid_frame_follow_timer`)
- [ ] **Step 3: Реализовать** (файлы/логика выше)
- [ ] **Step 4: Прогнать — tests pass; затем весь файл тестов**

Run: `python -m pytest plugins/contour/tests/unit/test_frame_lod_pyramid.py -v`

- [ ] **Step 5: Commit** `git commit -am "feat(contour): follow viewport to dominant frame in frame field"`

### Task 3: Запись изменений и проверки

**Files:**
- Create: `changes/contour-frame-follow-viewport.feature.md`

- [ ] **Step 1:** Файл по-русски: в contour при перемещении по полю кадров после остановки вида редактор автоматически переключается на кадр, занимающий наибольшую площадь видимой сцены; при несохранённых правках — диалог сохранения, как при клике по чужому кадру.
- [ ] **Step 2:** `python scripts/release.py check --base main` — успех.
- [ ] **Step 3:** `graphify update .`
- [ ] **Step 4:** `python -m pytest plugins/contour/tests -x -q` — успех.
- [ ] **Step 5:** Commit `git add changes && git commit -m "docs(changes): contour frame follow record"`
