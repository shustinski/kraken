# Фильтр «С дополнительными выходами» в выборе архитектуры — план реализации

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Добавить в фильтр типа архитектуры NeuralImage пункт «С дополнительными выходами» и показывать поддержку дополнительных выходов у выбранной модели.

**Architecture:** `ArchitectureSelector` (единственный виджет выбора, `plugins/neuralimage/src/neuralimage/view/architecture_selector.py`) получает способность моделей отдельным параметром `set_catalog(..., auxiliary_names=...)` и фильтрует по ней как по псевдо-категории `auxiliary`. Панель (`settings_panel_parts/sync_patch_size_controls.py`) передаёт имена из существующего `AUXILIARY_PREDICTION_MODEL_NAMES`. Виджет не узнаёт про регистратор моделей ничего сам.

**Tech Stack:** Python 3.14, PyQt6, pytest (+ pytest-qt через явный `QApplication`), ruff.

**Spec:** `docs/superpowers/specs/2026-12-18-architecture-auxiliary-filter-design.md`

## Global Constraints

- Новые зависимости запрещены (AGENTS.md «Dependencies»).
- `ruff` line-length = 120, target Python 3.14 (`pyproject.toml:146-148`).
- Единственный источник способности модели давать дополнительные выходы — `AUXILIARY_PREDICTION_MODEL_NAMES` из `neuralimage.model.NeuralNetwork.registrator`; новый список в UI не заводится.
- `ArchitectureSelector` не импортирует `registrator` и ничего не знает о моделях — способности приходят извне.
- Публичная сигнатура `set_catalog` остаётся обратно совместимой: новый параметр только именованный.
- Тексты для сотрудника — по-русски; запись в `changes/<slug>.feature.md` обязательна в той же ветке (AGENTS.md «Версии Kraken и журнал изменений»).
- Тесты запускаются из корня репозитория: `python -m pytest <путь> -q` (`pyproject.toml:127-144`).

## Review Focus

- Восстановленные настройки с моделью без дополнительных выходов при активном фильтре `auxiliary`: модель обязана остаться в списке и быть выбранной — иначе тихая подмена архитектуры при запуске обучения.
- Смена языка интерфейса при активном фильтре `auxiliary`: фильтр и подпись не сбрасываются, текст подписи на новом языке.
- Модель вне каталога (подпись «Сохранённая модель», например чекпойнт из файла): метка «доп. выходы» не появляется, даже если имя случайно совпало с частью строки.
- Одно имя в нескольких группах каталога: в списке под фильтром модель показывается один раз.
- Продолжение обучения из файла модели (`_model_selector_applicable == False`): селектор остаётся отключённым, новый пункт не делает его активным.

---

### Task 1: Фильтр по способности и метка в подписи виджета

**Files:**
- Modify: `plugins/neuralimage/src/neuralimage/view/architecture_selector.py` (`__init__` L52-54, `set_language` L64-82, `set_catalog` L84-87, `_populate` L89-110)
- Test: `plugins/neuralimage/tests/test_architecture_selector.py` (создать)

**Interfaces:**
- Consumes: ничего из других задач.
- Produces: `ArchitectureSelector.set_catalog(groups: Mapping[str, Sequence[str]], selected: str, *, auxiliary_names: Sequence[str] = ()) -> None`; значение фильтра способности — `"auxiliary"` в `self.category.currentData()`; метка подписи `" · доп. выходы"` (ru) / `" · auxiliary outputs"` (en).

- [ ] **Step 1: Написать падающий тест на состав списка под фильтром**

В `plugins/neuralimage/tests/test_architecture_selector.py` — фикстура `qapp` как в `plugins/neuralimage/tests/test_model_training_editor.py:20-22`, затем:

```python
GROUPS = {
    "stable": ["EfficientUNet"],
    "experimental": ["EfficientUNetMax", "FrameUnet", "quasi_dual_scale_unet", "UNetWithContextBranch"],
    "deprecated": ["M 720k"],
}
AUXILIARY = ["FrameUnet", "quasi_dual_scale_unet", "UNetWithContextBranch"]


def _items(combo) -> list[str]:
    return [combo.itemData(index) for index in range(combo.count())]


def test_auxiliary_filter_lists_only_capable_models(qapp):
    selector = ArchitectureSelector()
    selector.set_language(True)
    selector.set_catalog(GROUPS, "EfficientUNet", auxiliary_names=AUXILIARY)
    selector.category.setCurrentIndex(selector.category.findData("auxiliary"))
    assert _items(selector.model) == ["EfficientUNet", *AUXILIARY]
    assert selector.model.currentData() == "EfficientUNet"
```

- [ ] **Step 2: Убедиться, что тест падает**

Run: `python -m pytest plugins/neuralimage/tests/test_architecture_selector.py -q`
Expected: FAIL — `TypeError: set_catalog() got an unexpected keyword argument 'auxiliary_names'`.

- [ ] **Step 3: Реализовать параметр, пункт фильтра и метку**

В `architecture_selector.py`:

1. В `__init__` рядом с `self._groups` инициализировать `self._auxiliary: tuple[str, ...] = ()` — до первого вызова `set_language(False)`, который дёргает `_populate()`.
2. В `set_language` добавить пятый пункт: ключи `("all", "stable", "experimental", "deprecated", "auxiliary")`, метки `("Все архитектуры", "Основные", "Экспериментальные", "Устаревшие", "С дополнительными выходами")` и для `en` — `("All architectures", "Stable", "Experimental", "Legacy", "Auxiliary outputs")`. Механизм сохранения выбора через `findData(previous)` не трогать.
3. В `set_catalog` принять `auxiliary_names` и сохранить как `tuple(dict.fromkeys(str(name) for name in auxiliary_names))` — дедуп без потери порядка.
4. В `_populate` развести источники: при `category == "auxiliary"` — `names = list(self._auxiliary)`, иначе существующее объединение групп. Вставка `self._selected` и `dict.fromkeys` остаются общими.
5. В подпись добавить суффикс: `f"{self._selected} · {category_label}{mark}"`, где `mark = " · доп. выходы"` при `self._russian` и `" · auxiliary outputs"` иначе, если `self._selected in self._auxiliary`, иначе `""`. Поиск `group` оставить по `self._groups`, чтобы фильтр способности не менял метку жизненного цикла.

- [ ] **Step 4: Убедиться, что тест проходит**

Run: `python -m pytest plugins/neuralimage/tests/test_architecture_selector.py -q`
Expected: PASS

- [ ] **Step 5: Добавить тесты метки, языка и некаталожной модели**

```python
def test_auxiliary_marker_is_visible_in_both_languages(qapp):
    selector = ArchitectureSelector()
    for russian, marker in ((True, "доп. выходы"), (False, "auxiliary outputs")):
        selector.set_language(russian)
        selector.set_catalog(GROUPS, "FrameUnet", auxiliary_names=AUXILIARY)
        assert marker in selector.description.text()
        selector.set_catalog(GROUPS, "EfficientUNet", auxiliary_names=AUXILIARY)
        assert marker not in selector.description.text()


def test_language_switch_keeps_auxiliary_filter_and_translates_it(qapp):
    selector = ArchitectureSelector()
    selector.set_language(True)
    selector.set_catalog(GROUPS, "FrameUnet", auxiliary_names=AUXILIARY)
    selector.category.setCurrentIndex(selector.category.findData("auxiliary"))
    selector.set_language(False)
    assert selector.category.currentData() == "auxiliary"
    assert selector.description.text().endswith("Experimental · auxiliary outputs")


def test_model_outside_catalog_gets_no_auxiliary_marker(qapp):
    selector = ArchitectureSelector()
    selector.set_language(True)
    selector.set_catalog(GROUPS, "checkpoint_best", auxiliary_names=AUXILIARY)
    selector.category.setCurrentIndex(selector.category.findData("auxiliary"))
    assert "доп. выходы" not in selector.description.text()
    assert "Сохранённая модель" in selector.description.text()
```

```python
def test_auxiliary_filter_never_shows_a_model_twice(qapp):
    selector = ArchitectureSelector()
    selector.set_language(True)
    selector.set_catalog(
        {"stable": ["FrameUnet", "EfficientUNet"], "experimental": ["FrameUnet"]},
        "FrameUnet",
        auxiliary_names=["FrameUnet"],
    )
    selector.category.setCurrentIndex(selector.category.findData("auxiliary"))
    assert _items(selector.model) == ["FrameUnet"]
```

- [ ] **Step 6: Прогнать файл тестов целиком**

Run: `python -m pytest plugins/neuralimage/tests/test_architecture_selector.py -q`
Expected: PASS (5 тестов)

- [ ] **Step 7: Коммит**

```bash
git add plugins/neuralimage/src/neuralimage/view/architecture_selector.py plugins/neuralimage/tests/test_architecture_selector.py
git commit -m "feat(neuralimage): фильтр «с дополнительными выходами» в выборе архитектуры"
```

---

### Task 2: Панель передаёт способности моделей в селектор

**Files:**
- Modify: `plugins/neuralimage/src/neuralimage/view/settings_panel_parts/sync_patch_size_controls.py:219-222`
- Test: `plugins/neuralimage/tests/test_model_training_editor.py`

**Interfaces:**
- Consumes: `ArchitectureSelector.set_catalog(..., auxiliary_names=Sequence[str])` и значение фильтра `"auxiliary"` из Task 1.
- Produces: панель с активным фильтром `auxiliary` показывает ровно модели из `AUXILIARY_PREDICTION_MODEL_NAMES` (плюс выбранная, если её там нет).

- [ ] **Step 1: Написать падающий тест на панель**

В конец `plugins/neuralimage/tests/test_model_training_editor.py` (фикстура `panel` уже есть, L25-33):

```python
def test_auxiliary_filter_in_panel_lists_catalog_capable_models(panel):
    from neuralimage.model.NeuralNetwork.registrator import AUXILIARY_PREDICTION_MODEL_NAMES

    panel.set_model("EfficientUNet")
    selector = panel.architecture_selector
    selector.category.setCurrentIndex(selector.category.findData("auxiliary"))
    listed = [selector.model.itemData(i) for i in range(selector.model.count())]
    assert [name for name in listed if name != "EfficientUNet"] == [
        "FrameUnet", "quasi_dual_scale_unet", "UNetWithContextBranch",
    ]
    assert set(AUXILIARY_PREDICTION_MODEL_NAMES) == {"FrameUnet", "quasi_dual_scale_unet", "UNetWithContextBranch"}
    assert panel.get_selected_model() == "EfficientUNet"
    selector.model.setCurrentIndex(selector.model.findData("FrameUnet"))
    assert "доп. выходы" in selector.description.text()
    # Метка видна и без фильтра по способности — это и есть вторая половина A+.
    selector.category.setCurrentIndex(selector.category.findData("all"))
    assert "доп. выходы" in selector.description.text()
```

- [ ] **Step 2: Убедиться, что тест падает**

Run: `python -m pytest plugins/neuralimage/tests/test_model_training_editor.py::test_auxiliary_filter_in_panel_lists_catalog_capable_models -q`
Expected: FAIL — `findData("auxiliary")` возвращает `-1`, список моделей не отфильтрован.

- [ ] **Step 3: Передать список в `set_catalog`**

В `_sync_model_editor` (`sync_patch_size_controls.py:219-222`) дополнить вызов именованным аргументом; порядок — по каталогу `stable → experimental → deprecated`:

```python
auxiliary_names=[
    name
    for name in (*self.models, *self.experimental_models, *self.deprecated_models)
    if name in AUXILIARY_PREDICTION_MODEL_NAMES
],
```

`AUXILIARY_PREDICTION_MODEL_NAMES` уже импортирован в этом модуле (`sync_patch_size_controls.py:8`).

- [ ] **Step 4: Убедиться, что тест проходит**

Run: `python -m pytest plugins/neuralimage/tests/test_model_training_editor.py::test_auxiliary_filter_in_panel_lists_catalog_capable_models -q`
Expected: PASS

- [ ] **Step 5: Добавить тест на режим «только распознавание»**

Селектор в этом режиме отключён (`sync_patch_size_controls.py:223`), и новый пункт не должен делать его доступным:

```python
def test_auxiliary_filter_does_not_enable_selector_for_recognition_mode(panel):
    panel.sync_business_logic_controls("recognition_only")
    assert panel.architecture_selector.isEnabled() is False
    assert panel.architecture_selector.category.findData("auxiliary") >= 0
    panel.sync_business_logic_controls("train_only")
```

Run: `python -m pytest plugins/neuralimage/tests/test_model_training_editor.py::test_auxiliary_filter_does_not_enable_selector_for_recognition_mode -q`
Expected: PASS сразу (поведение существующее; тест фиксирует регрессию).

- [ ] **Step 6: Проверить регрессии селектора и панели**

Run: `python -m pytest plugins/neuralimage/tests/test_model_training_editor.py plugins/neuralimage/tests/test_settings_optimizer_ui_parts -q`
Expected: PASS. Существующий `test_visible_catalog_keeps_restored_legacy_selection_under_filter` (L36-46) и `test_settings_optimizer_ui_parts/settings_panel_toggles.py:127` должны остаться зелёными без правок.

- [ ] **Step 7: Коммит**

```bash
git add plugins/neuralimage/src/neuralimage/view/settings_panel_parts/sync_patch_size_controls.py plugins/neuralimage/tests/test_model_training_editor.py
git commit -m "feat(neuralimage): связь фильтра архитектуры с составом доп. выходов"
```

---

### Task 3: Запись в журнал изменений и финальная проверка

**Files:**
- Create: `changes/architecture-auxiliary-filter.feature.md`

**Interfaces:**
- Consumes: изменения Task 1 и Task 2.
- Produces: запись журнала для сборки релиза; чистые `ruff` и тесты модуля.

- [ ] **Step 1: Написать запись журнала**

`changes/architecture-auxiliary-filter.feature.md` — по-русски, про сотрудника, без заголовков (формат как в `changes/contour-frame-follow-viewport.feature.md`): в «Модель и обучение → Архитектура» в фильтре типов появился пункт «С дополнительными выходами», он оставляет только архитектуры, у которых можно включить дополнительные предсказания; выбранная модель остаётся в списке, даже если не проходит фильтр; в строке под списком поддерживающая модель помечена «доп. выходы».

- [ ] **Step 2: Проверить формат записи**

Run: `python scripts/release.py check --base main`
Expected: успех; запись распознана как `feature`, претензий к формату нет.

- [ ] **Step 3: Линт и тесты модуля**

Run: `python -m ruff check plugins/neuralimage/src/neuralimage/view/architecture_selector.py plugins/neuralimage/src/neuralimage/view/settings_panel_parts/sync_patch_size_controls.py plugins/neuralimage/tests/test_architecture_selector.py plugins/neuralimage/tests/test_model_training_editor.py`
Expected: `All checks passed!`

Run: `python -m pytest plugins/neuralimage/tests/test_architecture_selector.py plugins/neuralimage/tests/test_model_training_editor.py -q`
Expected: PASS

- [ ] **Step 4: Обновить граф знаний и коммит**

```bash
graphify update .
git add changes/architecture-auxiliary-filter.feature.md graphify-out
git commit -m "docs(neuralimage): запись журнала о фильтре архитектур с доп. выходами"
```
