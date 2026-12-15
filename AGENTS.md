## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

When the user types `/graphify`, use the installed graphify skill or instructions before doing anything else.

Rules:
- When graphify-out/graph.json exists, use the graph before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. For a precise structural lookup, run a terse `file:line` command — `graphify def NAME`, `graphify callers NAME` / `graphify callees NAME` (add `--depth 3` for callers of callers), `graphify chain FROM TO`, `graphify importers FILE`, `graphify tests NAME`, or `graphify outline FILE`; `callers` already cross-checks with rg, so do not grep again to confirm. Use `graphify query "<question>"` for a broad question about how a feature spans files. Read raw files only for the lines these commands point to. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. When the answer is under a Markdown heading, `graphify section "<heading>"` prints that section's text, so the .md need not be opened. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.

## Версии Kraken и журнал изменений

- Для каждого заметного сотруднику изменения добавь в той же ветке отдельный файл
  `changes/<номер-обращения-или-slug>.<тип>.md`. Типы: `fix`, `feature`,
  `breaking`. Slug состоит из латинских букв и цифр с дефисами или подчёркиваниями.
  Напиши по-русски, в каком модуле и что изменилось для сотрудника. Номер из имени
  файла попадёт в журнал автоматически. Для `breaking` укажи действия при обновлении.
- Для изменений только тестов или внутреннего устройства объясни причину в итогах
  задачи. При сдаче ветки запусти из корня `python scripts/release.py check --base main`
  (или укажи фактическую базовую ветку). Для внутреннего изменения передай также
  `--internal-reason "причина"`. Обычный `check` проверяет формат всех записей.
- В ветке задачи веди только запись. Общую версию и историю меняй при поручении
  подготовить релиз. `python scripts/release.py preview` показывает предлагаемый номер
  и текст. `python scripts/release.py prepare` обновляет `[project].version` в
  `pyproject.toml`, запись Kraken в `uv.lock` и `CHANGELOG.md`, затем удаляет
  включённые фрагменты. Включи все эти изменения в один релизный коммит.
- Исправления повышают PATCH, новая возможность — MINOR, несовместимое изменение
  начиная с 1.0 — MAJOR. В серии 0.x для несовместимого изменения согласуй
  переход и передай `--bump minor` или `--bump major`. Номер комплекта Kraken
  независим от собственных версий плагинов.
- Собирай оба установщика через `packaging/build_windows.ps1` из окружения,
  синхронизированного с подготовленным выпуском. Статус «Доступно отделу» ставь
  после фактической публикации. Подготовка выпуска выполняет только локальные изменения.
- Если подготовка была прервана и осталась `.kraken-release/`, убедись, что процесс
  завершён. При наличии маркера `applying` восстанови файлы из `originals/` по тем же
  относительным путям, затем убери временный каталог и повтори подготовку.
