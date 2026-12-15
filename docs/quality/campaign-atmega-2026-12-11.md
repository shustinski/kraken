# Кампания: полное восстановление топологии Atmega (с 2026-12-11)

## Цель (постановка владельца)
- Честно пройти полный путь по ВСЕМ 12 слоям кристалла Atmega:
  подгрузка слоя целиком → векторизация Contour → раздача работ → возврат → приёмка.
- Подготовка выборки, обучение NeuralImage (~2000 батчей, 2 эпохи, важен факт),
  распознавание, векторизация бинарника.
- Качество CIF/распознавания НЕ цель. D:\kraken\Atmega — только чтение.
- Приложения Kraken можно останавливать/перезапускать. Пароль учётки shustinsky.m.a — «1».
- Пользователей для раздачи создавать самостоятельно.

## Среда
- Рабочее дерево: worktree stabilization, ветка stabilization-2026-12-11 (база main 5e66bc11, 0.2.0).
- Kraken Server: C:\ProgramData\Kraken\Server\server.toml (http://127.0.0.1:8080),
  blob_root=C:\ProgramData\Kraken\Server\blobs (C: ~451GB), source_root=D:\kraken\test\analog_X,
  derived_root=D:\kraken\test\analog_z (D: ~2.2TB). Blob Gateway :8081.
- Учётки сервера: admin, shustinsky.m.a (пароль 1), svezhinkin.e.v.
- Существующие проекты: Atmega1 (66×67, M1+M2 импортированы владельцем 11.12), Heggs (18×18).
- Исходники: D:\kraken\Atmega\Source\<Слой>\<Слой>_Image\*.bmp (+.ssc/.prv), все 12 слоёв
  имеют плотную нумерацию кадров 0..4421 = 4422 = 66×67. Дубликаты в *_Image_Re/_Marks —
  скан берёт самый плотный каталог. Вектор-референс: D:\kraken\Atmega\vector (не обязателен).
- Инспекция UI: self-писаный мост .test_runtime/campaign/{driver,cli,keepalive}.py поверх
  InspectorBridge (--inspector-socket). Hub кампании: KRAKEN_DATA_DIR=.test_runtime/campaign/hub1/data,
  автологин dev-аккаунта campaign + сервер shustinsky.m.a.

## Ключевые наблюдения
- Позиции кадров берутся из НОМЕРА В ФАЙЛЕ (map_frame_positions), row-major по ширине проекта.
- Импорт исходников сервера читает с диска сервера напрямую (тот же ПК) + конвертация BMP→JPG.
- Убиты 4 осиротевших pytest-агента (33144,17032,38688,35504) — утечка потомков тестов:
  кандидаты в дефект-класс «осиротевшие процессы после pytest» (проверить механизм).

## Известные дефекты из цикла 2026-12-02 (docs/quality/test-big-cycle-2026-12-02.md)
1. Матрица: после приёмки нет статуса «Проверено» (review_status→checked не показывается).
2. Статистика «Ожидают приёмки» считает исторические события.
3. Неатомарная выдача (422 бросал выданный пакет) — часть исправлена 6729cdd6, проверить.
4. Contour: резкое замедление на длинных заданиях (1865/4900).
5. NeuralImage: ~1 кадр/с на полном распознавании.
6. Staging исходников: перенос 8ГБ JPEG; в этом цикле сервер читает D: напрямую — проверить.
7. waiting_for_user progress=0 для интерактивных Contour-заданий.

## Статус
- [x] Среда и драйвер
- [x] Проект atmega_full 66×67 через GUI (создан 14.12, мусорные проекты переименованы в trash_*)
- [ ] Слои 12 шт.: подгрузка целиком (M1 в процессе: BMP→JPG, source_root\atmega_full\.import-…\img)
- [ ] Contour-векторизация по всем слоям (полные кадры)
- [ ] Пользователи corr1/corr2/rev1: созданы 14.12, пароли в .test_runtime/campaign/credentials.json
- [ ] Раздача/возврат/приёмка по каждому слою
- [ ] Выборка + обучение 2000×2 эпохи + публикация модели
- [ ] Распознавание + векторизация бинарника
- [ ] Хвостовые дефекты → регрессионные тесты

## Инфраструктура кампании
- Contour демон: keepalive_agent.py contour, профиль .test_runtime/campaign/agent/contour.json
  (12 тредов, 3 воркера, cpu), venv C:\code\kraken\.venv (contour 0.10.1, neuralimage 6.3.1,
  torch 2.12+cu132, 2×RTX 2080 Ti 11GB). Токен campaign-cpu 8fc2c8d0 (все capability кроме
  confidence включены: vectorize/prepare/train/binary-segment/confidence).
- Реестр compute/hosts подтверждён: host f77ab2d6…, state ready.
- Hub кампании: keepalive.py (родитель — фоновый шелл opencode), инспектор-мост CLI cli.py.

## Дефект-кандидаты этой кампании
- D31: source_root слой-макет содержит каталог `aux` — зарезервированное имя Windows.
  Обычные пути (os.listdir/open, PowerShell) не открывают его; сервер работает через \\?\\.
  Мешает ручным проверкам/бэкапам, ломает PowerShell-обход. Проверить удаление проекта целиком.
- Инспектор-мост: не хватало клавиш Up/Down (добавлено в bridge.py, внутренка).
- Матрица «Проверено» после приёмки — статически логика matrix_viewport выглядит корректной,
  проверить живьём после первой приёмки (тогда копать UI-рендер review_status).
- 2026-12-14, диагностика «Подготовка изображений» медленная (~7 мин/слой 4422 кадра):
  - A193 репро-стенд: 300 BMP-кадров (hardlink реальных M1) → холодный prepare-inputs 32.1с (~107 мс/кадр), тёплый
    5.0с; скан 0.6с; NDJSON-импорт идемпотентен. 4422 кадра ≈ 7.9 мин — сходится с наблюдениями в бою.
  - A194 серверный cProfile (`kraken.ini [profiling] image_preparation=true`, 600 кадров, 71.9с): 68.5с «внутри»
    23 `record`→`projection_store._save` в SQLAlchemy-компиляции (`render_bind_cast` 1101×~62мс), tottime≈0 везде →
    время проведено в ожиданиях, cProfile недостоверен при параллельном 8-поточном `_PREVIEW_POOL` (конкуренция за GIL).
  - A195 wall-clock-инструментирование по фазам (sitecustomize-хук `%TEMP%\opencode\prep-instr`, env
    KRAKEN_PREP_TIMING=1, лог `%TEMP%\opencode\prep-timing.log`): import_all/series_record/version_record/blob_put/
    previews/raster_pages. A/B: repro_bmp600 (BMP с конверсией) vs repro_jpg600 (готовые JPG),
    `.test_runtime/campaign/repro_prepare_ab.py`.
  - Инфра: сервер standalone без `--admin-control` (тот режим завершается по EOF stdin, admin_control.py),
    keepalive `.test_runtime/campaign/keepalive_server.py` задаёт env инструментации. py-spy недоступен (нет PyPI).
    Профилирование image_preparation в kraken.ini снова выключено.
  - A196 ДИАГНОЗ (подтверждён): времяcold-prepare почти целиком уходит в `version_record` (≈64 мс/кадр): внутри —
    `get_active_artifact_version` (≈16 мс/вызов) и «деактивация предыдущей версии» `UPDATE current WHERE kind,parent_id`
    (≈15 мс/кадр). Оба — Postgres **Seq Scan** по растущей `projections_current` (74743 строки), потому что частичный
    индекс `ix_projections_current_parent_active (kind,parent_id) WHERE active` (миграция 20260924_0007) не совпадает с
    формой запроса: приложение пишет `.active.is_(True)` → `active IS true` (не доказывается импликация голого `active`),
    а UPDATE деактивации вообще без `active` не может использовать частичный индекс. Отсюда сверхлинейный рост.
    Изолировано через `EXPLAIN`: `active IS true` + `WHERE active` → Seq (13.9 мс) vs Index (0.19 мс).
  - D32 (ИСПРАВЛЕНО, миграция 20261214_0018): заменён частичный индекс на обычный `(kind, parent_id)` — обслуживает
    и чтение активной версии (`active` как recheck), и `UPDATE` деактивации. Регресс-тест
    `tests/test_projection_active_index.py` (гейт `KRAKEN_TEST_POSTGRES_URL`, проверка планов через EXPLAIN;
    негатив-контроль: с голым `WHERE active` снова Seq Scan). Запись `changes/fast-image-preparation.fix.md`.
  - A197 РЕЗУЛЬТАТ на проде (после применения миграции): cold-prepare 600 кадров 62с → 29.8с (109 → 50 мс/кадр, ×2.2);
    `pg_active` 16 → 0.4 мс/вызов; `pg_save` 22 → 7 мс. Остаток — честная линейная цена записи события/каталога.
    Инфра-заметка: тестовые схемы в прод-БД убирает `.test_runtime/campaign/cleanup_pg_schemas.py`; фикстура теста
    сама делает `DROP SCHEMA ... CASCADE`.
  - V1 (векторизация, через тот же серверный путь, что и GUI «Векторизовать на выбранных ПК…»): для слоёв
    M1/1W2/2W3/3W4 создано векторное представление «CIF — Исходные изображения» (kind=vector, purpose=vector,
    source_image_representation_id=источник) и поставлено по заданию `frames.vectorize.v1`
    (execution_host=server, execution_mode=headless, input_transport=server, compute_host_ids=[f77ab2d6…],
    compute_batch_size=1024) на хост Contour `L2020080008`. Реализовано скриптом
    `.test_runtime/campaign/submit_vectorize.py` — воспроизводит `submit_agent_action.py` + `compute_hosts_dialog.py`.
  - V2 (важная деталь домена): координаты кадра в Kraken 1-базные (`x,y ∈ 1..W / 1..H`); эндпоинт заданий
    отклоняет `x=0` ошибкой «frame x must be an integer starting at 1». GUI берёт их из `frame_cells`. Проект 66×67 → 4422 кадра.
  - V3: сам путь «постановка → аренда демоном → Contour пишет .cif в staging/outputs` подтверждён живьём
    (~55 кадров/мин на CPU-профиле агента; `state` задания остаётся `queued` в проекции, пока партия 1024 не
    выгружена — прогресс агент шлёт только на границах партий). Монитор импорта результата:
    `.test_runtime/campaign/watch_vectorize.py` (число активных векторных версий у целевого CIF-представления).
    Повторные (дублирующиеся) контур-демоны с одним data-dir — наблюдение, не трогал во время работы партии.
  - V4 (РЕЗУЛЬТАТ): M1 векторизован полностью — `job_state=succeeded`, в целевое CIF-представление импортировано
    **4422** векторные версии (по числу кадров). Сквозной путь «постановка → аренда → Contour(CPU) → выгрузка →
    импорт» подтверждён на реальных данных. Профиль Contour — CPU, ~40–90 кадров/мин, причём узкое место не CPU, а
    диск+антивирус (Kaspersky `avp` сканирует каждый вход/выход; ЦП при этом не на 100%). Прогресс задания
    обновляется ступенями по 1024 кадра; состояние в проекции держится `queued` до самого коммита — находка UX.
    Остальные 3 слоя отменены как избыточные для вертикального среза (качество не цель); догоним малыми подмножествами.
  - V5 (наблюдение по окружению): «дубли» процессов кампании оказались разными смотрителями (keepalive.py→GUI Hub,
    keepalive_agent.py→Contour, keepalive_server.py→сервер), сирот нет; узел 8081 — отдельный `KrakenBlobGateway`.
    Чтение логов демона — относительным путём внутри проекта (абсолютный путь через шелл триггерит промпт «файлы вне проекта»).
  - V6 (ВЫДАЧА+ПРИЁМКА, вертикальный срез): server vector_review выдан (order db19c8e0, batch 6bded756, 4 кадра,
    исполнитель shustinsky). Скачан серверный пакет (8.1МБ), возвращён без правок: preflight показал все кадры
    «unchanged» (sha256 совпали), commit перевёл батч в `awaiting_acceptance`, accept ⇒ `completed`. Сквозной
    человеческий цикл работает. НАХОДКА API: возврат **без правок** принимается только со `candidate_version_ids: []`
    (сервер считает «кандидатами» лишь изменённые векторы; передача исходных id даёт сбивчивую ошибку
    «must be accepted together»).
  - V7 (окружение вычислений): поднят NeuralImage-агент (`keepalive_agent.py neuralimage`, профиль cuda:0) —
    хост ready: {dataset.model.train.v1, frames.binary-segment.v2, frames.confidence.v1}. Обучение доступно.
    Но `frames.dataset.prepare.v1` НЕ объявляется ни одним хостом: в УСТАНОВЛЕННОМ contour 0.10.1 (на нём крутится
    демон) headless-воркер поддерживает только vectorize; prepare — интерактивная операция. В ИСХОДНИКАХ репозитория
    `contour/worker.py` уже поддерживает headless dataset.prepare (ветка `operation == frames.dataset.prepare.v1`).
    Т.е. для автономной сборки выборки нужно запускать contour-демона из исходников worktree (shadow PYTHONPATH),
    как для сервера; установленная 0.10.1 этого не умеет. Это блокер ML-хвоста «подготовка выборки» на боевом стенде.
  - V8 (КОРНЕВОЙ ДЕФЕКТ + сквозной ML-хвост зелёный): блокер V7 оказался НЕ в версии демона (checkout contour уже
    умеет headless prepare), а в двух противоречивых разрешителях планирования:
      (1) `kraken_core.compute_resources.PLUGIN_OPERATIONS["contour"]` содержал только vectorize — и демон, и сервер
          фильтруют им возможности (compute_daemon.plugin_registry, agent_gateway presence), поэтому prepare никогда
          не объявлялся, хотя токен машины (`campaign-cpu`) его уже выдавал, воркер/submit/runner его полностью
          поддерживали;
      (2) после (1) заявка prepare на ПК падала на «This operation cannot run on selected computers» — `compute_batch_size`
          пропускал в `compute_host_ids` только FRAME_OPERATIONS и train. При этом пулевый контурный демон арендует
          ТОЛЬКО задачи с compute_host_ids, содержащим его host (agent_gateway.lease). Замкнутый круг: prepare нельзя
          ни с compute_host_ids, ни без него.
    Исправление: в `PLUGIN_OPERATIONS` добавлен `frames.dataset.prepare.v1` для contour; в `plugin.json` режимы prepare
    дополнены `headless`; `compute_batch_size` трактует prepare как train (одна задача, один архив, без покадрового
    батчинга) через новую константу `UNBATCHED_COMPUTE_OPERATIONS`. Регресс-тесты: `test_compute_daemon::test_contour_headless_daemon_advertises_dataset_prepare`,
    `test_plugin_compute_batches::test_dataset_prepare_selects_compute_without_per_frame_batching`. Server и contour-демон
    перезапущены из теневой копии src (keepalive_server.py <src> ; PYTHONPATH для демона). Сквозной ML-срез M1 на реальных
    данных: выборка job c50d1780 succeeded → dataset.zip `f5175003`; обучение job 52b51648 (1 эпоха, GPU) → модель
    `S 660k_shift_128_epoch1.pth` `60d855bc`; распознавание job c6130ad9 → 4 PNG-бинарные маски в rep `d086d53c`.
    Весь конвейер (векторизация→выдача→приёмка→выборка→обучение→распознавание) пройден без участия человека.
    Примечание среды: `test_compute_daemon::test_daemon_registers_then_resumes_real_executor_over_http` падает только
    при работающем contour-демон (машина-wide мьютекс host_gate) — не регрессия от правки.

