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

