# Стриминг CIF-меток по HTTP + RAM-кэш распарсенных полигонов

## Проблема
На импортированном слое (M1/M2) «Подготовить выборку в Contour» висит минуты,
хотя импорт картинок пропускается. Причина: интерактивный job перед запуском
Contour **скачивает на диск все 4422 файла `.cif`** по одному
(`kraken_agent/server_worker.py:422-427`, 2 HTTP round-trip на файл ≈ 8–9 минут),
а `ContourKrakenSession.load` потом требует их локально.

Цель пользователя: на ПК не скачиваются входные данные. CIF и картинки стримятся
по HTTP. На диске остаются только формируемая выборка (выход) и кэши.
Распарсенные полигоны кэшируются в RAM, с предзагрузкой соседей.

## Ключевые точки (подтверждено)
- `ServerAssetSource.open(relative_path)` (`src/kraken_core/asset_source.py:84`)
  generic: по relative_path → artifact_version_id качает HTTP, проверяет sha256,
  держит байты только в памяти. Работает и для CIF. Сервер менять не нужно.
- Картинки уже стримятся так (`AssetImageLoader`, `kraken_bridge.py:453`).
- Headless-воркер уже читает CIF из `server_source` (`worker.py`).
- Парсер CIF принимает текст в памяти: `load_cif_primitives_klayout(path, text=...)`
  (`cif_klayout_reader.py:41`), файловый reader нужен только для opencif-бэкенда.
- Виджет уже кэширует распарсенные полигоны соседей в RAM:
  `_neighbor_vector_cache` (`widget.py:339`), и есть пайплайн предзагрузки
  `_schedule_frame_prefetch` → `_prefetch_frame_neighborhood`
  (`prefetch_frame_neighborhood.py`) с режимом `vectors_only`.
- Центральная читалка CIF: `_load_cif_overlay_polygons` (`load_cif_overlay_polygons.py:83`)
  → `_find_matching_cif_path` → `load_polygons_vector(cif_path)` (читает диск).
- Индекс CIF: `stem → путь` через `_workspace.resolve_cif_path` / `set_cif_index`.

## План изменений
1. **Агент** (`server_worker.py:422-427`): когда `stream_inputs`
   (input_transport=server), не скачивать `vector_inputs` на диск. Оставить
   метаданные в манифесте, чтобы Contour стримил каждый CIF по требованию.
2. **Bridge** (`kraken_bridge.py`): при стриминге добавить CIF `vector_inputs`
   в map `ServerAssetSource.inputs` (синтетические `PluginFrameInput` по
   relative_path), убрать требование локальных `.cif` и апфронт `_sha256`.
   CIF-индекс вида `stem → relative_path`. Подключить провайдер стрим-CIF в виджет.
3. **Провайдер стрим-CIF в GUI**: читать байты через `server_source.open(relative)`,
   парсить в полигоны (`load_polygons_cif_text`), кэш распарсенных полигонов в
   bound-LRU RAM по ключу relative_path. Правки — не в кэш (грязное состояние в
   сцене, выход в dataset/cif). Предзагрузка соседей через существующий prefetch.
4. **Парсер**: текстовая точка входа `load_polygons_cif_text(text, *, name)` —
   переиспользует klayout-with-text + дефолтный построчный парсер, без диска.
5. **Тесты**: streaming-job не создаёт `.cif` на диске до открытия кадра;
   провайдер кэширует распарсенные полигоны; prefetch соседей дёргает по одному
   запросу на кадр; повторный заход в кадр не читает сеть.

## Риски
- Индекс CIF — `stem → строка` используется в load/save/return (`set_cif_index`).
  Провайдер должен отдавать relative_path как логический ключ, локальные save — в выход.
- opencif-бэкенд требует путь — в стрим-режиме использовать klayout/дефолтный парсер.

## Параметры (уточнить)
- Радиус предзагрузки CIF: наследовать от изображений (`list_radius=2` + матрица)
  или свой (например ±1)?
- Bound LRU-кэша по байтам: по умолчанию ориентир ~128–256 МБ (CIF ~11 КБ, максимум
  протокола 10000 кадров ≈ 110 МБ).
