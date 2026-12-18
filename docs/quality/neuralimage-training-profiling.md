# Профилирование шага обучения NeuralImage

Как получить и как читать данные о том, можно ли ускорить обучение.

## Запуск

```powershell
.\scripts\profile-training.ps1                 # torch.profiler + мониторинг GPU
.\scripts\profile-training.ps1 -Steps 80       # захватить больше шагов
.\scripts\profile-training.ps1 -WithCProfile   # добавить Python-разбор шага
```

Скрипт ставит переменные окружения и запускает Hub; обучение выполняется в
`TrainerProcess` (`mp.Process`) и наследует окружение, поэтому ничего дополнительно
включать в интерфейсе не нужно.

## Что где лежит

| Источник | Как включить | Где результат | Что отвечает |
|---|---|---|---|
| Фазы шага: `data_wait`, `augmentation`, `forward`, `backward`, `optimizer`, `total` | всегда | метрики окна обучения (экспорт в CSV) + журнал: `Профилирование по времени, эпоха N: ...` | какая фаза съедает эпоху |
| Итог по эпохе с долями | всегда | та же строка журнала, поле `dominant_stage` в метрике `epoch_time_breakdown` | куда смотреть первым |
| torch.profiler: ядра GPU, память, пробелы | `NEURALIMAGE_TRAIN_PROFILE=1` | `profiles/train_profile_<timestamp>.json` рядом с моделью (chrome trace) + таблица `Сводка профайлера (top N)` в журнале | простаивает ли карта и какие ядра dominate |
| cProfile по каждому шагу | `NEURALIMAGE_PROFILE_TRAINING=1` (+ `..._TRAINING_STEP_STRIDE`) | `profiling*.log` рядом с моделью | конкретные Python-функции внутри шага |
| Утилизация и память GPU | мониторинг `nvidia-smi dmon` | `.test_runtime/train-profile/<timestamp>/gpu-dmon.csv` | загружена ли карта фактически |

Ключевые переменные окружения: `NEURALIMAGE_TRAIN_PROFILE`,
`NEURALIMAGE_TRAIN_PROFILE_STEPS` (сколько шагов), `NEURALIMAGE_TRAIN_PROFILE_ROW_LIMIT`,
`NEURALIMAGE_TRAIN_PROFILE_MEMORY`, `NEURALIMAGE_TRAIN_PROFILE_RECORD_SHAPES`,
`NEURALIMAGE_TRAIN_PROFILE_WITH_STACK`, `NEURALIMAGE_CUDNN_BENCHMARK`.
Размер трассы растёт с числом шагов и с `WITH_STACK`; для решения задач ускорения
обычно достаточно 40–80 шагов без стека.

Профилирование недоступно в режиме DDP (`start_training_profiler.py`), а `cProfile` и
torch.profiler не конфликтуют: это независимые профилировщики.

## Как читать

Смотришь сначала на доли из строки эпохи, потом сверяешь с утилизацией GPU.

| Наблюдение | Диагноз | Что делать |
|---|---|---|
| `data_wait` > 15 % эпохи, утилизация GPU провалена между шагами | карта голодает на подготовке данных | поднять `dataloader_num_workers`, затем `train_batch_size`; проверить, что аугментации не упираются в GIL; на медленном диске — локальный кэш датасета |
| `augmentation` сопоставима с `forward` | аугментации дороже модели | часть аугментаций переносится на GPU; уменьшать `augmentation_multiplier` в последнюю очередь |
| `forward + backward` ≈ 85–95 % при утилизации GPU ≥ 95 % | вычислительно ограниченное обучение | ускорение только за счёт точности (`fp16`), большего батча, `torch.compile` или распараллеливания по второй карте другим прогоном |
| `optimizer` > 15 % | дорогой оптимизатор при маленьком батче | увеличить батч; проверить режим оптимизатора |
| `validation` большая доля эпохи | валидация проводится слишком часто или на лишнем объёме | увеличить интервал валидации, уменьшить долю валидации |
| `checkpoint` большая доля | частое сохранение | сохранить реже, артефакты писать на локальный диск |
| утилизация GPU высокая, но `total_ms` на шаге растёт к концу эпохи | накопление состояния (графики, кэш предпросмотра, отрисовка) | отключить `show_batch_preview`, увеличить `log_update_frequency`, смотреть cProfile |
| `total_ms` стабильна, но эпоха дольше суммы фаз | время вне цикла (подготовка датасета, экспорт масок) | `save_validation_binary_images`, выгрузка предпросмотра |
| `cuDNN benchmark disabled (auto, N planned batches)` в журнале | включён поиск алгоритмов при малом числе батчей | для коротких прогонов `-CudnnBenchmark 1`, но сравнивать только на равных условиях |

## Правила замера

1. Одно изменение за раз, каждый раз — новый прогон и новый `profiles\`.
2. Сравнивать одинаковое число батчей и одинаковый режим точности: `fp16` меняет и
   время, и сходимость.
3. Первый-второй шаг всегда исключать: туда попадает инициализация cuDNN, аллокатора
   CUDA и поиска алгоритмов.
4. `-WithCProfile` время завышает. Для оценок «на сколько ускорится» использовать
   фазы шага и `gpu-dmon.csv`, а не логи cProfile.
5. На двух картах параллельные прогоны конкурируют за подготовку данных и диск:
   утилизацию читать по каждой карте отдельно.

## Связанный код

- `plugins/neuralimage/src/neuralimage/infrastructure/profiling.py` — общий механизм
  cProfile, ротация логов, разрешение переменных окружения и ini.
- `plugins/neuralimage/src/neuralimage/model/NeuralNetwork/model_train_and_recognition_parts/start_training_profiler.py`
  — torch.profiler: расписание, трасса, сводка.
- `.../publish_epoch_load_breakdown.py`, `.../publish_train_batch_runtime.py` —
  фазы шага и их публикация.
- `docs/superpowers/specs/2026-11-09-neuralimage-cprofile-profiling-design.md` —
  обоснование разделения двух профилировщиков.
