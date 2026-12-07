"""User guide for the Predictions editor, matched to the implemented target generators."""

SECTION_TITLES = {
    'ru': ('1. Что меняет эта вкладка', '2. Какие цели выбрать', '3. Порядок подбора',
           '4. Как понимать веса', '5. Дополнительные параметры', '6. Обучение уверенности',
           '7. Проверка результата и ошибки'),
    'en': ('1. What this tab changes', '2. Choosing targets', '3. A selection procedure',
           '4. Understanding weights', '5. Advanced parameters', '6. Confidence training',
           '7. Evaluating results and pitfalls'),
}

HELP_TEXT = {
    'ru': """
# Предсказания: выбор целей и настройка обучения

## 1. Что меняет эта вкладка

**Маска остаётся основным результатом сегментации.** Здесь можно добавить задачи,
которые учат ту же сеть замечать границы, осевые линии, расстояния и геометрию объекта.
Для каждой выбранной цели создаётся дополнительный выход сети — «голова» — и своя ошибка обучения.
Эталонные карты строятся автоматически из вашей бинарной маски. Отдельно размечать углы или скелет не требуется.

Дополнительная цель — способ направить обучение, а не обещание улучшения. Ошибки и шум исходной маски
попадут и в производные карты. Дополнительные выходы увеличивают объём вычислений и памяти.
Обычное распознавание по-прежнему получает основную маску: выбор цели не включает автоматически экспорт её карты.

Дополнительные выходы поддерживают FrameUnet, UNetWithContextBranch и quasi_dual_scale_unet. Ориентируйтесь на сообщение над настройками:
для архитектуры, формирующей только маску, эти задачи недоступны. При продолжении обучения состав выходов
должен быть совместим с выбранным файлом модели; сохранённые флажки сами по себе не меняют архитектуру файла.

## 2. Какие цели выбрать

Начните с проблемы, которую видно в предсказанной маске. Выберите одну подходящую цель и проверьте её на отложенных кадрах.
В таблице описаны **гипотезы для проверки**, а не гарантии качества.

| Цель | Что сеть учится предсказывать | Когда имеет смысл проверить |
|---|---|---|
| Граница | Полосу вокруг контура объекта, полученную расширением и сужением маски. | Неточные края, слипание близких объектов; сначала проверьте точность контуров разметки. |
| Скелет | Тонкую осевую линию объекта. | Разрывы длинных проводников и потеря тонких связей. |
| Поле расстояний (SDF) | Расстояние до границы со знаком: положительное внутри, отрицательное снаружи. | Неровная форма и нестабильное положение границы. |
| Расстояние до фона | Расстояние до фона внутри объекта; снаружи — ноль. | Различение центра и края широких областей. |
| Толщина | Локальный диаметр, восстановленный от медиальной оси внутри объекта. | Неравномерная ширина проводников, слишком тонкие или толстые участки. |
| Вершины | Точки вершин, найденные на упрощённых контурах растровой маски. | Геометрия полигонов, локальные изломы. Это не исходные CAD-вершины. |
| Углы | Плавные тепловые пятна около найденных вершин. | Углы важны, но точность до одного пикселя в разметке ненадёжна. |
| Концы | Концевые точки скелета. | Потерянные окончания дорожек или лишние обрывы. |
| Развилки | Точки ветвления скелета по трём типам соединения: T, X и Y. | Ошибочные соединения и потеря узлов сети. |
| Ориентация | Локальное направление оси, распространённое по области объекта. | Нестабильное направление вытянутых структур. |
| Касательная | Локальное направление вдоль скелета. | Направление тонких линий и прохождение изгибов. |
| Кривизна | Изменение направления вдоль трассируемых участков скелета. | Искажение плавных изгибов; чувствительна к ступенькам растровой разметки. |
| Связность | Две карты: скелет объекта и скелет фона. Вместе они описывают соединения и зазоры между объектами. | Связность дорожек, окончания и развилки. Это не проверка всей схемы на электрическую корректность. |

Ориентация и касательная описывают **ось без стрелки**: разворот направления на 180° эквивалентен.
Они не предсказывают направление тока. Ориентация и толщина оцениваются внутри объекта;
касательная и кривизна — на скелете. Остальной фон не должен определять их ошибку.

Несколько целей могут описывать почти одну проблему. Не включайте сразу границы, SDF, расстояние и толщину
«на всякий случай»: сначала выясните, какая из них помогает именно вашим данным.

## 3. Порядок подбора

1. **Проверьте данные.** Изображение и маска должны совпадать по координатам; тонкие связи и разрывы должны быть размечены осознанно.
2. **Сохраните базовый результат:** обучение только маски, фиксированные выборка, разбиение, размер патча и бюджет обучения.
3. **Выберите главную ошибку:** край → границы или SDF; разрывы тонких линий → скелет; ширина → толщина;
   окончания/узлы → соответствующая геометрическая цель. Это начальный эксперимент, не универсальный рецепт.
4. **Добавьте одну цель.** Начните с текущих значений генератора и статического баланса. Запишите изменённые параметры.
5. **Сравните на тех же отложенных кадрах.** Посмотрите не только среднюю IoU/Dice, но и проблемные места:
   разрывы, ложные мостики, потерянные концы, смещение краёв. Для тонких структур полезны clDice и граничные метрики, если они включены.
6. **Оставьте цель только при полезном результате.** Затем добавьте вторую, если осталась другая конкретная ошибка.
7. **Подберите относительные веса и параметры карт по одному изменению.** Для окончательного решения повторите опыт
   с несколькими начальными состояниями обучения: небольшая разница одного запуска может быть случайной.

Если результат хуже, сначала вернитесь к базовому запуску и проверьте разметку и масштаб карты.
Увеличение веса не исправляет неверную эталонную геометрию.

## 4. Как понимать веса

### Статический баланс

Числа у включённых дополнительных целей задают **отношение между ними**. Перед использованием они нормируются:
сумма действующих коэффициентов дополнительных целей становится равной 1.

* «Граница» 1 и «Скелет» 1 → по 0,5.
* «Граница» 3 и «Скелет» 1 → 0,75 и 0,25.
* «Граница» 0,3 и «Скелет» 0,1 дают тот же баланс, что 3 и 1.
* Для единственной включённой цели любое положительное число после нормировки даёт коэффициент 1.
* Если **все** числа у включённых целей равны нулю, используется равномерный баланс. Это не отключение задач.
* При смешанных нулевых и положительных значениях нулевая цель не вносит статическую ошибку,
  но её карта и выход всё ещё существуют. Чтобы убрать задачу и связанные вычисления, снимите её флажок.

Это не проценты от всей ошибки обучения. Основная ошибка маски, дополнительный SDF-член и ошибка уверенности
обрабатываются отдельно. BCE, Dice, clDice и другие функции на вкладке **«Обучение»** — тоже отдельный выбор:
включить скелетную цель и включить clDice для маски — разные действия.

Само число 0,5 не гарантирует одинаковое влияние двух задач: величина ошибки и градиентов у разных карт различается.
Сравнивайте качество маски, а не только размер суммарной ошибки. После смены состава задач суммарные потери
других запусков уже могут быть несопоставимы.

### Автоматический баланс по неопределённости

В этом режиме сеть обучает коэффициенты задач. Поля ручного веса недоступны, их значения сохраняются для статического режима. **Ручные числа дополнительных целей не управляют их вкладом**,
в том числе ручной ноль не выключает выбранную цель. Состав задач задаётся флажками.
Параметр минимального веса маски ограничивает снизу её обучаемый коэффициент;
он не задаёт гарантированную долю маски в процентах.

Используйте автоматический баланс как отдельный сравнимый эксперимент после понятного статического базового запуска.
Он не гарантирует лучший результат и не заменяет проверку разметки. В автоматический баланс могут входить также
уверенность и дополнительный SDF-член, если соответствующие задачи включены.

## 5. Дополнительные параметры

До обучения выбранные карты вычисляются по разметке целого подготовленного кадра. Нарезчик выбирает одну и ту же область изображения, маски и карт. Например, проводник, пересекающий границу фрагмента, сохраняет направление и продолжается за этой границей. Расстояния и толщины задаются в пикселях подготовленного кадра.

| Параметр | Что меняет и как проверять |
|---|---|
| Ядро карты границ | Нечётный размер прямоугольного ядра для разности расширенной и суженной маски. Большее ядро даёт более широкую полосу; на мелких деталях полосы могут сливаться. Размер 1 даёт пустую полосу, поэтому не подходит для обучения границ. |
| Итерации thinning | Только построение скелетной цели. 0 использует алгоритм Zhang до готового скелета; положительное число ограничивает число итераций thinning. Малое ограничение может оставить толстые участки. Это не число эпох и не параметр clDice. |
| Ограничение расстояния SDF | Расстояния обрезаются по модулю и делятся на это число. Меньше значение — быстрее насыщение вдали от края; больше — более широкий диапазон расстояний. |
| Ограничение distance transform | Так же обрезает и нормирует положительное расстояние внутри объекта. Слишком малое значение делает разные широкие области одинаковыми по значению. |
| Максимальная локальная толщина | Обрезает и нормирует карту диаметров. Сопоставляйте со шириной объектов после подготовки изображения. |
| Игнорируемая граница кадра | Исключает из оценки основных дополнительных целей полосу вдоль внешней границы полного кадра. Внутренние границы нарезки сохраняют значения карты. |
| Итерации thinning для clDice | Число шагов мягкого скелетирования внутри функции потерь clDice, если она выбрана. Большее число увеличивает вычисления; не меняет отдельную скелетную карту. Слишком мало шагов на толстых объектах может дать пустой мягкий скелет и обманчиво малую ошибку. |
| Вес SDF boundary loss | Дополнительный член ошибки основной маски по SDF. Требует включённой цели SDF. Ноль выключает этот член; в статическом режиме положительное число умножает его ошибку. Это не вес SDF-головы. При автоматическом балансе положительное число только включает член, а его коэффициент обучается: величина ручного числа не используется. |
| Сигма тепловой карты углов | Ширина гауссовых пятен около вершин; после сглаживания максимум нормируется. Больше — более мягкая локализация и возможное слияние соседних углов. |
| Минимальная степень развилки | Порог числа соседних пикселей скелета в окрестности 3×3 (от 3 до 8). Это не точное число смысловых ветвей. Повышение порога может удалить реальные развилки. |
| Радиус оценки ориентации | Окрестность локальной оценки оси для ориентации и касательной; также размер локального анализа пути для кривизны. Больший радиус сглаживает шум, но смешивает близкие ветви и мелкие изгибы. |
| Игнорируемая граница геометрии | Отдельная полоса исключения для геометрических целей; также подавляет найденные там вершины, углы, концы и развилки. Настраивается независимо от границы основных целей. |

Начальные значения: ядро границы 3 пикселя, скелетирование 0, ограничения расстояний 32 пикселя, толщина до 64 пикселей. Полосы исключения — 2 пикселя для основных целей и 3 для геометрии. Для углов начните с сигмы 1,5, для развилок — с 3 соседей, для направления — с радиуса 5 пикселей. Для clDice исходное число итераций 10. Дополнительный член SDF изначально выключен (вес 0). Начальный вес каждой включённой цели и ошибки уверенности — 0,1.

Меняйте по одному параметру. Например, прежде чем повышать вес углов, проверьте, соответствуют ли найденные
растровые вершины реальным углам объекта. Ограничения расстояний и толщины меняют и форму числовой цели, и масштаб её ошибки.

## 6. Обучение уверенности

**«Обучать голову уверенности»** включает обучение уже имеющегося выхода модели, который оценивает локальную надёжность маски.
Для пикселя обучающая цель равна **1 − |p − y|**, где p — вероятность основной маски, а y — эталон (0 или 1).
Эта цель отделена от обратного распространения через p: ошибка уверенности не изменяет цель через саму вероятность маски.

В статическом режиме **вес confidence loss** умножает отдельную ошибку уверенности;
это число не участвует в нормировке весов геометрических целей. В автоматическом балансе её коэффициент обучается
вместе с другими включёнными задачами. Для исключения обучения уверенности выключите сам переключатель.

Уверенность не равна вероятности класса и не является гарантией правильности. Сеть может быть уверена на незнакомых данных,
особенно если обучающие маски содержат систематическую ошибку. Проверяйте, соответствуют ли низкие значения
реальным ошибкам на независимых кадрах; при наличии используйте метрики калибровки.

Эта настройка **не включает MC Dropout, многократные преобразования TTA или сохранение карт при распознавании**.
Метод оценки и экспорт выбираются отдельно на этапе «Распознавание». Для применения обученной головы нужен файл модели,
в котором эта голова действительно есть и обучена; включение метода на этапе распознавания не обучает её задним числом.

## 7. Проверка результата и ошибки

* **Нет улучшения при умножении всех весов на 10?** В статическом режиме отношения не изменились: нормировка убрала общий множитель.
* **Все веса обнулены, а обучение целей осталось?** Это равномерный запасной баланс. Выключайте ненужные флажки.
* **Ручной вес не влияет?** Проверьте, не выбран ли автоматический баланс.
* **IoU лучше, но дорожки рвутся?** Проверяйте связность и тонкие области отдельно; средняя площадь может скрывать критическую ошибку.
* **Углов слишком много?** Растровые ступеньки, шум и неточная разметка могут создавать ложную геометрию.
* **Новые цели не работают с файлом модели?** Проверьте поддержку архитектуры и совместимость сохранённых выходов.
* **Сравнение нечестное?** Разные выборки, масштаб, бюджет или разбиение не позволяют приписать разницу одной цели.

Практический критерий выбора — повторяемое улучшение нужных свойств **основной маски** на независимых данных
при приемлемых затратах памяти и времени. Сохраните конфигурацию удачного опыта вместе с результатом.
""",
    'en': """
# Predictions: choosing targets and training settings

## 1. What this tab changes

**The mask remains the primary segmentation result.** Auxiliary tasks teach the same network to represent boundaries,
centre lines, distances and geometry. Each enabled target adds an output head and a training loss.
Reference maps are generated automatically from your binary masks; separate corner or skeleton annotations are unnecessary.

An auxiliary target directs learning; it does not guarantee an improvement. Annotation errors also enter the derived maps.
Extra outputs cost computation and memory. Ordinary recognition still uses the primary mask: enabling a training target
does not automatically export its map.

FrameUnet, UNetWithContextBranch and quasi_dual_scale_unet support auxiliary outputs. Read the message above the controls: mask-only architectures
cannot use these tasks. When resuming training, the output heads must be compatible with the selected model file;
saved checkboxes do not change that file's architecture by themselves.

## 2. Choosing targets

Start with a visible error in the predicted mask. Select one relevant target and test it on held-out frames.
These are **hypotheses to evaluate**, not guaranteed remedies.

| Target | What is predicted | When to investigate it |
|---|---|---|
| Boundary | A band around the contour, derived from mask dilation minus erosion. | Inaccurate edges or merged nearby objects; check annotation edges first. |
| Skeleton | A thin centre line. | Broken long conductors and lost thin connections. |
| Signed distance (SDF) | Distance to the edge: positive inside and negative outside. | Irregular shape and unstable edge placement. |
| Distance transform | Distance to background inside the object, zero outside. | Distinguishing centres from edges of wide regions. |
| Thickness | Local diameter propagated from the medial axis inside the object. | Uneven conductor width or overly thin/thick sections. |
| Vertex | Vertices detected on simplified contours of the raster mask. | Polygon geometry and local bends. These are not original CAD vertices. |
| Corner | Smooth heatmap spots around detected vertices. | Important corners with uncertain single-pixel localisation. |
| Endpoint | Skeleton endings. | Lost conductor ends and unwanted breaks. |
| Junction | Skeleton branch points in three channels for T, X and Y junctions. | Wrong connections and missing network nodes. |
| Orientation | A local axial direction spread across the object region. | Unstable direction of elongated structures. |
| Tangent | Local direction along the skeleton. | Thin-line direction and bends. |
| Curvature | Direction change along traced skeleton paths. | Distorted smooth bends; sensitive to stair-stepping in raster labels. |
| Topology | Two maps: the foreground skeleton and the background skeleton. Together they describe connections and gaps. | Connectivity, endings and junctions. It does not verify electrical correctness of an entire circuit. |

Orientation and tangent encode an **axis without an arrow**: a 180-degree reversal is equivalent.
They do not predict current flow. Orientation and thickness are evaluated inside objects; tangent and curvature
on the skeleton. The remaining background should not dominate these losses.

Several targets can address the same issue. Do not enable boundary, SDF, distance and thickness just in case:
first find which one helps your data.

## 3. A selection procedure

1. **Check the data.** Images and masks must align; thin connections and breaks must be intentional annotations.
2. **Save a mask-only baseline** with a fixed dataset, split, patch size and training budget.
3. **Choose the main error:** edge placement → boundary or SDF; broken thin lines → skeleton; width → thickness;
   endings or nodes → the relevant geometry target. This is an initial experiment, not a universal recipe.
4. **Add one target.** Start with current map-generation defaults and static weighting. Record the change.
5. **Compare the same held-out frames.** Check IoU/Dice and the actual problem areas: breaks, false bridges,
   lost ends and displaced contours. clDice and boundary metrics can help with thin structures when enabled.
6. **Keep the target only if useful.** Then add another only for a remaining, different problem.
7. **Tune relative weights and map parameters one change at a time.** Repeat promising comparisons with several
   training initialisations; a small difference from one run can be random.

If results worsen, revisit the baseline, labels and map scale first. Increasing a weight cannot repair an incorrect target map.

## 4. Understanding weights

### Static weighting

Numbers beside enabled auxiliary targets are **relative to each other**. They are normalised so the active auxiliary
coefficients sum to 1.

* Boundary 1 and skeleton 1 → 0.5 each.
* Boundary 3 and skeleton 1 → 0.75 and 0.25.
* Boundary 0.3 and skeleton 0.1 have the same balance as 3 and 1.
* With a single enabled target, any positive number becomes coefficient 1.
* If **all** enabled target weights are zero, a uniform balance is used. This does not disable the tasks.
* With mixed zero and positive values, a zero-weight target contributes no static auxiliary loss, but its map and head
  still exist. Uncheck the task to remove it and the associated work.

These are not percentages of the entire training loss. Primary mask loss, the extra SDF boundary term and confidence
loss are handled separately. BCE, Dice, clDice and other mask losses on **Training** are also a separate choice:
enabling the skeleton target and selecting clDice for the mask are different actions.

Equal coefficients do not ensure equal influence: loss and gradient magnitudes differ between target types.
Judge mask quality, not just the total loss value. After changing the task mix, total losses from different runs
may no longer be directly comparable.

### Learned uncertainty weighting

This mode learns task coefficients. **Manual auxiliary numbers do not control their contributions**, and a manual
zero does not disable an enabled task. Checkboxes determine the active tasks.
The minimum mask-loss weight is a lower bound on its learned coefficient, not a guaranteed percentage share.

Treat learned weighting as a separate controlled experiment after a clear static baseline.
It does not guarantee better results or replace checking annotations. Confidence and the extra SDF term may also
participate when those tasks are enabled.

## 5. Advanced parameters

Selected maps are computed from each prepared full-frame mask before training. The cutter takes the same window from the image, mask and maps. A wire crossing the edge of a patch retains its direction through that edge. Distances and thickness are measured in prepared frame pixels.

| Parameter | Meaning and what to check |
|---|---|
| Boundary kernel | Odd rectangular kernel size for dilated minus eroded mask. Larger values make a wider band and may merge nearby details. Size 1 creates an empty band and is unsuitable for boundary supervision. |
| Bounded thinning iterations | Skeleton target generation only. Zero uses Zhang skeletonisation; a positive value limits thinning iterations. A small limit may leave thick sections. This is neither an epoch count nor the clDice parameter. |
| SDF clipping distance | Clips signed distances and divides by the same value. Smaller values saturate sooner away from edges; larger values cover a wider distance range. |
| Distance clipping distance | Clips and normalises positive distance inside the object. Too small a value makes differently sized wide regions look numerically similar. |
| Maximum local thickness | Clips and normalises local diameters. Compare it with object width after image preparation. |
| Ignored frame border | Excludes a band around the outer frame boundary from basic auxiliary losses. Interior patch edges retain the original frame values. |
| clDice thinning iterations | Soft-skeletonisation steps inside clDice when that loss is selected. More steps cost computation; they do not change the separate skeleton target. Too few steps on thick objects can yield an empty soft skeleton and a misleadingly small loss. |
| SDF boundary-loss weight | Extra primary-mask loss using SDF. Requires the SDF target. Zero disables the term; in static mode a positive value multiplies its loss. It is not the SDF-head weight. With learned weighting a positive value only enables the term: its magnitude is ignored and the coefficient is learned. |
| Corner heatmap sigma | Gaussian spot width around vertices, with peak normalisation after smoothing. Larger values soften localisation and may merge nearby corners. |
| Minimum junction degree | Threshold on neighbouring skeleton pixels in a 3×3 neighbourhood (3–8). It is not an exact count of conceptual branches. Raising it may remove real junctions. |
| Orientation radius | Local axial estimation neighbourhood for orientation/tangent, also used for curvature path analysis. Larger values smooth noise but can mix nearby branches or small bends. |
| Ignored geometry border | Separate exclusion band for geometry targets; also suppresses detected vertices, corners, endpoints and junctions there. Independent of the basic-target border. |

Initial values: boundary kernel 3 pixels, skeleton iterations 0, both distance limits 32 pixels, maximum thickness 64 pixels. Ignored borders are 2 pixels for basic targets and 3 for geometry. Start with corner sigma 1.5, junction degree 3 and orientation radius 5 pixels. The initial clDice iteration count is 10. Extra SDF loss starts at 0. Each enabled target and the confidence loss initially have a weight of 0.1.

Change one parameter at a time. Before increasing a corner weight, for example, check whether raster-derived vertices
represent real object corners. Distance and thickness limits change both the numeric target and the scale of its loss.

## 6. Confidence training

**Train confidence head** trains the model’s existing confidence output to estimate local mask reliability. For a pixel its training target is
**1 − |p − y|**, where p is the primary mask probability and y is the reference label (0 or 1).
The target is detached: confidence loss does not backpropagate through p when forming this target.

With static weighting, **confidence loss weight** multiplies this separate loss; it is not included in the geometry
weight normalisation. With learned weighting its coefficient is learned with the other enabled tasks.
To exclude confidence training, turn off its switch.

Confidence is not the class probability and is not a correctness guarantee. A network can be confident on unfamiliar
data, especially with systematic annotation errors. Check whether low confidence corresponds to actual errors on
independent frames; use calibration metrics when available.

This switch **does not enable MC Dropout, repeated TTA transformations or confidence-map saving during recognition**.
Choose inference methods and export separately on Recognition. Using a learned confidence head requires a model file
that actually contains a trained head; enabling an inference method does not train one retroactively.

## 7. Evaluating results and pitfalls

* **Multiplying every weight by 10 has no effect?** Static ratios are unchanged; normalisation removes the common factor.
* **All weights zero but tasks remain active?** The uniform fallback applies. Uncheck unwanted tasks.
* **Manual weights do nothing?** Check whether learned weighting is selected.
* **Better IoU but broken conductors?** Inspect connectivity and thin regions separately; an area average can hide critical mistakes.
* **Too many corners?** Raster steps, noise and inaccurate annotation can introduce spurious geometry.
* **New targets do not work with a model file?** Check architecture support and saved output compatibility.
* **An unfair comparison?** Different data, scale, budget or split prevent attributing a change to one target.

Choose settings that repeatably improve the required properties of the **primary mask** on independent data,
at acceptable memory and time costs. Save the successful configuration with its result.
""",
}
