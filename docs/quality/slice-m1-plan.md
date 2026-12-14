# План: вертикальный срез конвейера на слое M1 (project 7dfd5f7c)

- [x] Векторизация M1: job 238ad71c succeeded, 4422 vector versions в CIF rep b4f7c273
- [x] Выдача работ (vector_review) на 4 кадра → order db19c8e0 issued, batch 6bded756
- [x] Приёмка: preflight→commit возврата→accept ⇒ batch `completed`. Находка: возврат без правок принимается со `candidate_version_ids: []`.
- [ ] (опц.) проверить статус «Проверено» в матрице для 4 кадров
- [x] Дефект: headless `frames.dataset.prepare.v1` нельзя было поставить на выбранные ПК (два противоречивых «разрешителя»: `PLUGIN_OPERATIONS["contour"]` и `compute_batch_size`). Исправлено + регрессионные тесты; сервер и contour-демон перезапущены из теневой копии worktree.
- [x] Подготовка выборки (frames.dataset.prepare.v1): job c50d1780 succeeded headless → dataset.zip `f5175003` (8 МБ, 4 пары изображение+CIF)
- [x] Обучение (dataset.model.train.v1) 1 эпоха: job 52b51648 succeeded → модель `S 660k_shift_128_epoch1.pth` `60d855bc` (2.68 МБ, вход = выборка)
- [x] Распознавание (frames.binary-segment.v2): job c6130ad9 succeeded → 4 PNG-бинарные маски в rep `d086d53c` (purpose binary)
- [x] Журнал кампании: V7/V8 и итог; changes/запись; release check OK; graphify update
