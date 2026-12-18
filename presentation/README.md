# Презентация TSFlow

- **TSFlow.pptx / TSFlow.pdf** — 12 основных слайдов, рассказ на 9 минут 30 секунд.
- **TSFlow_appendix.pptx / TSFlow_appendix.pdf** — 16 резервных слайдов для вопросов.
- **talk_plan.md** — тайминг и тезисы выступления.
- **speaker_notes.md / appendix_notes.md** — подробные пояснения, также встроенные в PPTX.
- **build_deck.py** — общий источник слайдов, формул и графиков.
- **snapshot.json** — дата сборки и использованные результаты.

Основной рассказ: задача → flow matching → GP prior → архитектура → моя
поправка → протокол → траектории → test → выводы. В резерв вынесены CRPS9,
условный GP, подробности бейзлайнов, результаты статьи и технические настройки.
Пропуски в test-таблице не заполняются smoke-результатами.

Готовые PDF и PPTX доступны сразу. Для полной пересборки нужны локальные данные
и артефакты из `runs/comparison/`, не включённые в Git из-за размера.

## Пересборка после обучения

Создать отдельное окружение, не меняя окружение работающих моделей:

```bash
uv venv presentation/.venv --python 3.11
uv pip install --python presentation/.venv/bin/python -r presentation/requirements.txt
presentation/.venv/bin/python presentation/build_deck.py
```

Скрипт читает готовые JSON/NPZ, не вызывает обучение и перезаписывает только файлы
в этой папке. Для шрифтов используются Arial и Arial Bold из macOS. На другой
системе нужно указать пути к TTF в `FONT` и `BOLD` в начале скрипта.

Текущая сборка выполнена через временные зависимости `/tmp/tsflow-slide-deps`:

```bash
PYTHONPATH=/tmp/tsflow-slide-deps .venv/bin/python presentation/build_deck.py
```

Основной источник: https://arxiv.org/abs/2410.03024.
Авторская реализация зафиксирована на commit `ff893176a41a1037f63efae674aab71480eee7d0`.
