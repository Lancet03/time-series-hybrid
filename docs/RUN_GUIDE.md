# Запуск time-series-hybrid

Проект устанавливается и тестируется самостоятельно, без соседних репозиториев.
Карта моделей находится в [README](../README.md). Ниже команды PowerShell из каталога проекта.

## Установка

### CPU и ноутбуки

Для нового окружения выполните следующие команды. В уже настроенном проекте пропустите создание `.venv`.

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -e ".[dev,notebooks,plots]"
.\.venv\Scripts\python.exe -c "import torch, statsmodels, tshybrid; print(torch.__version__, torch.cuda.is_available())"
```

Базовой установки `.[dev]` хватает для CLI, Ridge и тестов. Для интерактивного анализа нужны `notebooks`, для графиков скрипта `synthetic_study.py` нужны `plots`. При `device: auto` runner выбирает CUDA при её доступности. Чтобы закрепить CPU на машине с GPU, задайте `device: cpu` в копии YAML рядом с оригиналом.

### Chronos-2 и TimesFM 3 на GPU

[Конфигурации ETTm1](FOUNDATION_MODELS.md) используют `cuda:0`. Для них нужны совместимая GPU-сборка PyTorch и дополнительные зависимости из [pyproject.toml](../pyproject.toml).

```powershell
uv pip install --python .venv/Scripts/python.exe -e ".[chronos,timesfm,plots,network,dev]"
```

В [октябрьском эксперименте](PERFORMANCE.md) на RTX 5070 использовали следующую сборку. Выполняйте установку только на совместимой машине с CUDA.

```powershell
uv pip install --python .venv/Scripts/python.exe --reinstall-package torch "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### Исторический benchmark и Moirai

[Список версий основного окружения](../requirements-core.lock.txt) фиксирует пакет `timesfm==2.0.2` для старого адаптера TimesFM 2.5. Для TimesFM 3 требуется `timesfm==3.0.2`. Чтобы сохранить современное окружение, создайте отдельное `.venv-benchmark`. Для Moirai нужен отдельный Python с ограничением Uni2TS `torch<2.5`.

```powershell
uv venv .venv-benchmark --python 3.12
uv pip install --python .venv-benchmark/Scripts/python.exe -r requirements-core.lock.txt
uv pip install --python .venv-benchmark/Scripts/python.exe --no-deps -e .
uv venv .venv-moirai --python 3.12
uv pip install --python .venv-moirai/Scripts/python.exe -r requirements-moirai.lock.txt
uv pip install --python .venv-moirai/Scripts/python.exe --no-deps -e .
```

### Параллелизм

У ARIMA параметр `params.workers` задаёт число независимых CPU-процессов:
в `benchmark.yaml` установлено 4. При `workers: 1` используется последовательный
режим. `threads` управляет потоками PyTorch, а не количеством подгонок ARIMA.
Повторяющиеся предупреждения подгонки записываются в `metadata.warning_counts`
файла `model.json`, а не печатаются для каждого окна. Счётчик несходимости сохранён.
Подробные замеры: [PERFORMANCE.md](PERFORMANCE.md).

## Подготовка данных

### Реальные ряды

Полный benchmark ожидает `data/ETTm1.npy`, `data/weather.npy`, `data/electricity.npy`.
Их можно положить туда вручную или скопировать из своей папки:

```powershell
.\.venv\Scripts\python.exe -m tshybrid prepare-data --source C:\datasets\mvts
```

NPY должен содержать матрицу `[time, channels]`. При копировании сохраняются
исходный путь и SHA256; другой существующий файл не перезаписывается.
Никакой фиксированной структуры внешнего репозитория не требуется.

Для загрузки официальных ETT:

```powershell
.\.venv\Scripts\python.exe -m tshybrid prepare-data --datasets ETTm1 ETTm2 --destination data
```

Команда создаёт CSV. В копии конфига замените пути на `../data/ETTm1.csv` и,
если нужен ETTm2, добавьте его спецификацию. Weather и Electricity автоматически
не скачиваются. Wide CSV может содержать колонку `date`; timestamps должны быть
равномерными, уникальными и возрастающими. NaN/Inf отклоняются.

```powershell
.\.venv\Scripts\python.exe -m tshybrid inspect configs/benchmark.yaml
```

### Синтетические ряды

```powershell
.\.venv\Scripts\python.exe -m tshybrid inspect configs/synthetic.yaml
.\.venv\Scripts\python.exe -m tshybrid generate configs/synthetic.yaml --output outputs/synthetic-inputs
```

Выгрузка необязательна. При повторном экспорте укажите новый каталог. [Описание генератора и факторов](SYNTHETIC.md).

### Веса фундаментальных моделей

В `configs/model-lock.json` закреплены ревизии Chronos-Bolt tiny,
TimesFM 2.5 200M и Moirai 1.1 small. Кэш: `.cache/huggingface/`.

```powershell
.\.venv-benchmark\Scripts\python.exe -m tshybrid prefetch configs/benchmark.yaml
```

При необходимости системного хранилища сертификатов:

```powershell
.\.venv-benchmark\Scripts\python.exe -m tshybrid --system-certs prefetch configs/benchmark.yaml
```

Ревизии обновляются только явной командой `lock-models configs/benchmark.yaml`.

## Запуск экспериментов

### Остатки на CPU

```powershell
.\.venv\Scripts\python.exe scripts/cpu_residuals.py
```

Скрипт генерирует свои сценарии и обновляет файлы в `outputs/cpu-residuals/` и две таблицы в [reports/cpu_residuals](../reports/cpu_residuals/). Сохраните копии, если нужны результаты с другими настройками. [Методика и ограничения](../reports/cpu_residuals/REPORT.md).

### Синтетика через CLI

```powershell
.\.venv\Scripts\python.exe -m tshybrid run configs/synthetic.yaml --datasets sine_noise --models seasonal_naive dlinear
```

[Полный запуск](SYNTHETIC.md) включает 180 задач и требует библиотек и весов FM.

### Chronos-2 и TimesFM 3

Для [короткой проверки на GPU](FOUNDATION_MODELS.md) подготовлены две конфигурации. Первая запускает прямые FM, вторая добавляет ARIMA и гибрид. Для полных экспериментов используйте соответствующие имена без `_smoke`.

```powershell
.\.venv\Scripts\python.exe -m tshybrid run configs/foundation_latest_ettm1_smoke.yaml
.\.venv\Scripts\python.exe -m tshybrid run configs/foundation_latest_hybrid_ettm1_smoke.yaml
```

### Полный benchmark

```powershell
.\.venv-benchmark\Scripts\python.exe -m tshybrid run configs/benchmark.yaml --models ar arima dlinear tsmixer moderntcn patchtst itransformer chronos timesfm arima_chronos arima_timesfm
.\.venv-moirai\Scripts\python.exe -m tshybrid run configs/benchmark.yaml --models moirai arima_moirai
```

Зависимости выбранных гибридов подключаются автоматически. У Moirai-гибрида
собственная ARIMA-база `arima_moirai_base` в том же окружении, чтобы можно было
объединить результаты без дублирования ID основной ARIMA.

Отдельная модель и датасет:

```powershell
.\.venv\Scripts\python.exe -m tshybrid run configs/benchmark.yaml --models dlinear --datasets ETTm1
```

Для одновременного запуска отдельных моделей см. [параллельные запуски](PARALLEL_RUNS.md). Время выполнения при конкуренции за GPU нельзя напрямую сопоставлять с последовательным запуском.

### Воспроизведение HN-MVTS

```powershell
.\.venv\Scripts\python.exe -m tshybrid run configs/reproduce_ettm1_h48.yaml
```

[Исправленный контроль DLinear](../reports/reproduction_corrected/README.md) описывает границы окон. Сохранены полные конфиги `hn_models.yaml`, `hn_mvts_code.yaml` и
`reproduce_ettm1_h48.yaml`. Они используют только собственные файлы проекта.
Пути разрешаются относительно каталога конечного YAML. `extends` объединяет
словари, списки заменяются целиком. Для своих экспериментов можно создавать
копии конфигов в той же папке.

## Ноутбуки и диагностика окружения

```powershell
.\.venv\Scripts\python.exe -m jupyterlab notebooks/03_synthetic.ipynb
```

[Порядок работы и выбор запуска](../notebooks/README.md). При ошибке импорта `statsmodels` сравните `sys.executable` в ядре с путём ниже.

```powershell
.\.venv\Scripts\python.exe -c "import sys, statsmodels, tshybrid.exploration; print(sys.executable, statsmodels.__version__)"
```

Выберите ядро проекта и перезапустите его. В `02_ettm1_analysis.ipynb` пропустите ячейку `!pip install statsmodels`. Сохранённая ошибка относится к предыдущему окружению. Для исследовательского анализа оставьте `INCLUDE_TEST = False`.

## Артефакты

Runner печатает каталог запуска. Для benchmark это `outputs/<run-id>/`, для синтетики — `outputs/synthetic/<run-id>/`. Внутри сохраняются следующие файлы.

- `report.html`, `metrics.csv`, `aggregate.csv` — метрики и агрегация по seed;
- `manifest.json`, `resolved.yaml`, `source.zip` — конфиг, код и окружение;
- `selection.json` — оценки validation-кандидатов;
- `failures.json` — ошибки; полностью успешный запуск содержит `[]`;
- `<task>/predictions.parquet` — targets, прогнозы, ошибки и составляющие гибрида;
- `<task>/origins.npz`, `by_lead.csv` — точные окна и метрики по шагам;
- `<task>/best.pt`, `training-*.csv` — лучшая validation-модель и история обучения.

Неполный запуск возвращает exit code 1. Наличие HTML само по себе не означает успех.

## Прогресс во время работы

При запуске печатаются выбранное устройство, число задач, запланированное число
нейронных эпох и путь `progress.json`. При ограничении обеих команд полного benchmark параметром `--datasets ETTm1` основное окружение получает 62 задачи. Из них 50 обучений сетей (1250 эпох), 8 запусков AR, ARIMA и двух FM, ещё 4 запуска гибридов. В окружении Moirai выполняются 6 задач для двух горизонтов с отдельной базой, прямой моделью и гибридом.

Между эпохами
отображается прогресс train/validation батчей. Для ARIMA и FM — число обработанных
окон, процент и ETA текущего validation/test этапа. Обновления идут примерно
раз в 10 секунд и обязательно при завершении этапа. Сам один батч может занять
дольше этого интервала. ETA уточняется по текущей скорости, это не обещание срока.

`training-<candidate>.csv` дописывается после каждой эпохи. Колонка `epoch`
начинается с нуля; в консоли и `progress.json` номера эпох начинаются с единицы.
Файл `progress.json` содержит текущую задачу/кандидата, текущую эпоху, общий счётчик
`completed_epochs` / `total_epochs`, выполненные задачи, состояние и время работы.
Посмотреть его из другого терминала:

```powershell
Get-Content .\outputs\<run-id>\progress.json -Raw
```

ETA относится к указанному этапу или текущему обучению, а не ко всем оставшимся
моделям. Начальная оценка полного ETTm1 приведена в [PERFORMANCE.md](PERFORMANCE.md).

```powershell
.\.venv\Scripts\python.exe -m tshybrid report outputs/<run-id>
.\.venv\Scripts\python.exe -m tshybrid combine outputs/<core-id> outputs/<moirai-id> --output outputs/combined
```

Для `combine` нужен новый каталог. Проверяются данные, каналы, splits, сезонность,
точные origins и отсутствие дублей model/seed. `report` пересоздаёт обычный HTML
и производные таблицы в каталоге запуска. Расширенный исследовательский отчёт
гибридов и сравнение с внешними эталонами удалены.

## Проверки

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check src tests
```

Тесты используют локальные модели и синтетические данные; исходники преподавателя
и сторонние checkpoints для них не нужны. Проверяются обучение всех пяти сетей,
checkpoint, причинность остатков, составляющие гибрида, метрики, CLI и совместимость
объединяемых запусков. Исторические отчёты не являются инструкциями для текущего CLI.
