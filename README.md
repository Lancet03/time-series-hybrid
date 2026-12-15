# Гибридное прогнозирование временных рядов

Можно ли по истории ряда определить, когда стоит добавить к статистическому прогнозу поправку фундаментальной модели (FM)? Для каждого гибрида сравниваем три прогноза на одних окнах — статистическую базу, прямую модель и базу с поправкой.

[План исследования](RESEARCH_PLAN.md) · [Журнал экспериментов](reports/README.md) · [Руководство по запуску](docs/RUN_GUIDE.md)

## Что уже известно

- На [ETTm1](RESEARCH_PLAN.md#отправные-результаты-на-ettm1) ARIMA + Chronos-2 снизил MSE относительно ARIMA на 5.89% при H=48 и на 5.20% при H=96. Прямые Chronos-2 и TimesFM 3 были точнее.
- На [синтетических рядах](reports/synthetic_study/REPORT.md) гибрид с FM выиграл у обеих компонент в 11 из 80 сравнений.
- В [CPU-пилоте](reports/cpu_residuals/REPORT.md) на синусоиде с амплитудой 3 и шумом σ=1 поправка Ridge снизила MSE ARIMA на 22.6% при H=96. Прямая Ridge осталась точнее. Следующий вопрос — как меняется выигрыш при разной длине истории и способе подгонки базы.

## Быстрый старт на CPU

PowerShell из корня `time-series-hybrid`. Первые две команды нужны при создании нового окружения. Для этого примера достаточно генератора проекта и двух локальных моделей.

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
.\.venv\Scripts\python.exe -m tshybrid inspect configs/synthetic.yaml
.\.venv\Scripts\python.exe -m tshybrid run configs/synthetic.yaml --datasets sine_noise --models seasonal_naive dlinear
```

Путь к `report.html` появится в терминале. Для исследования ошибок с Ridge см. [отдельный CPU-эксперимент](docs/SYNTHETIC.md#исследование-остатков-на-cpu).

## Модели

| Модель | Файл | Реализация |
|---|---|---|
| AR | [ar.py](src/tshybrid/models/ar.py) | NumPy-регрессия |
| ARIMA | [arima.py](src/tshybrid/models/arima.py) | statsmodels |
| Seasonal Naive | [seasonal_naive.py](src/tshybrid/models/seasonal_naive.py) | Повтор последнего периода и сезонные разности |
| DLinear | [dlinear.py](src/tshybrid/models/dlinear.py) | Перенесённая нейронная сеть |
| TSMixer | [tsmixer.py](src/tshybrid/models/tsmixer.py) | Перенесённая нейронная сеть |
| ModernTCN | [moderntcn.py](src/tshybrid/models/moderntcn.py) | Перенесённая нейронная сеть |
| PatchTST | [patchtst.py](src/tshybrid/models/patchtst.py) | Перенесённая нейронная сеть |
| iTransformer | [itransformer.py](src/tshybrid/models/itransformer.py) | Перенесённая нейронная сеть |
| TimesFM 2.5 | [timesfm.py](src/tshybrid/models/timesfm.py) | Официальный timesfm API |
| Chronos-Bolt | [chronos.py](src/tshybrid/models/chronos.py) | Официальный chronos-forecasting API |
| Moirai | [moirai.py](src/tshybrid/models/moirai.py) | Официальный Uni2TS API |
| Chronos-2 | [chronos2.py](src/tshybrid/models/chronos2.py) | Поканальный прогноз, медиана |
| TimesFM 3 | [timesfm3.py](src/tshybrid/models/timesfm3.py) | Поканальный прогноз, медиана |
| Ridge | [cpu_residuals.py](scripts/cpu_residuals.py) | Отдельный скрипт для прямого прогноза и многошаговой коррекции |

[Гибриды](docs/HYBRID_MODELS.md) используют ошибки ARIMA или сезонные разности. Пять нейронных сетей запускаются в варианте Base. Их исходники включены в проект, происхождение и лицензии указаны в [THIRD_PARTY.md](THIRD_PARTY.md). Установка соседнего HN-MVTS не требуется.

## Где что искать

| Путь | Назначение |
|---|---|
| [src/tshybrid](src/tshybrid/) и [tests](tests/) | [Архитектура](docs/ARCHITECTURE.md), модели, CLI и проверки |
| [configs](configs/) | [Общий benchmark](configs/benchmark.yaml), [синтетика](configs/synthetic.yaml), [прямые FM](configs/foundation_latest_ettm1.yaml), [FM и гибрид](configs/foundation_latest_hybrid_ettm1.yaml) |
| [scripts](scripts/) и [notebooks](notebooks/README.md) | Исследование данных, графики и расчёт сводок |
| [reports](reports/README.md) | Сохранённые результаты и архив |
| `data/` и `outputs/` | Локальные данные и полные результаты запусков |

[Протокол сравнения](docs/PROTOCOL.md) · [Фундаментальные модели](docs/FOUNDATION_MODELS.md) · [Измерения производительности](docs/PERFORMANCE.md) · [Параллельные запуски](docs/PARALLEL_RUNS.md)
