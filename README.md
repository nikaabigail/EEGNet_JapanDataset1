# EEGNet — воспроизведение JapanEEG / Sato 2024

[![License](https://img.shields.io/badge/License-CC0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.14-yellow)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-red)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Data-OpenNeuro%20ds007591-green)](https://openneuro.org/datasets/ds007591)

Полная воспроизводимая реализация **декодирования речи из 128-канального ЭЭГ** на наборе данных
Araya Inc. (статья Sato et al., 2024 — bioRxiv 2024.05.09.591996). Модель: компактная свёрточная
сеть **EEGNet**. Задача: 5-классовая классификация цветовых слов (`green / magenta / orange / violet / yellow`)
по сигналу ЭЭГ во время произнесения слова вслух (overt), шёпотом (minimally overt) или мысленно (covert).

> **Этот репозиторий — наш форк-реплика** оригинального публичного кода
> [arayabrain/uhd-gmail-public](https://github.com/arayabrain/uhd-gmail-public).
> Здесь собран весь end-to-end пайплайн обучения и оценки, добавлены 5 наших скриптов автоматизации,
> подробная документация на русском и **обученные веса всех 100 моделей** (10 сессий × 10 CV-фолдов).

---

## Содержание

- [Что внутри](#что-внутри)
- [Главные результаты](#главные-результаты)
- [Структура репозитория](#структура-репозитория)
- [Быстрый старт](#быстрый-старт)
- [Полная установка](#полная-установка)
- [Воспроизведение пайплайна](#воспроизведение-пайплайна)
- [Документация](#документация)
- [Цитирование](#цитирование)

---

## Что внутри

| Категория | Что есть |
|---|---|
| **Код** | EEGNet (`uhd_eeg/models/CNN/EEGNet.py`), DatasetUHD с препроцессингом on-the-fly, NLMS-фильтр, тренер с Hydra+10-fold CV, ансамблевая инференция (7 методов) |
| **Скрипты автоматизации** | `scripts/01_train_all` → `05_aggregate_results.py` — полный пайплайн от обучения до агрегации результатов |
| **Конфиги** | Hydra YAML с гиперпараметрами для всех 10 сессий |
| **Веса** | 100 .pth файлов (10 сессий × 10 фолдов) в `weights/` — ~6 МБ |
| **Метрики** | offline/online accuracy и balanced accuracy, кривые train/val acc и loss за 1000 эпох, dict ансамблевых результатов |
| **Документация** | `docs/` — INSTALL, PIPELINE, ARCHITECTURE, RESULTS, TROUBLESHOOTING, CHANGES_FROM_UPSTREAM (полностью на русском) |
| **Готовые таблицы** | `results/per_session.csv`, `results/aggregated.csv` |

---

## Главные результаты

Сравнение нашего воспроизведения с целевыми числами из Sato 2024 Table 1
(EEGNet, агрегация per-subject первая, потом среднее по 3 испытуемым):

| Условие | Paper Table 1 | Наш offline plain acc | Наш offline balanced acc | Пик val acc на 1000 эпох |
|---|---:|---:|---:|---:|
| **Overt** | **94.6%** | 62.5% | 55.6% | 70.2% |
| **Minimally overt** | **94.9%** | 58.5% | 54.9% | 67.2% |
| **Covert** | **91.1%** | 41.3% | 33.4% | 53.3% |

**Разрыв ~30–55 п.п.** Подробный анализ причин — в [docs/RESULTS.md](docs/RESULTS.md) и [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md). Основные подозреваемые:

1. **Баг в `save_best`** — модель сохраняется по сломанной val_loss, а не по val_acc. Между сохранённым весом и пиком val_acc — разрыв ~10 п.п. Фикс описан в [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).
2. **Расхождение препроцессинга** между обучением (`DatasetUHD.preproc`) и оценкой (`make_preproc_files.preproc`) — особенно состояние NLMS-фильтра.
3. **Возможные различия в данных/конфигурации** между public и internal версиями статьи.

---

## Структура репозитория

```
EEGNet_JapanDataset1/
├── README.md                ← этот файл
├── LICENSE                  ← CC0 (наследуется от upstream)
├── pyproject.toml           ← зависимости (uv/pip)
├── requirements.txt
├── setup.py
│
├── uhd_eeg/                 ← основной код
│   ├── models/CNN/EEGNet.py     ← модель (~12K параметров)
│   ├── models/RNN/RNN.py        ← LSTM (опционально, не используется)
│   ├── datasets/DatasetUHD.py   ← препроцессинг on-the-fly
│   ├── preprocess/              ← NLMS адаптивный фильтр
│   └── trainers/trainer.py      ← Hydra тренер 10-fold CV
│
├── configs/trainer/         ← YAML конфигурация (гиперпараметры)
│   ├── config_color_multirun.yaml
│   ├── config_color_combine.yaml
│   └── config_color_within_offline_split.yaml
│
├── scripts/                 ← наши 5 скриптов автоматизации
│   ├── 01_train_all.sh / .ps1   ← обучение всех 10 сессий
│   ├── 02_copy_weights.py       ← копирование hydra outputs → data/
│   ├── 03_make_pt_files.py      ← npy → pt тензоры (5-rep avg)
│   ├── 04_evaluate_eegnet_only.py   ← ансамблевая инференция
│   ├── 05_aggregate_results.py  ← агрегация по условиям
│   ├── _run_trainer.py          ← обёртка для Python 3.14 / argparse
│   └── preflight_check.py       ← диагностика окружения (8 этапов)
│
├── plot_figures/            ← скрипты построения графиков из статьи
│   ├── make_preproc_files.py    ← препроцессинг для оценки
│   ├── plot_accs.py             ← Table 1 / Fig S1
│   ├── evaluate_accs.py         ← полная оценка всех моделей
│   └── src/eval_accs.py         ← ядро ансамблевой оценки (1144 строк)
│
├── bids/                    ← скрипты BIDS-конвертации
│
├── weights/                 ← обученные модели (10 × 10 = 100 .pth)
│   └── subject{1,2,3}/<date>/config_color_backup_*_EEGNet/
│       ├── model_weight_config_color_N5_cv{0..9}.pth
│       ├── acc_{tr,val}_*.npy   ← кривые точности (10, 1000)
│       ├── loss_{tr,val}_*.npy
│       ├── offline_accs.npy / offline_balanced_accs.npy
│       ├── online_accs.npy / online_balanced_accs.npy
│       └── accs_dict.pkl / online_balanced_accs_dict.pkl
│
├── results/                 ← готовые сводки
│   ├── per_session.csv          ← результаты по 10 сессиям
│   └── aggregated.csv           ← агрегация по условиям + paper baseline
│
├── docs/                    ← подробная документация (RU)
│   ├── INSTALL.md               ← установка окружения шаг-за-шагом
│   ├── PIPELINE.md              ← пайплайн обработки данных
│   ├── ARCHITECTURE.md          ← архитектура EEGNet, гиперпараметры
│   ├── RESULTS.md               ← результаты, таблицы, графики
│   ├── TROUBLESHOOTING.md       ← найденные баги и обходы
│   └── CHANGES_FROM_UPSTREAM.md ← диф против arayabrain/uhd-gmail-public
│
└── tests/                   ← интеграционные тесты
```

---

## Быстрый старт

**Хотите просто посмотреть, что получилось?**

```bash
# Клонируем репо
git clone https://github.com/nikaabigail/EEGNet_JapanDataset1.git
cd EEGNet_JapanDataset1

# Открываем готовые результаты
cat results/aggregated.csv
cat results/per_session.csv

# Подробный анализ
open docs/RESULTS.md
```

**Хотите воспроизвести оценку на готовых весах (без долгого обучения)?**

```bash
# 1. Установить окружение (см. docs/INSTALL.md)
uv sync

# 2. Скачать данные с OpenNeuro (~5 ГБ)
deno install -Agf jsr:@openneuro/cli
openneuro download ds007591 data

# 3. Извлечь эпохи + препроцессинг (~30 минут на CPU)
uv run python bids/extract_from_bids.py
uv run python plot_figures/make_preproc_files.py

# 4. Скопировать веса из репо в ожидаемое место
cp -r weights/* data/

# 5. Сгенерировать .pt тензоры и запустить инференцию
uv run python scripts/03_make_pt_files.py
uv run python scripts/04_evaluate_eegnet_only.py
uv run python scripts/05_aggregate_results.py
```

Полная инструкция — [docs/PIPELINE.md](docs/PIPELINE.md).

---

## Полная установка

См. **[docs/INSTALL.md](docs/INSTALL.md)** — пошаговая инструкция для:

- Windows 11 + RTX 5070 (Blackwell, sm_120) — наша основная платформа
- Linux + любая CUDA-карта
- macOS (только инференция, без обучения)

С учётом всех граблей: PyTorch + cu128 для Blackwell, Python 3.14 + аргapparse-патч для Hydra, переменные окружения, OpenNeuro CLI.

---

## Воспроизведение пайплайна

5-шаговый пайплайн полностью описан в **[docs/PIPELINE.md](docs/PIPELINE.md)**:

1. **Train** — `scripts/01_train_all.sh` → 10 сессий × 10 CV-фолдов = 100 моделей (~2-3 ч на RTX 5070)
2. **Copy weights** — `scripts/02_copy_weights.py` → копирует hydra outputs в `data/`
3. **Make PT files** — `scripts/03_make_pt_files.py` → npy `(128,1600)` → pt `(1,1,128,320)`
4. **Evaluate** — `scripts/04_evaluate_eegnet_only.py` → ансамблевая инференция (7 методов)
5. **Aggregate** — `scripts/05_aggregate_results.py` → результаты по условиям + сравнение с paper

---

## Документация

| Файл | О чём |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | Установка окружения от нуля |
| [docs/PIPELINE.md](docs/PIPELINE.md) | Пайплайн обработки шаг за шагом |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Архитектура EEGNet, гиперпараметры, размеры тензоров |
| [docs/RESULTS.md](docs/RESULTS.md) | Полные результаты, таблицы, графики, гипотезы о gap |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Найденные баги (`save_best`, NLMS, Python 3.14) и фиксы |
| [docs/CHANGES_FROM_UPSTREAM.md](docs/CHANGES_FROM_UPSTREAM.md) | Что мы изменили относительно оригинального arayabrain/uhd-gmail-public |

---

## Цитирование

Если используете этот репозиторий или результаты — пожалуйста, сошлитесь на оригинальную статью:

```bibtex
@article{sato2024delineating,
  title={Delineating neural contributions to electroencephalogram-based speech decoding},
  author={Sato, Motoshige and Kabe, Yasuo and Nobe, Sensho and Yoshida, Akito and
          Inoue, Masakazu and Shimizu, Mayumi and Tomeoka, Kenichi and Sasai, Shuntaro},
  journal={bioRxiv},
  doi={10.1101/2024.05.09.591996},
  year={2024}
}
```

И на датасет:

```
Sato et al. (2024). Delineating neural contributions to EEG-based speech decoding.
OpenNeuro. https://doi.org/10.18112/openneuro.ds007591.v1.0.1
```

---

## Ссылки

- **Оригинальная статья**: https://doi.org/10.1101/2024.05.09.591996
- **Оригинальный код**: https://github.com/arayabrain/uhd-gmail-public
- **Датасет**: https://openneuro.org/datasets/ds007591
- **Описание данных**: https://japaneeg.araya.org/data/

## Лицензия

CC0 (наследуется от исходного датасета и кода). См. [LICENSE](LICENSE).
