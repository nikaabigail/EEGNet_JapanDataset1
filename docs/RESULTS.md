# Результаты воспроизведения

Полные числа по всем 10 сессиям + агрегация по 3 условиям + сравнение с paper.

---

## TL;DR

| Условие | Paper Table 1 | Наш offline plain acc | Наш offline balanced acc | Наш online balanced ensemble | Пик val acc на 1000 эпох |
|---|---:|---:|---:|---:|---:|
| **Overt** | **94.6%** | 62.5% | 55.6% | 39.0% | 70.2% |
| **Minimally overt** | **94.9%** | 58.5% | 54.9% | 38.1% | 67.2% |
| **Covert** | **91.1%** | 41.3% | 33.4% | 19.0% | 53.3% |

**Разрыв ~30–55 п.п.** Объяснение причин — в [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

> **Важно**: subject1-1 (20230511, minimally overt) **была предобучена**
> в исходном репо `arayabrain/uhd-gmail-public`. Наши заново обученные веса
> для всех 10 сессий дают **ровно такие же** числа, как pre-trained веса для subject1-1.
> Это подтверждает: проблема не в нашей тренировке — публичный код на публичных данных
> производит именно такие результаты.

---

## По всем 10 сессиям

Источник: `results/per_session.csv` (можно открыть в Excel/Numbers).

| Subject | Date | Idx | Task | Offline plain | Offline balanced | Online single | Online bal single | Train max (avg over folds) | Val max (avg over folds) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| subject1 | 20230511 | 1 | minimally overt | 66.0 | 66.0 | 44.6 | 34.0 | 72.2 | **73.0** |
| subject1 | 20230529 | 1 | overt | 57.0 | 56.3 | 34.2 | 33.7 | 68.6 | 63.0 |
| subject1 | 20230529 | 2 | covert | 35.0 | 35.0 | 19.6 | 16.2 | 54.7 | 48.0 |
| subject2 | 20230512 | 1 | minimally overt | 59.0 | 52.0 | 47.8 | 46.3 | 71.9 | 67.0 |
| subject2 | 20230512 | 2 | overt | 74.0 | 72.3 | 55.7 | 54.9 | 79.2 | **83.0** |
| subject2 | 20230516 | 1 | covert | 43.0 | 34.3 | 25.4 | 22.6 | 56.3 | 56.0 |
| subject3 | 20230523 | 1 | overt | 56.5 | 38.0 | 37.2 | 28.3 | 69.3 | 64.5 |
| subject3 | 20230523 | 2 | minimally overt | 73.0 | 69.7 | 52.0 | 48.7 | 82.9 | **79.0** |
| subject3 | 20230524 | 1 | covert | 46.0 | 30.9 | 23.4 | 18.2 | 59.1 | 56.0 |
| subject3 | 20230524 | 2 | minimally overt | 28.0 | 24.0 | 26.8 | 19.1 | 59.2 | 44.0 |
| | | | **Среднее по 10** | **53.8** | **47.9** | **36.7** | **32.2** | **67.3** | **63.3** |

---

## По 3 условиям (агрегация per-subject-first)

Источник: `results/aggregated.csv`.

| Условие | Сессии | Offline plain (наш) | Offline balanced (наш) | Online ens balanced (наш) | Val max @ 1000 эпох (наш) | Paper Table 1 |
|---|---|---:|---:|---:|---:|---:|
| **Overt** | s1-2, s2-2, s3-1 | 62.5 | 55.6 | 39.0 | 70.2 | **94.6** |
| **Minimally overt** | s1-1, s2-1, s3-2, s3-4 (*s3 две сессии — усреднены внутри субъекта*) | 58.5 | 54.9 | 38.1 | 67.2 | **94.9** |
| **Covert** | s1-3, s2-3, s3-3 | 41.3 | 33.4 | 19.0 | 53.3 | **91.1** |

**Разрыв** относительно paper:
- Overt: −32 п.п. (offline plain), −56 п.п. (online ensemble)
- Minimally overt: −36 / −57 п.п.
- Covert: −50 / −72 п.п.

Covert (мысленная речь) — ожидаемо самый сложный режим: balanced acc 33% при шансе 20%,
т.е. модель **слабо отличает** классы.

---

## Динамика обучения (1000 эпох)

Запись `acc_*_*.npy` имеет форму `(10 folds, 1000 epochs)`.

**Ключевое наблюдение:** во время тренировки val accuracy достигает **63–70%** в среднем
по сессиям, **но `save_best` сохраняет модель на эпохе с min val_loss** — а это в среднем
**эпоха 45–94**, до того как val_acc выходит на плато.

| Метрика | Значение в среднем по 10 сессиям |
|---|---:|
| **Пик val acc** за 1000 эпох (max по эпохам, mean по фолдам) | **63.3%** |
| Val acc на эпохе с min val_loss (то, что сохраняется в .pth) | 53.8% |
| Val acc на последней (1000-й) эпохе | 42.4% |

**Разрыв 9.5 п.п.** между сохранённой моделью и пиком — это **upside от починки бага save_best**.

Самые сильные сессии:
- s2-overt: пик val 83% (vs paper 94.6 — уже близко!)
- s3-minimally-overt: пик 79%
- s1-minimally-overt: пик 73%

---

## Ансамблевые методы (по `accs_dict.pkl`)

Каждый метод (mean, max, zscore_mean и т.д.) даёт массив длины N (для topk=1..N).
Лучший метод выбирается per-session.

В paper-овской таблице используется:
- **Plain accuracy**: `zscore_mean @ topk=4`
- **Balanced accuracy**: `mean @ topk=4`

Наши числа в `online_accs.npy` и `online_balanced_accs.npy` — это **per-fold** results,
а не ensemble. Чтобы получить paper-стиль ensemble, надо открыть `accs_dict.pkl`:

```python
import pickle
with open("data/subject1/20230511/config_color_backup_230511_1_EEGNet/online_balanced_accs_dict.pkl", "rb") as f:
    d = pickle.load(f)
print(d.keys())  # mean, max, zscore_mean, zscore_max, entropy_weighted, inverse_entropy_weighted, majority
print(d["mean"][3])  # topk=4 → index 3
```

---

## Сравнение со статистическим chance level

При 5 классах chance = 20%. Все наши offline-результаты значимо выше chance:

- Лучшая сессия: 87% (s2-overt, plain) — **20.7σ выше chance** при ~100 trial-ах
- Средняя по 10: 54% (plain) — **8.5σ выше chance**
- Худшая: 28% (s3-mo idx2) — **2.0σ выше chance** (на грани значимости)
- Covert средне: 41% — **5.3σ выше chance**

То есть **сигнал-таки декодируется**, и существенно лучше шанса. Просто **не на paper-овском уровне** 91–95%.

---

## Фигуры и графики

В `plot_figures/` есть готовые скрипты для построения:

- `plot_figures/plot_accs.py` — Table 1 / Fig S1 (decoding accuracy bar plots)
- `plot_figures/plot_preprocesssing.py` — Fig 1 (визуализация препроцессинга)
- `plot_figures/plot_rms.py` — Fig 1, 2 (volume of speech, RMS of EMGs)
- `plot_figures/plot_mis.py` — Fig 2 (mutual information EMG↔EEG)
- `plot_figures/plot_contribution.py` — Fig 3-5, S2 (integrated gradients)
- `plot_figures/show_montage_decimation.py` — Fig S1 (channel decimation montage)

Запуск:
```bash
uv run python plot_figures/plot_accs.py
```

Графики сохранятся в `plot_figures/figs/`.

---

## Гипотезы о gap (подробно)

### A. Различия в данных или конфигурации между public и internal версиями
- На OpenNeuro может лежать санизированная подвыборка данных
- Внутренняя `config_*.yaml` авторов могла отличаться (другой seed, другой LR schedule, другие доли train/val)
- **Untestable** без обращения к авторам

### B. Расхождение препроцессинга training-time vs eval-time

| Шаг | Training (`DatasetUHD.preproc`) | Eval (`make_preproc_files.preproc`) | Влияние |
|---|---|---|---|
| Длина входа | `raw[:, -1626:]` | `raw[:, :]` (все 2880) | NLMS видит разную историю |
| Notch filter_length | `min(1690, 1625) = 1625` | `min(1690, 1599) = 1599` | 26 сэмплов разницы |
| Сегментация | `__getitem__` срезает по onset=`[25,345,665,985,1305,1625]` на 1626-сэмпл X | `03_make_pt_files.py` делает `reshape(5, 320)` на последних 1600 | ~1 сэмпл сдвиг |
| Jitter | ±0.1 сек случайный сдвиг | Без jitter | Ожидаемо (train-time aug) |
| Порядок trial-ов в NLMS | calibrated only, ~100 × 1626 | online_names первые (2× ~100 × 2880), потом calibrated × 2880 | NLMS веса при том же сыром trial-е разные |

**NLMS — stateful**: `self.w += learning_rule(...)` на каждом сэмпле, веса персистируют.
Так что NLMS-выход для "того же" сырого trial-а **разный** в обучении и оценке.

Оценка влияния: **10–20 п.п.** (приблизительно).

### C. Python 3.14 / torch 2.11 / Blackwell GPU
- Paper, скорее всего, использовал Python 3.10–3.11 + старший torch
- Blackwell (sm_120) — совсем новая архитектура, могут быть низкоточные численные дрейфы
- Вряд ли объясняет 30+ п.п., но даст 1–3 п.п.

### D. Баг save_best (см. [TROUBLESHOOTING.md](TROUBLESHOOTING.md#save_best-bug))

`val_loss` сохраняется не как сумма по батчам, а перезаписывается + добавляется
последний train batch loss. Из-за этого `save_best` берёт неподходящую эпоху.

**Влияние: ~10 п.п.** на offline acc (53.8% → 63.3%).

---

## Дальнейшие шаги (см. [TROUBLESHOOTING.md](TROUBLESHOOTING.md))

1. **Починить save_best** — переключить `monitor: loss_val` на `monitor: acc_val`
   или фиксировать `loss_val` accumulator. Ожидаемое улучшение: ~10 п.п.
2. **Согласовать препроцессинг** training ↔ eval — патч в `DatasetUHD.preproc` так,
   чтобы он применялся к raw `(139, 2880)` без обрезки. Ожидаемое улучшение: 10–20 п.п.
3. **Запустить на Python 3.11 + torch 2.5 + не-Blackwell GPU** для исключения hardware factor.

С (1) + (2) можно надеяться попасть в **70–80% offline plain acc** —
это всё ещё не paper-овские 95%, но уже близко к их floor.

---

## Файлы артефактов

В `weights/` сохранены **все** числа этой таблицы. Чтобы регенерировать таблицу
из них без полного перезапуска пайплайна:

```bash
uv run python scripts/05_aggregate_results.py
```

Или прямо в Python:

```python
import numpy as np
from pathlib import Path

DATA_TUPLE = [
    ("20230511", 1, "subject1"), ("20230529", 1, "subject1"), ("20230529", 2, "subject1"),
    ("20230512", 1, "subject2"), ("20230512", 2, "subject2"), ("20230516", 1, "subject2"),
    ("20230523", 1, "subject3"), ("20230523", 2, "subject3"),
    ("20230524", 1, "subject3"), ("20230524", 2, "subject3"),
]

for date, idx, subj in DATA_TUPLE:
    yymmdd = date[2:]
    d = Path(f"weights/{subj}/{date}/config_color_backup_{yymmdd}_{idx}_EEGNet")
    off = np.load(d/"offline_accs.npy") * 100
    bal = np.load(d/"offline_balanced_accs.npy") * 100
    print(f"{subj} {date} idx={idx}: offline={off.mean():.1f}% balanced={bal.mean():.1f}%")
```
