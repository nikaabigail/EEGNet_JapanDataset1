# Архитектура модели

Используется **EEGNet** — компактная свёрточная сеть для ЭЭГ от Lawhern et al. 2018.
Реализация в `uhd_eeg/models/CNN/EEGNet.py`.

---

## Обзор

| Параметр | Значение |
|---|---|
| Тип | Compact CNN (separable convolutions) |
| Параметров | **~12.3 K** |
| Вход | `(batch, 1, 128, 320)` — 128 каналов × 320 сэмплов |
| Выход | `(batch, 5)` — логиты по 5 цветам |
| FLOPs / sample | ~1.7 M |
| Память на forward | < 2 МБ |

EEGNet **намеренно крошечный** — обучается на ~100 trial-ах за разумное время, не переобучается на маленьких ЭЭГ-датасетах.

---

## Послойная структура

| # | Слой | Параметры | Выход (B=batch) | Назначение |
|---|---|---|---|---|
| 0 | Input | — | `(B, 1, 128, 320)` | trial-averaged EEG, z-нормализованный |
| 1 | **Conv2d** `1 → F1=16`, kernel=`(1,30)`, padding=same, no bias | 480 | `(B, 16, 128, 320)` | **temporal filtering** — учим частотно-избирательные ядра |
| 2 | BatchNorm2d(16) | 32 | то же | стабилизация |
| 3 | **Conv2d** `16 → D·F1=32`, kernel=`(128,1)`, groups=16, no bias | 4096 | `(B, 32, 1, 320)` | **spatial depthwise filtering** — учим линейные комбинации каналов (CSP-like) |
| 4 | BatchNorm2d(32) | 64 | то же | |
| 5 | ELU | — | то же | нелинейность |
| 6 | AvgPool2d`(1, p1=2)` | — | `(B, 32, 1, 160)` | даунсэмплинг по времени |
| 7 | Dropout(dr1=0.50) | — | то же | регуляризация |
| 8 | **Separable Conv** = depthwise `(1, k2=4)` groups=32 + pointwise `1×1` | 128 + 1024 | `(B, 32, 1, 160)` | feature mixing |
| 9 | BatchNorm2d(32) | 64 | то же | |
| 10 | ELU | — | то же | |
| 11 | AvgPool2d`(1, p2=4)` | — | `(B, 32, 1, 40)` | финальный даунсэмплинг |
| 12 | Dropout(dr2=0.75) | — | то же | сильный dropout |
| 13 | Flatten | — | `(B, 1280)` | `32×1×40 = 1280` |
| 14 | **Linear** `1280 → 5` | 6405 | `(B, 5)` | классификатор |

**Итого: 12,293 параметра.**

---

## Гиперпараметры (из `configs/trainer/config_color_multirun.yaml`)

```yaml
# Architecture
model_name: EEGNet
num_channels: 128
n_class: 5
F1: 16          # количество temporal-фильтров
F2: 32          # выход separable conv
D: 2            # глубина пространственного слоя
k1: 30          # длина ядра temporal conv (~117 ms на 256 Гц)
k2: 4           # длина ядра separable conv
p1: 2           # первый AvgPool
p2: 4           # второй AvgPool
dr1: 0.50       # dropout 1
dr2: 0.75       # dropout 2
hilbert_transform: False   # есть как опция, но выключено
```

---

## Препроцессинг (входные данные)

**Сырьё** в EDF: `(139 каналов, n_samples)` при 256 Гц.

**Каналы:**
- 1–128: EEG
- 129–130: DISPLAY (бипольная пара)
- 131–132: MIC (бипольная пара)
- 133–134: EOG (бипольная пара)
- 135–136: EMG upper orbicularis oris
- 137–138: EMG lower orbicularis oris
- 139: TRIGGER (для синхронизации с событиями)

**Цепочка препроцессинга:**

```
EDF (139, n_samples)
    │
    ▼ trigger detection: trigger > 0.5 → onset
Эпоха (139, 2880)
    │
    ▼ bipolar_np: 128 EEG + 3 EMG bipolar
Эпоха (131, 2880)
    │
    ▼ × 1e-6 (Volts), EEG ÷ 10 (преамп)
Эпоха в Volts
    │
    ▼ Notch filter 50/100 Hz (network noise)
    ▼ CAR (common average reference)
    ▼ Bandpass 2–118 Hz
    ▼ NLMS adaptive filter (μ=0.1, EMG → EEG denoising)
    ▼ z-score normalization
    ▼ crop последние 1600 сэмплов = 5 повторений × 1.25 сек × 256 Гц
(128, 1600)
    │
    ▼ reshape (128, 5, 320) → mean axis=1
(128, 320)  ← вход EEGNet
```

**NLMS (Normalized Least Mean Squares)** — адаптивный фильтр, который для каждого
ЭЭГ-канала обучает линейный регрессор от EMG-каналов как от reference signal,
и вычитает предсказанную "EMG-наводку" из ЭЭГ. Веса фильтра **stateful** —
обновляются по сэмплам и переходят между эпохами.
Реализация: `uhd_eeg/preprocess/adaptive_filter.py` + `padasip_mod.py`.

---

## Стратегия обучения

```yaml
# Training
n_epochs: 1000              # (текущий конфиг говорит 100, но фактические артефакты — 1000)
optimizer: AdamW
learning_rate: 1.0e-4
weight_decay: 0.01
eps: 1.0e-8
batch_size: 16
n_workers: 0
scheduler:
  apply: False              # без LR scheduler
seed: 2

# Cross-validation
n_splits: 10                # 10-fold stratified CV
test_ratio: 0.1

# Augmentation
jitter: 0.1                 # ±0.1 сек случайный сдвиг при тренировке (NOT на val/test)

# Saving
save_best:
  apply: True
  monitor: loss_val         # ← см. TROUBLESHOOTING.md, тут баг
```

**10-fold stratified CV:**
- Калибровочная сессия имеет ~100 trial-ов, разбитых страт по 5 классам
- Каждый fold: ~90 train + ~10 val
- Сохраняется лучшая модель по min val_loss (опять же — см. баг)

**Augmentation:**
- В `DatasetUHD.__getitem__` в режиме train: каждой 5 повторений (кроме последнего)
  добавляется случайный сдвиг ±25 сэмплов (±0.1 сек на 256 Гц)
- Это эквивалентно ~5× увеличению эффективного датасета

---

## Ансамблевая инференция

После обучения 10-fold CV получается 10 моделей. На онлайн-сессии собираются их
предсказания и комбинируются 7 способами:

| Метод | Формула |
|---|---|
| `mean` | `softmax(mean(logits))` |
| `max` | `argmax over (model, class)` |
| `zscore_mean` | `softmax(mean(zscore(logits)))` |
| `zscore_max` | `argmax(max(zscore(logits)))` |
| `entropy_weighted` | `softmax(Σ logits_i / H_i)` где H_i — энтропия модели i |
| `inverse_entropy_weighted` | `softmax(Σ logits_i · H_i)` |
| `majority` | majority vote по argmax |

И ещё параметр `topk` ∈ {1..N}: использовать только N лучших по offline accuracy моделей.

В paper-овском Table 1 используется `zscore_mean @ topk=4` для plain accuracy
и `mean @ topk=4` для balanced accuracy.

---

## Альтернативные модели в репо (не используются)

### EEGNet_with_mask (`uhd_eeg/models/CNN/EEGNet.py`)

То же самое, но входной тензор **маскируется** перед conv1, оставляя только
10 фиксированных каналов из 10-20 системы:

```python
channels_use = [
    4,    # T7
    17,   # C5
    39,   # CP5
    49,   # FT7
    60,   # FC5
    67,   # F7
    78,   # F5
    92,   # F3
    104,  # FC3
    117,  # FC1
]
```

Используется для абляционных экспериментов (Fig S1 в paper) — оценка деградации
качества при уменьшении плотности электродов.

### RNN (`uhd_eeg/models/RNN/RNN.py`)

LSTM-классификатор:

```yaml
rnn_type: LSTM
hidden_size: 128
num_layers: 2
bidirectional: True
dropout_rate: 0.5
last_activation: softmax
```

В paper-е не используется как основная модель.

### CovTanSVM

Riemannian-классификатор на тангенциальном пространстве ковариационных матриц
(`pyriemann`). Параметр `C: 1.6653...` оптимизирован через Optuna.
Реализация в `plot_figures/src/eval_accs.py`.

---

## Размеры тензоров на каждом этапе

```
[Раздел 1: на диске]
EDF файл                            (139, ~2_500_000)  float32
↓ extract_from_bids.py
эпоха                               (139, 2880)        float64  npy
↓ make_preproc_files.py
preproc эпоха (no avg)              (128, 1600)        float64  npy
↓ 03_make_pt_files.py
trial-averaged tensor               (1, 1, 128, 320)   float32  pt

[Раздел 2: внутри тренера]
batch                               (16, 1, 128, 320)
↓ Conv1
                                    (16, 16, 128, 320)
↓ Conv2 (depthwise spatial)
                                    (16, 32, 1, 320)
↓ AvgPool 1×2
                                    (16, 32, 1, 160)
↓ Conv3 (separable)
                                    (16, 32, 1, 160)
↓ AvgPool 1×4
                                    (16, 32, 1, 40)
↓ Flatten
                                    (16, 1280)
↓ Linear
                                    (16, 5)
```

---

## Поддерживаемые модификации

Если хотите экспериментировать поверх:

1. **EEGNet → EEGNeX / ATCNet / Conformer** — заменить `model_name` в конфиге, добавить класс в `uhd_eeg/models/CNN/`
2. **Disable NLMS** — `wo_adapt_filt: true` в конфиге
3. **Decimation** — переключить на `EEGNet_with_mask`
4. **Hilbert features** — `hilbert_transform: True` в конфиге (включает Hilbert layer перед conv2)
5. **Другой optimizer** — поменять `optimizer: AdamW` в конфиге, поддерживаются Adam/AdamW/SGD

---

## Ссылки

- **EEGNet paper**: Lawhern et al. (2018). *EEGNet: a compact convolutional neural network for EEG-based brain-computer interfaces.* Journal of Neural Engineering. doi:10.1088/1741-2552/aace8c
- **NLMS реализация**: основана на [padasip](https://github.com/matousc89/padasip), модифицировано в `uhd_eeg/preprocess/padasip_mod.py`
