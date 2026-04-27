# Пайплайн обработки данных

End-to-end путь от сырых EDF-файлов BIDS до агрегированной таблицы результатов.
5 шагов, все автоматизированы скриптами в `scripts/`.

---

## Обзор пайплайна

```
                         ds007591 (OpenNeuro)
                                │
                                ▼
                  ┌─────────────────────────────┐
                  │ bids/extract_from_bids.py   │  ← чтение EDF, извлечение per-trial эпох
                  └─────────────┬───────────────┘
                                │  (139, 2880) npy → eeg_margin_before_preproc/
                                ▼
                  ┌─────────────────────────────┐
                  │ make_preproc_files.py        │  ← bipolarize, notch, CAR, bandpass, NLMS, zscore
                  └─────────────┬───────────────┘
                                │  (128, 1600) npy → eeg_after_preproc_wo_avg/
                                │  (3, 1600) npy → emg_after_preproc_wo_avg/
                                ▼
                  ┌─────────────────────────────┐
                  │ scripts/01_train_all        │  ← Hydra + 10-fold CV для всех 10 сессий
                  └─────────────┬───────────────┘
                                │  outputs/<date>/<time>/.hydra + .pth weights
                                ▼
                  ┌─────────────────────────────┐
                  │ scripts/02_copy_weights.py  │  ← outputs → data/.../config_color_backup_*_EEGNet/
                  └─────────────┬───────────────┘
                                │  100 .pth + accs/loss/balanced .npy
                                ▼
                  ┌─────────────────────────────┐
                  │ scripts/03_make_pt_files.py │  ← (128,1600) npy → (1,1,128,320) pt (5-rep avg)
                  └─────────────┬───────────────┘
                                │  pt files → eeg_after_preproc/
                                ▼
                  ┌─────────────────────────────┐
                  │ scripts/04_evaluate_*.py    │  ← ансамблевая инференция по 10 моделям
                  └─────────────┬───────────────┘
                                │  online_accs.npy, accs_dict.pkl, ...
                                ▼
                  ┌─────────────────────────────┐
                  │ scripts/05_aggregate_*.py   │  ← по условиям: overt / minimally overt / covert
                  └─────────────┬───────────────┘
                                ▼
                       results/aggregated.csv
```

---

## Шаг 0: данные с OpenNeuro

Если ещё не сделано — см. [INSTALL.md §6](INSTALL.md#6-скачивание-датасета-openneuro-ds007591).

Должно быть 21 EDF-файл в `data/sub-{1,2,3}/ses-*/eeg/*.edf`.

---

## Шаг 1: извлечение эпох из BIDS

```bash
uv run python bids/extract_from_bids.py
```

**Что делает:**
- Читает каждый EDF-файл через MNE
- Парсит events.tsv для нахождения triггерных моментов
- Вырезает эпоху `[trigger_onset - 359 packets * 8, +2880 samples]` = `(139, 2880)`
- Сохраняет каждую эпоху как `<idx>.npy`
- Сохраняет word_list (список слов в каждой эпохе) как CSV

**Вход:**
```
data/sub-1/ses-20230511/eeg/sub-1_ses-20230511_task-minimallyovert_acq-calibration_run-01_eeg.edf
```

**Выход:**
```
data/subject1/20230511/eeg_margin_before_preproc/20230511_backup_calibrated_1/
  ├── 0.npy   ← (139, 2880)
  ├── 1.npy
  └── ...
data/subject1/20230511/word_list_backup_calibrated_1.csv
data/subject1/20230511/metadata.json
```

**Время:** ~5 минут (CPU-bound, MNE I/O).

---

## Шаг 2: препроцессинг для оценки

```bash
uv run python plot_figures/make_preproc_files.py
```

**Что делает (для каждой эпохи):**

1. **Биполяризация EMG/EOG** — пары каналов 129–138 → 5 биполярных
2. **Конверсия в Volts** — `× 1e-6`
3. **EEG ÷ 10** — компенсация преампа (10×)
4. **Notch filter 50/100 Гц** — подавление сетевой наводки
5. **CAR (Common Average Reference)** — вычитание среднего по каналам
6. **Bandpass 2–118 Гц** — Butterworth IIR
7. **NLMS adaptive filter** — подавление EMG-загрязнения в EEG (μ=0.1, stateful между эпохами)
8. **Z-score normalization** по эпохе
9. **Crop последние 1600 сэмплов** = 5 повторений × 1.25 сек × 256 Гц

**Выход:**
```
data/subject1/20230511/eeg_after_preproc_wo_avg/20230511_backup_calibrated_1/
  ├── 0.npy   ← (128, 1600), float64
  ├── 1.npy
  └── ...
data/subject1/20230511/emg_after_preproc_wo_avg/...     ← (3, 1600)
data/subject1/20230511/eeg_wo_adapt_filt_wo_avg/...     ← (128, 1600), без NLMS
```

**Время:** ~20 минут на CPU.
**Размер:** ~3 ГБ (для всех 6 date-папок).

> ⚠️ См. [TROUBLESHOOTING.md](TROUBLESHOOTING.md#nlms-stateful-mismatch) — препроцессинг здесь и в `DatasetUHD.preproc` (на тренировке) **отличается** в деталях. Это одна из подозреваемых причин разрыва с paper.

---

## Шаг 3: обучение

```bash
# Linux/macOS
bash scripts/01_train_all.sh 2>&1 | tee scripts/01_train_all.log

# Windows PowerShell
.\scripts\01_train_all.ps1 2>&1 | Tee-Object -FilePath scripts\01_train_all.log
```

**Что делает:**
- Циклом по `parallel_sets` = `subject1-1, subject1-2, ..., subject3-4` (10 штук)
- Для каждой `parallel_set` запускает `_run_trainer.py` (обёртка над `uhd_eeg/trainers/trainer.py`)
- Hydra применяет `configs/trainer/config_color_multirun.yaml` + override `${SET}.gpu=0`
- Для каждой parallel_set: **10-fold stratified CV** на калибровочных данных
- 1000 эпох × batch_size 16 × AdamW lr=1e-4 (см. [ARCHITECTURE.md](ARCHITECTURE.md))
- Сохраняет лучшие веса по val_loss (см. баг в [TROUBLESHOOTING.md](TROUBLESHOOTING.md#save_best-bug))

**Выход:**
```
outputs/2026-04-18/14-04-51/.hydra/overrides.yaml          ← parallel_sets=subject1-2
outputs/2026-04-18/14-04-51/data/weights/.../*.pth         ← 10 моделей CV
outputs/2026-04-18/14-04-51/data/weights/.../acc_*.npy
outputs/2026-04-18/14-04-51/data/weights/.../loss_*.npy
```

**Время:** ~2.5 часа на RTX 5070 для всех 9 оставшихся сессий
(subject1-1 уже обучена в исходном репо).

**10 parallel_sets:**

| set | subject | date | sub_idx | task |
|---|---|---|---|---|
| subject1-1 | subject1 | 20230511 | 1 | minimally overt |
| subject1-2 | subject1 | 20230529 | 1 | overt |
| subject1-3 | subject1 | 20230529 | 2 | covert |
| subject2-1 | subject2 | 20230512 | 1 | minimally overt |
| subject2-2 | subject2 | 20230512 | 2 | overt |
| subject2-3 | subject2 | 20230516 | 1 | covert |
| subject3-1 | subject3 | 20230523 | 1 | overt |
| subject3-2 | subject3 | 20230523 | 2 | minimally overt |
| subject3-3 | subject3 | 20230524 | 1 | covert |
| subject3-4 | subject3 | 20230524 | 2 | minimally overt |

---

## Шаг 4: копирование весов

```bash
uv run python scripts/02_copy_weights.py
```

**Что делает:**
- Грепит `outputs/<date>/<time>/.hydra/overrides.yaml` на наличие `parallel_sets=<name>`
- Берёт самый свежий matching dir
- Копирует `*.pth`, `acc_*.npy`, `loss_*.npy`, `bal_acc_*.npy` в

```
data/{subject}/{date}/config_color_backup_{YYMMDD}_{sub_idx}_EEGNet/
```

Идемпотентно — можно прогонять несколько раз.

---

## Шаг 5: создание PT-тензоров

```bash
uv run python scripts/03_make_pt_files.py
```

**Что делает:**

Конвертирует препроцессированные npy `(128, 1600)` в pytorch-тензоры `(1, 1, 128, 320)`:

```python
# (128, 1600) → reshape → (128, 5, 320) → mean axis=1 → (128, 320)
# → unsqueeze дважды → (1, 1, 128, 320)  для EEGNet input
trial_avg = npy.reshape(128, 5, 320).mean(axis=1)
torch.save(torch.from_numpy(trial_avg)[None, None], "0.pt")
```

Делает это для трёх веток:

| Source dir | → | Target dir | Shape |
|---|---|---|---|
| `eeg_after_preproc_wo_avg/` | → | `eeg_after_preproc/` | `(1,1,128,320)` |
| `eeg_wo_adapt_filt_wo_avg/` | → | `eeg_wo_adapt_filt/` | `(1,1,128,320)` |
| `emg_after_preproc_wo_avg/` | → | `emg_after_preproc/` | `(1,1,3,320)` |

**Размер:** ~500 МБ (~3000 .pt файлов).

> Эта стадия — **критическая разница** между нашим пайплайном и оригинальным репо. В upstream скрипт `make_pt_files.py` вообще не идёт после `make_preproc_files.py` — там нет промежуточной стадии "wo_avg → avg → pt". Мы её добавили, чтобы `eval_ensemble_save` мог нормально читать данные.

---

## Шаг 6: ансамблевая инференция

```bash
uv run python scripts/04_evaluate_eegnet_only.py
```

**Что делает:**

Для каждой из 10 сессий загружает 10 CV-моделей и прогоняет:
- **Offline eval** — на калибровочных trial-averaged тензорах (10 фолдов CV)
- **Online eval** — на отдельной онлайн-сессии с ансамблем 10 моделей

Ансамблевые методы (7 штук, см. `plot_figures/src/eval_accs.py`):

| Метод | Описание |
|---|---|
| `mean` | усреднение softmax выходов |
| `max` | argmax по объединению |
| `zscore_mean` | z-нормализация логитов перед усреднением |
| `zscore_max` | z-норм + max |
| `entropy_weighted` | взвешивание по 1/энтропии |
| `inverse_entropy_weighted` | взвешивание по энтропии |
| `majority` | голосование |

И параметр `topk` (1..n_models — сколько лучших моделей включать в ансамбль).

**Выход:**
```
data/{subject}/{date}/config_color_backup_*_EEGNet/
  ├── offline_accs.npy            ← (10,) per-fold acc
  ├── offline_balanced_accs.npy   ← (10,) per-fold balanced acc
  ├── online_accs.npy             ← (10,) ensemble acc per fold
  ├── online_balanced_accs.npy    ← (10,) ensemble balanced acc
  ├── accs_dict.pkl               ← {ens_method: per-topk array}
  └── online_balanced_accs_dict.pkl
```

**Время:** ~2 минуты на сессию × 10 = 20 минут.

---

## Шаг 7: агрегация по условиям

```bash
uv run python scripts/05_aggregate_results.py
```

**Что делает:**

Группирует результаты по 3 условиям и применяет **две разных агрегации**:

- **[A] Pool style** (как в `plot_figures/plot_accs.py` коде): пулим все сессии по условию, среднее.
- **[B] Per-subject style** (как в тексте статьи: "avg across 3 subjects"): сначала среднее внутри испытуемого, потом среднее по 3 испытуемым.

Это важно для subject3, у которого **2 minimally overt сессии** — без правильной агрегации он "перевешивает" остальных.

**Выход (stdout):**

```
==========================================================
Offline Decoding Performance (EEGNet) — Sato 2024 reproduction
==========================================================
  subject1 20230511 idx=1 minimally overt   off_acc=66.0  off_bal=66.0  on_bal_ens@top4=37.7
  subject1 20230529 idx=1 overt             off_acc=57.0  off_bal=56.3  on_bal_ens@top4=45.9
  ...

AGGREGATED RESULTS
Condition          | off_acc[A] off_acc[B] | off_bal[A] off_bal[B] | Paper Table 1
overt              |    62.5      62.5     |    55.6      55.6     |    94.6
minimally overt    |    56.5      58.5     |    52.9      54.9     |    94.9
covert             |    41.3      41.3     |    33.4      33.4     |    91.1
```

См. полные результаты в [RESULTS.md](RESULTS.md).

---

## Полный one-shot прогон (Windows)

```powershell
# Со свежей машины
git clone https://github.com/nikaabigail/EEGNet_JapanDataset1.git
cd EEGNet_JapanDataset1

# Окружение
uv sync
pip install torch --index-url https://download.pytorch.org/whl/cu128

# Данные
deno install -Agf jsr:@openneuro/cli
openneuro download ds007591 data
uv run python bids/extract_from_bids.py
uv run python plot_figures/make_preproc_files.py

# Если хотите свои веса — обучаем (2-3 ч):
.\scripts\01_train_all.ps1

# Если хотите наши веса — копируем:
robocopy weights data /E

# Финал (10-30 мин):
.\scripts\02_05_run_all.ps1
```

---

## Что хранится в наших артефактах

В `weights/` лежат **уже посчитанные** результаты всех 10 сессий, чтобы не нужно было ждать тренировку 2-3 часа:

| Файл | Содержимое | Размер |
|---|---|---|
| `model_weight_config_color_N5_cv{0..9}.pth` | веса 10 фолдов | ~50 КБ × 10 |
| `acc_tr_config_color_avg5.npy` | train acc curves `(10, 1000)` | ~80 КБ |
| `acc_val_config_color_avg5.npy` | val acc curves `(10, 1000)` | ~80 КБ |
| `loss_tr/loss_val_*.npy` | loss curves | ~80 КБ × 2 |
| `bal_acc_tr/val_*.npy` | balanced acc curves | ~80 КБ × 2 |
| `offline_accs.npy` | per-fold offline plain acc `(10,)` | 168 Б |
| `offline_balanced_accs.npy` | per-fold offline balanced acc | 168 Б |
| `offline_accs_last.npy` | acc последней (не лучшей) эпохи | 168 Б |
| `online_accs.npy` | per-fold online single acc | 168 Б |
| `online_balanced_accs.npy` | per-fold online balanced acc | 168 Б |
| `accs_dict.pkl` | {ensemble_method: per-topk array} | ~10 КБ |
| `online_balanced_accs_dict.pkl` | то же для balanced | ~10 КБ |

Эти файлы достаточны для повторения всех таблиц/графиков из [RESULTS.md](RESULTS.md) **без перезапуска** Шагов 3-6.
