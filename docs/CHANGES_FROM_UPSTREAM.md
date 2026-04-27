# Что изменено относительно upstream

Базовый репозиторий: [arayabrain/uhd-gmail-public](https://github.com/arayabrain/uhd-gmail-public).

Этот документ — полный диф наших изменений. Если хотите cherry-pick конкретных фиксов в ваш форк — здесь все ссылки.

---

## Обзорная таблица

| Файл / директория | Статус | Что сделано |
|---|---|---|
| `scripts/01_train_all.sh` | **новый** | Циклический запуск трейнера для 9 оставшихся parallel_sets, force `gpu=0` |
| `scripts/01_train_all.ps1` | **новый** | PowerShell-версия для Windows |
| `scripts/_run_trainer.py` | **новый** | Обёртка с argparse-патчем для Python 3.14 |
| `scripts/02_copy_weights.py` | **новый** | Копирование hydra outputs → data/ |
| `scripts/02_05_run_all.ps1` | **новый** | One-shot скрипт для шагов 2–5 (Windows) |
| `scripts/03_make_pt_files.py` | **новый** | Конвертация npy `(128,1600)` → pt `(1,1,128,320)` (5-rep avg) |
| `scripts/04_evaluate_eegnet_only.py` | **новый** | Ансамблевая инференция (только EEGNet, без CovTanSVM/RNN) |
| `scripts/05_aggregate_results.py` | **новый** | Per-subject-first агрегация по 3 условиям |
| `scripts/preflight_check.py` | **новый** | 8-стадийный диагностический check окружения |
| `docs/` (этот раздел) | **новый** | Полная RU-документация (INSTALL, PIPELINE, ARCHITECTURE, RESULTS, TROUBLESHOOTING, CHANGES_FROM_UPSTREAM) |
| `weights/` | **новый** | Обученные .pth файлы для всех 10 сессий + метрики |
| `results/` | **новый** | Готовые сводные CSV |
| `README.md` | **переписан** | Полностью переработан, на русском |
| `uhd_eeg/`, `configs/`, `plot_figures/`, `bids/`, `tests/` | **без изменений** | Скопированы как есть из upstream |
| `pyproject.toml`, `requirements.txt`, `setup.py`, `LICENSE` | **без изменений** | Скопированы из upstream |

---

## Новые скрипты — детально

### scripts/01_train_all.sh

```bash
#!/bin/bash
set -e
SETS=(subject1-2 subject1-3 subject2-1 subject2-2 subject2-3 \
      subject3-1 subject3-2 subject3-3 subject3-4)

for SET in "${SETS[@]}"; do
    echo "=== Training $SET ==="
    if command -v uv &> /dev/null; then
        uv run python scripts/_run_trainer.py "${SET}.gpu=0" "parallel_sets=${SET}"
    else
        python scripts/_run_trainer.py "${SET}.gpu=0" "parallel_sets=${SET}"
    fi
done
```

**Зачем:** в upstream нет скрипта, который обучает все сессии. Авторы запускали на кластере с
Hydra `--multirun` и 5 GPU. Мы автоматизировали для одной карты.

### scripts/02_copy_weights.py

Парсит `outputs/<date>/<time>/.hydra/overrides.yaml` на наличие `parallel_sets=<name>`,
находит самый свежий matching dir, копирует `*.pth`, `acc_*.npy`, `loss_*.npy`,
`bal_acc_*.npy` в `data/{subject}/{date}/config_color_backup_{YYMMDD}_{sub_idx}_EEGNet/`.

**Зачем:** Hydra сохраняет в `outputs/`, а `evaluate_accs.py` ищет в `data/`. Эта пропасть
не покрыта upstream скриптами.

### scripts/03_make_pt_files.py

Конвертирует:
- `eeg_after_preproc_wo_avg/` (npy 128×1600) → `eeg_after_preproc/` (pt 1×1×128×320)
- `eeg_wo_adapt_filt_wo_avg/` (npy 128×1600) → `eeg_wo_adapt_filt/` (pt 1×1×128×320)
- `emg_after_preproc_wo_avg/` (npy 3×1600) → `emg_after_preproc/` (pt 1×1×3×320)

5-rep усреднение: `npy.reshape(N, 5, 320).mean(axis=1)` затем `unsqueeze` дважды.

**Зачем:** в upstream нет промежуточного шага между `make_preproc_files.py` (создаёт wo_avg)
и `evaluate_accs.py` (ожидает pt). Скрипт `make_pt_files.py` в upstream существует, но рассчитан
на другой формат данных. Мы написали свой.

### scripts/04_evaluate_eegnet_only.py

Облегчённая версия `plot_figures/evaluate_accs.py`: вызывает только `eval_ensemble_save`
для EEGNet, пропускает CovTanSVM, RNN, и другие модели.

**Зачем:** оригинальный `evaluate_accs.py` тяжёлый и требует обученных весов для всех моделей.
Нам нужно только EEGNet — этот скрипт даёт быстрый цикл.

### scripts/05_aggregate_results.py

Группирует результаты по 3 условиям (overt / minimally overt / covert) и применяет
**две агрегации**:
- **[A] Pool style** (как в `plot_figures/plot_accs.py` коде) — mean over all sessions
- **[B] Per-subject style** (как в тексте статьи) — mean within subject, then across subjects

Также печатает per-session breakdown и сравнивает с paper-овскими 94.6 / 94.9 / 91.1.

**Зачем:** subject3 имеет 2 minimally-overt сессии, и наивная агрегация перевешивает его.
Этот скрипт делает корректную агрегацию.

### scripts/_run_trainer.py

Обёртка над `uhd_eeg/trainers/trainer.py` с monkey-patch argparse:

```python
import argparse
_orig = argparse.ArgumentParser.add_argument
def _patched(self, *args, **kwargs):
    if kwargs.get("action") == "version" and "version" not in kwargs:
        kwargs["version"] = "0.0.0"
    return _orig(self, *args, **kwargs)
argparse.ArgumentParser.add_argument = _patched

from uhd_eeg.trainers.trainer import main
main()
```

**Зачем:** Hydra 1.3 несовместима с argparse в Python 3.14 (см. TROUBLESHOOTING.md).

### scripts/preflight_check.py

Восемь стадий проверки:

1. Python version + venv path
2. PyTorch + CUDA + GPU detection
3. MNE + Hydra + omegaconf доступны
4. data/sub-{1,2,3}/ присутствуют
5. Эпохи извлечены (eeg_margin_before_preproc/ есть)
6. Препроцессинг сделан (eeg_after_preproc_wo_avg/ есть)
7. Импортируемость uhd_eeg, plot_figures, EEGNet, DatasetUHD
8. Оценка времени тренировки на основе benchmark одного forward pass

Возвращает 8× ✅ или указание что не хватает.

### scripts/02_05_run_all.ps1

PowerShell one-shot для шагов 2-5:

```powershell
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe -u scripts\02_copy_weights.py
.\.venv\Scripts\python.exe -u scripts\03_make_pt_files.py
.\.venv\Scripts\python.exe -u scripts\04_evaluate_eegnet_only.py
.\.venv\Scripts\python.exe -u scripts\05_aggregate_results.py
```

---

## Что НЕ меняли в коде upstream

Принципиально не трогали:

- `uhd_eeg/models/CNN/EEGNet.py` — модель
- `uhd_eeg/datasets/DatasetUHD.py` — препроцессинг + датасет
- `uhd_eeg/preprocess/adaptive_filter.py` + `padasip_mod.py` — NLMS
- `uhd_eeg/trainers/trainer.py` — несмотря на найденный баг (см. TROUBLESHOOTING)
- `configs/trainer/*.yaml` — гиперпараметры
- `plot_figures/src/eval_accs.py` — eval ensemble core
- `plot_figures/make_preproc_files.py` — eval-time preproc

Это сделано намеренно: чтобы наш repo был **честным репликатором** upstream + слой автоматизации сверху.
Любые фиксы багов выделены в **отдельные patches** в `docs/TROUBLESHOOTING.md` — пользователь
применяет их сам если хочет.

---

## Список фиксов, рекомендованных, но не применённых в коде

### 1. save_best bug

`uhd_eeg/trainers/trainer.py`, строки 222–241. См. [TROUBLESHOOTING.md](TROUBLESHOOTING.md#save_best-bug).

**Patch (для применения):**

```diff
--- a/uhd_eeg/trainers/trainer.py
+++ b/uhd_eeg/trainers/trainer.py
@@ -222,15 +222,16 @@
     # ----- val loop -----
     model.eval()
+    loss_val_total = 0.0
+    correct_val = 0
     with torch.no_grad():
         for batch_x, batch_y in val_loader:
             pred = model(batch_x)
-            loss_val = criterion(pred, batch_y).item()
-            acc_val_log[cv, epoch] += (pred.argmax(1) == batch_y).sum().item()
-    loss_val_log[cv, epoch] = (loss_val + loss) / n_data_val
-    acc_val_log[cv, epoch] /= n_data_val
+            loss_val_total += criterion(pred, batch_y).item() * batch_x.size(0)
+            correct_val += (pred.argmax(1) == batch_y).sum().item()
+    loss_val_log[cv, epoch] = loss_val_total / n_data_val
+    acc_val_log[cv, epoch] = correct_val / n_data_val
```

И в `configs/trainer/config_color_multirun.yaml`:

```diff
 save_best:
   apply: True
-  monitor: loss_val
+  monitor: acc_val
```

**Ожидаемый эффект:** offline accuracy +10 п.п. в среднем.

### 2. NLMS preproc consistency

См. [TROUBLESHOOTING.md](TROUBLESHOOTING.md#nlms-stateful-mismatch).

Не trivial-патч — требует или согласования `DatasetUHD.preproc` с `make_preproc_files.preproc`,
или регенерации `eeg_after_preproc/` через `DatasetUHD.preproc` напрямую.

**Ожидаемый эффект:** offline accuracy +10–20 п.п.

---

## История изменений

| Дата | Что |
|---|---|
| 2026-04-07 | Forked from arayabrain/uhd-gmail-public@HEAD. Subject1-1 уже обучен в `outputs/2026-04-07/15-19-12/` |
| 2026-04-18 | Запущена тренировка 9 оставшихся parallel_sets через `01_train_all.sh`. Дописаны скрипты 02-05 |
| 2026-04-19 | Прогнан полный пайплайн 02-05. Получены первые числа |
| 2026-04-27 | Добавлены документация, готовые таблицы, упаковка для GitHub |

---

## Как обновить с upstream

Если хотите обновиться с оригинального arayabrain/uhd-gmail-public:

```bash
# Добавить upstream remote (один раз)
git remote add upstream https://github.com/arayabrain/uhd-gmail-public.git

# Обновить и слить
git fetch upstream
git merge upstream/main      # или upstream/master, в зависимости от их default branch

# Или rebase, если хочется чистой истории:
git rebase upstream/main
```

Конфликты могут возникнуть в `README.md` (мы переписали) — keep ours.
В `scripts/` конфликтов не будет (наши скрипты — новые файлы).
