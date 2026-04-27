# Troubleshooting и найденные баги

Список всех граблей, найденных при воспроизведении, и обходов/фиксов.

---

## save_best bug — самая важная находка

### Симптом

Веса, сохранённые тренером (`save_best.monitor: loss_val`), дают val accuracy
**на ~10 п.п. ниже**, чем пик val_acc, достигнутый за 1000 эпох.

| Метрика | Среднее по 10 сессиям |
|---|---:|
| Val acc на эпохе с min val_loss (то, что сохранено) | 53.8% |
| **Пик val acc** за 1000 эпох (max по эпохам) | **63.3%** |
| Val acc на последней (1000-й) эпохе | 42.4% |
| Эпоха «лучшей» модели по min val_loss | 45–94 |

### Причина

`uhd_eeg/trainers/trainer.py`, строки 222–241 — баг в подсчёте `loss_val`:

```python
# (упрощённо, как сейчас в коде)
for batch_x, batch_y in val_loader:
    pred = model(batch_x)
    loss_val = criterion(pred, batch_y).item()   # ← перезаписывается каждый батч!
    # acc_val_log accumulates correctly:
    acc_val_log[cv, epoch] += (pred.argmax(1) == batch_y).sum().item()

# В конце эпохи:
loss_val_log[cv, epoch] = (loss_val + loss) / n_data_val  # loss = train loss последнего батча!
```

**Что не так:**
1. `loss_val` **перезаписывается**, а не аккумулируется по батчам — теряется вся история кроме последнего батча
2. К нему **прибавляется `loss`** — переменная из train-цикла, содержащая loss последнего train-батча
3. Делится на `n_data_val` — неверный нормализатор

В итоге `loss_val_log[cv, epoch]` — это шумная функция, не отражающая реальный val_loss.
`save_best` выбирает по argmin этой шумной метрики, и попадает на эпохи 45–94, где val_acc
ещё не вышло на плато (~эпохи 200–500).

### Фикс

Минимальный фикс в `uhd_eeg/trainers/trainer.py`:

```python
# Заменить блок 222-241 на:
loss_val_total = 0.0
correct_val = 0
for batch_x, batch_y in val_loader:
    pred = model(batch_x)
    loss_val_total += criterion(pred, batch_y).item() * batch_x.size(0)  # weighted by batch size
    correct_val += (pred.argmax(1) == batch_y).sum().item()
loss_val_log[cv, epoch] = loss_val_total / n_data_val
acc_val_log[cv, epoch] = correct_val / n_data_val
```

И в `configs/trainer/config_color_multirun.yaml`:

```yaml
save_best:
  apply: True
  monitor: acc_val   # ← вместо loss_val. Сохраняет по max(acc_val) → max принципиально лучше для CV
```

### Альтернативный обход без переобучения

Можно написать `scripts/06_resave_best_by_acc.py`, который для каждой сессии:
1. Загружает `acc_val_*.npy` `(10, 1000)`
2. Находит `best_epoch[cv] = acc_val[cv].argmax()`
3. Перепрогоняет тренер один раз, сохраняя на эпохе `best_epoch[cv]` для каждого CV

Но это требует ретренинга. Проще — фикс выше + `01_train_all.sh`.

**Ожидаемый upside от фикса: ~10 п.п. offline accuracy.**

---

## NLMS stateful mismatch — вторая по важности находка

### Симптом

Препроцессинг внутри `DatasetUHD.preproc` (используется при тренировке) и в
`make_preproc_files.preproc` (используется при оценке) дают **разные** результаты
для одного и того же сырого trial-а.

### Различия

| Шаг | Training (`DatasetUHD.preproc`) | Eval (`make_preproc_files.preproc`) |
|---|---|---|
| Длина входа | `raw[:, -1626:]` (последние 1626 сэмплов) | `raw[:, :]` (все 2880) с обрезкой `[:, -1600:]` после |
| Notch filter_length | `min(1690, 1625) = 1625` | `min(1690, 1599) = 1599` |
| Сегментация на eval-time | `__getitem__` срезает по onset=`[25,345,665,985,1305,1625]` на 1626-сэмпл X | `03_make_pt_files.py` делает `reshape(5, 320)` на последних 1600 |
| Jitter | ±0.1 сек случайный сдвиг (train mode) | Без jitter |
| Порядок прохода NLMS | calibrated only, ~100 trials × 1626 сэмплов | online_names первые (2× ~100 × 2880), потом calibrated × 2880 |

### Почему это важно

NLMS (`FilterNLMS.run` в `uhd_eeg/preprocess/padasip_mod.py`) — **stateful** фильтр:
`self.w += learning_rule(...)` обновляется на каждом сэмпле, и веса **переходят между вызовами**
(между trial-ами).

То есть если на тренировке мы сначала пропустим через NLMS только калибровочные trial-ы
(каждый по 1626 сэмплов), а на оценке — сначала ВСЕ онлайн trial-ы (по 2880 сэмплов),
а потом калибровочные — то к моменту, когда NLMS обрабатывает калибровочный trial №50,
её внутренние веса **разные** в этих двух сценариях.

### Влияние

Не измерено численно (нужно загрузить один сырой trial и прогнать оба препроцессинга),
но плюс-минус **10–20 п.п.** ожидаемого ущерба.

### Фикс

Два варианта:

**A. Согласовать тренировку с оценкой:**
В `DatasetUHD.__init__` добавить пропуск всех онлайн trial-ов через NLMS перед калибровочными
(чтобы состояние NLMS было такое же, как на eval):

```python
# Не trivial: онлайн данных может не быть, или они другой длины
# Прагматичнее — вариант B
```

**B. Согласовать оценку с тренировкой:**
В `make_preproc_files.preproc` использовать ту же длину среза `raw[:, -1626:]` и тот же порядок:
calibrated trials only.

**C. Регенерировать `eeg_after_preproc/` через `DatasetUHD.preproc` напрямую:**
Написать `scripts/03b_regen_pt_with_dataset_preproc.py`, который для каждого calibrated
и online trial-а вызывает `DatasetUHD.preproc(raw)` напрямую, без `make_preproc_files`.

### Quick diagnostic для измерения mismatch

```python
import numpy as np
from uhd_eeg.datasets.DatasetUHD import EEGDataset
from plot_figures.make_preproc_files import preproc as eval_preproc

# Загрузить один сырой trial
raw = np.load("data/subject1/20230511/eeg_margin_before_preproc/20230511_backup_calibrated_1/0.npy")  # (139, 2880)

# Eval preproc (уже сохранён)
eval_npy = np.load("data/subject1/20230511/eeg_after_preproc_wo_avg/20230511_backup_calibrated_1/0.npy")  # (128, 1600)

# Train preproc (нужно построить минимальные args)
# ... вызвать DatasetUHD.preproc(raw[:, -1626:]) для воспроизведения

# Сравнить
mse = ((eval_npy - train_npy)**2).mean()
corr = np.array([np.corrcoef(eval_npy[c], train_npy[c])[0,1] for c in range(128)])
print(f"MSE: {mse}")
print(f"Per-channel correlation: median={np.median(corr):.3f}, min={corr.min():.3f}")
```

Если корреляция < 0.9 — mismatch значимый.

---

## Python 3.14 + Hydra: argparse incompatibility

### Симптом

```
TypeError: ArgumentParser.add_argument() missing 1 required keyword-only argument: 'version'
```

### Причина

Hydra 1.3.x использует `add_argument(..., action="version")` без указания `version=...`,
что в Python 3.14 теперь ошибка.

### Фикс

Уже включён в `scripts/_run_trainer.py`:

```python
import argparse
_orig_add_argument = argparse.ArgumentParser.add_argument
def _patched_add_argument(self, *args, **kwargs):
    if kwargs.get("action") == "version" and "version" not in kwargs:
        kwargs["version"] = "0.0.0"
    return _orig_add_argument(self, *args, **kwargs)
argparse.ArgumentParser.add_argument = _patched_add_argument

# Дальше — обычный импорт hydra и trainer.main
from uhd_eeg.trainers.trainer import main
main()
```

`scripts/01_train_all.sh` (и `.ps1`) автоматически используют `_run_trainer.py` если они на месте.

---

## RTX 5070 / Blackwell: torch+cu124 не работает

### Симптом

```
NVIDIA RTX 5070 Laptop GPU with CUDA capability sm_120 is not compatible with the current PyTorch installation.
The current PyTorch install supports CUDA capabilities sm_50 sm_60 sm_70 sm_75 sm_80 sm_86 sm_90.
```

### Причина

Blackwell (sm_120) — новая архитектура, поддерживается только в torch ≥ 2.7 и CUDA ≥ 12.8.
PyPI-wheels для cu128 появились позже cu124.

### Фикс

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

После этого:

```python
import torch
print(torch.cuda.is_available())     # True
print(torch.version.cuda)            # "12.8"
print(torch.cuda.get_device_name(0)) # "NVIDIA GeForce RTX 5070 Laptop GPU"
```

---

## Bash на Windows не запускает .venv\Scripts\python.exe

### Симптом

```bash
$ bash scripts/01_train_all.sh
.venv/Scripts/python.exe: cannot execute binary file: Exec format error
```

### Причина

WSL bash — Linux окружение, не может выполнять Windows .exe.

### Фикс

Используйте PowerShell версию: `scripts/01_train_all.ps1`

```powershell
.\scripts\01_train_all.ps1
```

Или, если нужен bash, активируйте venv через `Scripts/activate.bat` в Git Bash вместо WSL.

---

## Кириллический путь даёт моджибейк в stdout (Windows)

### Симптом

```
C:\Users\h%"h%W%h%h%$%h%U%h%]%h%U%d%\uhd-gmail-public\
```

вместо

```
C:\Users\Владимир\uhd-gmail-public\
```

### Причина

Default console codepage = cp1251, а Python пишет UTF-8.

### Фикс

В PowerShell:

```powershell
chcp 65001
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
```

Или добавьте в `$PROFILE`:

```powershell
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
```

⚠️ Скрипты **работают** независимо от моджибейка — проблема только косметическая.

---

## GPU index mismatch

### Симптом

При тренировке через `01_train_all.sh` без override:

```
RuntimeError: CUDA error: invalid device ordinal
```

### Причина

`config_color_multirun.yaml` назначает каждой `parallel_set` свой GPU (gpu: 0–4),
рассчитанные на кластер. У нас одна карта.

### Фикс

`scripts/01_train_all.sh` уже форсит `${SET}.gpu=0`:

```bash
for SET in subject1-2 subject1-3 subject2-1 ... subject3-4; do
    python _run_trainer.py "${SET}.gpu=0" "parallel_sets=${SET}"
done
```

---

## Оценка: subject3 двойная minimally overt → перевешивание

### Симптом

При наивной агрегации `mean over all 10 sessions` subject3 имеет 2 minimally-overt
сессии и они "тянут" среднее в обе стороны.

### Фикс

`scripts/05_aggregate_results.py` делает per-subject-first aggregation:

```python
by_cond_subj = defaultdict(lambda: defaultdict(list))  # {condition: {subject: [session_results]}}
for r in rows:
    by_cond_subj[r.task][r.subject].append(r)

# Сначала среднее внутри субъекта
subj_means = {cond: {subj: mean(rs) for subj, rs in subjs.items()}
              for cond, subjs in by_cond_subj.items()}

# Потом среднее по 3 субъектам
overall = {cond: mean(subj_means[cond].values()) for cond in subj_means}
```

В выводе скрипт показывает обе агрегации: `[A] pool` (как в коде статьи) и `[B] subj-first` (как в тексте статьи).

---

## Tensor shape для EEGNet input

### Симптом

```
RuntimeError: Expected 4-dimensional input for 4-dimensional weight [16, 1, 1, 30],
but got 3-dimensional input of size [128, 320] instead
```

### Причина

EEGNet ожидает `(B, 1, 128, 320)` — 4D. Если из npy/pt падает 3D, то Conv2d падает.

### Фикс

`scripts/03_make_pt_files.py` делает правильный unsqueeze:

```python
# (128, 1600) → reshape (128, 5, 320) → mean(axis=1) → (128, 320)
trial_avg = npy.reshape(128, 5, 320).mean(axis=1)
# unsqueeze дважды → (1, 1, 128, 320)
torch.save(torch.from_numpy(trial_avg)[None, None], "0.pt")
```

В оригинале было `[None]` — давало `(1, 128, 320)`, что не подходит для EEGNet.

---

## Hydra version_base UserWarning

### Симптом

```
UserWarning: The version_base parameter is not specified.
Please specify a compatibility version level, or None.
Will assume defaults for version 1.1
```

### Причина

Hydra 1.3 ожидает явно указанный `version_base` в `@hydra.main(...)` декораторе.

### Фикс

Безобидно. Можно игнорировать. Если хочется чистого вывода — добавить:

```python
@hydra.main(version_base="1.3", config_path="../configs/trainer", config_name="config_color")
def main(cfg):
    ...
```

---

## OpenNeuro download через .openneurorc.json

### Симптом

```
openneuro download ds007591 data
Error: API key required
```

### Фикс

Сгенерируйте ключ на https://openneuro.org/keygen и добавьте:

```json
// ~/.openneurorc.json (Linux/macOS)
// или: %USERPROFILE%/.openneurorc.json (Windows)
{
  "apikey": "your-api-key-here"
}
```

---

## Ещё открытые задачи (для следующего захода)

1. **Численно подтвердить NLMS mismatch** — см. quick diagnostic выше.
2. **Запустить препроцессинг через `DatasetUHD.preproc`** напрямую и пересоздать pt-файлы. Сравнить с текущими.
3. **Прогнать одну сессию на Python 3.11 + torch 2.5 + не-Blackwell GPU** — исключить hardware factor.
4. **Связаться с авторами** статьи — возможно, internal config отличается от public.
5. **Попробовать EEGNeX / ATCNet / Conformer** — если EEGNet даже после фиксов не дотянет до paper.
