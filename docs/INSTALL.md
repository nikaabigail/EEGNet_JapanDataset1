# Установка окружения

Пошаговая инструкция для воспроизведения. Тестировано на двух конфигурациях:

- **Windows 11** + RTX 5070 Laptop (Blackwell, sm_120) + Python 3.14 + torch 2.11+cu128 — наша основная.
- **Linux (Ubuntu 22.04)** + любая CUDA-карта + Python 3.11 + torch 2.5+cu124 — fallback, если Blackwell вас пугает.

---

## 1. Минимальные требования

| Компонент | Минимум | Рекомендуется |
|---|---|---|
| OS | Windows 11 / Ubuntu 22.04 / macOS 14 | Linux |
| Python | 3.11 | 3.11 (3.14 работает, см. ниже) |
| RAM | 16 ГБ | 32 ГБ |
| GPU | любой CUDA / MPS / CPU | RTX 30/40/50 серии |
| VRAM | 4 ГБ (модель крошечная) | 8 ГБ+ |
| Диск | 50 ГБ | 100 ГБ (если хранить препроцессированные данные) |
| CUDA | 12.4+ | 12.8 (для Blackwell обязательно) |

EEGNet — **очень маленькая** модель (~12K параметров), даже Pascal-эпоха GPU справится.
Узкое место — пропускная способность диска при чтении препроцессированных npy.

---

## 2. Установка Python и менеджера зависимостей

### Вариант A: uv (рекомендую — быстрее в 10×, чем pip)

```bash
# Linux/macOS
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows PowerShell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Вариант B: классический venv + pip

```bash
python3.11 -m venv .venv
source .venv/bin/activate           # Linux/macOS
.\.venv\Scripts\Activate.ps1        # Windows PowerShell
pip install --upgrade pip
```

---

## 3. Клонирование

```bash
git clone https://github.com/nikaabigail/EEGNet_JapanDataset1.git
cd EEGNet_JapanDataset1
```

---

## 4. Установка зависимостей

### С uv (рекомендую)

```bash
uv sync
```

Это создаст `.venv/`, поставит `pyproject.toml` целиком (mne, torch, hydra-core, padasip, pyriemann и т.д.).

### С pip

```bash
pip install -r requirements.txt
pip install -e .   # установить пакет uhd_eeg в режиме development
```

---

## 5. Установка PyTorch для GPU

`requirements.txt` ставит CPU-версию торча. Чтобы тренироваться на GPU, нужно поставить версию для вашей CUDA.

### Для RTX 50xx (Blackwell, sm_120) — нужно cu128

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

> ⚠️ cu124 wheels не существуют для Blackwell — обязательно cu128 или новее. Проверьте архитектуру:
> ```bash
> nvidia-smi --query-gpu=compute_cap --format=csv
> # должно быть 12.0 или выше
> ```

### Для RTX 30xx/40xx — cu124 (стабильнее)

```bash
pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu124
```

### Проверка

```python
import torch
print(torch.cuda.is_available())       # True
print(torch.cuda.get_device_name(0))   # "NVIDIA GeForce RTX 5070 Laptop GPU"
print(torch.version.cuda)              # "12.8"
```

---

## 6. Скачивание датасета OpenNeuro ds007591

### Установка CLI

```bash
# Через npm
npm install -g @openneuro/cli

# Или через Deno (рекомендую — быстрее)
curl -fsSL https://deno.land/install.sh | sh
deno install -Agf jsr:@openneuro/cli
```

### Скачивание (~5 ГБ)

```bash
mkdir -p data
openneuro download ds007591 data
```

После скачивания должно появиться:

```
data/
├── sub-1/ses-20230511/eeg/sub-1_ses-20230511_task-*_acq-*_run-*_eeg.edf
├── sub-1/ses-20230529/eeg/...
├── sub-2/ses-20230512/eeg/...
├── sub-2/ses-20230516/eeg/...
├── sub-3/ses-20230523/eeg/...
├── sub-3/ses-20230524/eeg/...
├── dataset_description.json
├── participants.tsv
└── ...
```

Всего **21 EDF-файл** + соответствующие events.tsv, channels.tsv.

---

## 7. Извлечение эпох из BIDS

Это конвертирует EDF → per-trial .npy формы `(139, 2880)`:

```bash
uv run python bids/extract_from_bids.py
```

Создаст `data/subject{1,2,3}/<date>/eeg_margin_before_preproc/<date>_backup_{calibrated|online}_<idx>/N.npy`.

---

## 8. Препроцессинг для оценки

Создаёт препроцессированные npy `(128, 1600)` для всех сессий:

```bash
uv run python plot_figures/make_preproc_files.py
```

⚠️ Это занимает **~20 минут** на CPU и потребляет ~3 ГБ диска
(`eeg_after_preproc_wo_avg/`, `emg_after_preproc_wo_avg/`, `eeg_wo_adapt_filt_wo_avg/`).

---

## 9. (Опционально) Скопировать готовые веса

Если **не хотите 2-3 часа тренировать** — скопируйте веса из `weights/`:

```bash
# Linux/macOS
cp -r weights/* data/

# Windows PowerShell
robocopy weights data /E
```

После этого можно сразу прыгать к шагу 3 пайплайна (см. `docs/PIPELINE.md`).

---

## 10. Проверка установки

Запустите preflight — он проверит 8 этапов и оценит время полного прогона:

```bash
# Linux/macOS
PYTHONPATH=$PWD python scripts/preflight_check.py

# Windows PowerShell
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe -u scripts\preflight_check.py
```

Должно вывести 8× ✅ и оценку времени тренировки на вашем железе.

---

## 11. Грабли и обходы

### Python 3.14 + Hydra: argparse error

Hydra 1.3.x несовместим с argparse в Python 3.14 — падает на `version` action. Обход уже включён в `scripts/_run_trainer.py`:

```python
# monkey-patch argparse, чтобы Hydra не валилась на 'version' action
import argparse
_orig = argparse.ArgumentParser.add_argument
def _patched(self, *a, **kw):
    if kw.get("action") == "version" and "version" not in kw:
        kw["version"] = "0.0.0"
    return _orig(self, *a, **kw)
argparse.ArgumentParser.add_argument = _patched
```

Если запускаете `trainer.py` напрямую — используйте `_run_trainer.py` как обёртку.

### Кириллический путь (Windows)

Путь типа `C:\Users\Владимир\` приводит к моджибейку в stdout (cp1251), но скрипты работают.
Если хотите чистый stdout — поставьте:

```powershell
$env:PYTHONIOENCODING = "utf-8"
chcp 65001
```

### nvidia-smi не на PATH (Windows)

Добавьте `C:\Windows\System32\` в PATH или используйте полный путь
`C:\Windows\System32\nvidia-smi.exe`.

### Bash на Windows не запускает .venv\Scripts\python.exe

WSL bash не может запустить Windows-`.exe`. Используйте PowerShell для всех скриптов
с `.venv\`. Скрипты `01_train_all.ps1` и `02_05_run_all.ps1` написаны под PowerShell.

### Hydra version_base UserWarning

```
The version_base parameter is not specified.
```

Это безобидное предупреждение от Hydra 1.3, можно игнорировать.

---

## 12. Создание .env (опционально, для разработчиков)

Если планируете BIDS-конвертацию из сырых данных или загрузку на OpenNeuro:

```bash
# .env в корне репо
PARTICIPAT_MAPPING_PATH=/path/to/participant_mapping_gmail.json
RAW_ROOT=/path/to/nas/raw_data
BIDS_ROOT=/path/to/nas/bids_output
OPENNEURO_API_KEY=your_api_key
```

Без этого можно прекрасно жить — `.env` нужен только для внутренних скриптов
(`bids/convert_*.py`, `bids/upload_to_openneuro.py`).

---

Готово. Дальше — [PIPELINE.md](PIPELINE.md).
