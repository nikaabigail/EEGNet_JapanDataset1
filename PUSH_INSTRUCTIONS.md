# Инструкции по пушу на GitHub

Этот файл — пошаговая инструкция как залить готовый репозиторий на ваш GitHub
[`https://github.com/nikaabigail/EEGNet_JapanDataset1`](https://github.com/nikaabigail/EEGNet_JapanDataset1).

---

## Шаг 0: Создать пустой репозиторий на GitHub

1. Откройте https://github.com/new
2. Repository name: `EEGNet_JapanDataset1`
3. **НЕ** ставьте галочки "Add README", "Add .gitignore", "Choose a license" — у нас уже всё есть
4. Visibility — Public (рекомендую)
5. Нажмите **Create repository**

GitHub покажет инструкцию вида "…or push an existing repository from the command line" — мы как раз это сделаем.

---

## Шаг 1: Открыть PowerShell в папке проекта

```powershell
cd C:\Users\Владимир\uhd-gmail-public\EEGNet_JapanDataset1
```

Проверьте, что вы внутри:

```powershell
ls
# Должно показать: README.md, LICENSE, docs/, scripts/, weights/, ...
```

---

## Шаг 2: Инициализировать git

```powershell
git init
git branch -M main
```

Проверьте, что ваше имя/email настроены:

```powershell
git config user.name
git config user.email

# Если пусто — установите:
git config --global user.name "nika"
git config --global user.email "nikaabigail316@gmail.com"
```

---

## Шаг 3: Подключить remote

```powershell
git remote add origin https://github.com/nikaabigail/EEGNet_JapanDataset1.git
git remote -v
# origin  https://github.com/nikaabigail/EEGNet_JapanDataset1.git (fetch)
# origin  https://github.com/nikaabigail/EEGNet_JapanDataset1.git (push)
```

---

## Шаг 4: Первый коммит

```powershell
git add .
git status
```

Убедитесь, что в `git status` нет случайных больших файлов.
Должны быть включены: `README.md`, `LICENSE`, `pyproject.toml`, `requirements.txt`,
все из `docs/`, `scripts/`, `configs/`, `uhd_eeg/`, `plot_figures/`, `bids/`, `tests/`,
`weights/` (~6 МБ), `results/`, `.gitignore`, `.gitattributes`.

Должны быть **исключены** (через .gitignore): `__pycache__/`, `outputs/`, `data/sub-*/`,
`*.npy` в data/eeg_*_wo_avg/, `*.pt`, и так далее.

```powershell
git commit -m "Initial commit: full reproduction package for Sato 2024 EEGNet decoding

- Code: EEGNet, DatasetUHD, NLMS preprocessing, Hydra trainer (from arayabrain/uhd-gmail-public)
- 5 automation scripts (01_train_all → 05_aggregate_results)
- 100 trained EEGNet weights (10 sessions x 10 CV folds)
- Per-session and aggregated results CSV
- Full Russian documentation: INSTALL, PIPELINE, ARCHITECTURE, RESULTS, TROUBLESHOOTING

Reproduction status: 62.5/58.5/41.3% offline accuracy vs paper 94.6/94.9/91.1%.
See docs/RESULTS.md and docs/TROUBLESHOOTING.md for analysis of the gap."
```

---

## Шаг 5: Push

```powershell
git push -u origin main
```

GitHub попросит логин:
- **Username:** `nikaabigail` (ваш GitHub username)
- **Password:** *НЕ* пароль аккаунта, а **Personal Access Token** (PAT)

### Где взять PAT

1. https://github.com/settings/tokens
2. **Generate new token** → **Generate new token (classic)**
3. Note: `EEGNet_JapanDataset1 push`
4. Expiration: 90 days
5. Scopes: ☑ `repo` (полный доступ к private/public репозиториям)
6. **Generate token**
7. Скопируйте токен (он показывается один раз!) и используйте как пароль

### Альтернатива: SSH

Если у вас настроен SSH-ключ:

```powershell
git remote set-url origin git@github.com:nikaabigail/EEGNet_JapanDataset1.git
git push -u origin main
```

---

## Шаг 6: Проверить на GitHub

Откройте https://github.com/nikaabigail/EEGNet_JapanDataset1

Должны увидеть:
- README.md рендерится с шапкой и таблицей результатов
- 100 weights/.../*.pth файлов в `weights/`
- Документацию в `docs/`
- Скрипты в `scripts/`

---

## Размер репозитория после push

Ожидаемый размер: **~75 МБ** (в основном веса + код + документация).
Это **в пределах** GitHub limits (recommended <1 GB, max 100 MB per file — у нас файлы по ~50 КБ).

Git LFS **не нужен** — все файлы влезают в обычный git.

---

## Если что-то пошло не так

### Push отвергнут (rejected)

Если на GitHub что-то уже было (например, README создался автоматически):

```powershell
git pull origin main --rebase --allow-unrelated-histories
git push origin main
```

### Файл слишком большой (>100 МБ)

```
remote: error: File X is 105.00 MB; this exceeds GitHub's file size limit of 100.00 MB
```

У нас таких файлов **нет** (все .pth по ~50 КБ), но если вдруг — нужен Git LFS:

```powershell
git lfs install
git lfs track "*.pth"
git add .gitattributes
git commit -m "Track *.pth via Git LFS"
git push origin main
```

⚠️ Бесплатный аккаунт GitHub: 1 ГБ хранилища LFS + 1 ГБ трафика/мес. У нас 6 МБ — точно хватит.

### Кириллица в commit message ломается

```powershell
$env:LC_ALL = "ru_RU.UTF-8"
git config --global i18n.commitEncoding utf-8
git config --global i18n.logOutputEncoding utf-8
```

### "fatal: not in a git repository"

Вы не в той папке. Проверьте:

```powershell
pwd
# должно быть: C:\Users\Владимир\uhd-gmail-public\EEGNet_JapanDataset1
```

---

## После пуша

### Создать GitHub Release с тегом

```powershell
git tag -a v0.1.0 -m "v0.1.0 - первая публичная версия пакета воспроизведения"
git push origin v0.1.0
```

Затем на GitHub: **Releases → Draft a new release → выбрать тег v0.1.0**.
В description можно скопировать ключевую таблицу результатов.

### Добавить badges в README (опционально)

Уже есть в README.md:
- License (CC0)
- Python version
- PyTorch version
- Dataset (OpenNeuro ds007591)

### Обновить repository description на GitHub

В Settings репо:
- **Description**: "Воспроизведение Sato 2024: EEGNet декодирование речи из 128-канального ЭЭГ"
- **Website**: https://openneuro.org/datasets/ds007591
- **Topics**: `eeg`, `brain-computer-interface`, `deep-learning`, `pytorch`, `eegnet`, `speech-decoding`, `neuroscience`, `reproducibility`

---

## Что дальше

После пуша — см. `docs/TROUBLESHOOTING.md` для списка известных проблем
и `docs/RESULTS.md` для дальнейших экспериментов.
