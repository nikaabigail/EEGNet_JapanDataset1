#!/usr/bin/env pwsh
# ============================================================
#  init_and_push.ps1
#  Полностью автоматизирует первый push на GitHub.
#  Использование (из папки EEGNet_JapanDataset1):
#    .\init_and_push.ps1
#  Перед запуском:
#    1. Создать пустой репо https://github.com/nikaabigail/EEGNet_JapanDataset1
#    2. Сгенерировать GitHub PAT (https://github.com/settings/tokens)
#    3. Иметь под рукой логин/токен для аутентификации
# ============================================================

$ErrorActionPreference = "Stop"

# UTF-8 для русских комментариев в коммитах
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  EEGNet JapanDataset1 — push на GitHub" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host ""

# Проверка что мы в правильной папке
if (-not (Test-Path "README.md") -or -not (Test-Path "weights")) {
    Write-Error "Скрипт должен запускаться из папки EEGNet_JapanDataset1, где лежат README.md и weights/"
    exit 1
}

# Чистим старый .git если он был создан в sandbox
if (Test-Path ".git") {
    Write-Host "[1/7] Удаляю старый .git/..." -ForegroundColor Yellow
    Remove-Item .git -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "[2/7] git init..." -ForegroundColor Yellow
git init -b main

Write-Host "[3/7] Настройка имени и почты..." -ForegroundColor Yellow
$existingName = git config user.name 2>$null
if (-not $existingName) {
    git config user.name "nika"
    git config user.email "nikaabigail316@gmail.com"
    Write-Host "    Установлены: nika / nikaabigail316@gmail.com" -ForegroundColor Gray
} else {
    Write-Host "    Уже настроены: $existingName" -ForegroundColor Gray
}

# Кодировка UTF-8 для коммит-сообщений
git config i18n.commitEncoding utf-8
git config i18n.logOutputEncoding utf-8

Write-Host "[4/7] git add ." -ForegroundColor Yellow
git add .

# Показать сводку что будет коммититься
Write-Host ""
Write-Host "    Файлов в индексе: $((git ls-files | Measure-Object).Count)" -ForegroundColor Gray
$totalSize = (git ls-files | ForEach-Object { (Get-Item $_).Length } | Measure-Object -Sum).Sum
Write-Host "    Общий размер: $([math]::Round($totalSize / 1MB, 2)) МБ" -ForegroundColor Gray

Write-Host ""
Write-Host "[5/7] Первый коммит..." -ForegroundColor Yellow
$commitMessage = @"
Initial commit: full reproduction package for Sato 2024 EEGNet decoding

- Code: EEGNet, DatasetUHD, NLMS preprocessing, Hydra trainer (from arayabrain/uhd-gmail-public)
- 5 automation scripts (01_train_all to 05_aggregate_results)
- 100 trained EEGNet weights (10 sessions x 10 CV folds)
- Per-session and aggregated results CSV
- Full Russian documentation: INSTALL, PIPELINE, ARCHITECTURE, RESULTS, TROUBLESHOOTING

Reproduction status: 62.5/58.5/41.3% offline accuracy vs paper 94.6/94.9/91.1%.
See docs/RESULTS.md and docs/TROUBLESHOOTING.md for analysis of the gap.
"@
git commit -m $commitMessage

Write-Host "[6/7] Подключаю remote origin..." -ForegroundColor Yellow
$existingRemote = git remote 2>$null
if ($existingRemote -contains "origin") {
    git remote set-url origin "https://github.com/nikaabigail/EEGNet_JapanDataset1.git"
    Write-Host "    Remote origin обновлён" -ForegroundColor Gray
} else {
    git remote add origin "https://github.com/nikaabigail/EEGNet_JapanDataset1.git"
    Write-Host "    Remote origin добавлен" -ForegroundColor Gray
}

Write-Host ""
Write-Host "[7/7] Push на GitHub..." -ForegroundColor Yellow
Write-Host "    При запросе:" -ForegroundColor Gray
Write-Host "      Username: nikaabigail" -ForegroundColor Gray
Write-Host "      Password: <ваш Personal Access Token>" -ForegroundColor Gray
Write-Host ""

git push -u origin main

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "==========================================================" -ForegroundColor Green
    Write-Host "  Готово! Репозиторий доступен по адресу:" -ForegroundColor Green
    Write-Host "  https://github.com/nikaabigail/EEGNet_JapanDataset1" -ForegroundColor Green
    Write-Host "==========================================================" -ForegroundColor Green
} else {
    Write-Host ""
    Write-Host "Push не прошёл. См. PUSH_INSTRUCTIONS.md → раздел 'Если что-то пошло не так'" -ForegroundColor Red
}
