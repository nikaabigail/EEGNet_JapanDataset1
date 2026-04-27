# Run Steps 2-5 sequentially using the repo-local .venv.
# Run from repo root:
#   powershell -ExecutionPolicy Bypass -File scripts\02_05_run_all.ps1

# NOTE: NOT using $ErrorActionPreference = "Stop" — in PS 5.1 the outer
# `2>&1 | Tee-Object` invocation wraps each stderr line from python.exe as a
# NativeCommandError. With Stop, a harmless torch UserWarning becomes fatal.
# We rely on explicit $LASTEXITCODE checks after every step instead.
$ErrorActionPreference = "Continue"

$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Error "Python not found at $py" -ErrorAction Stop
    exit 1
}

$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"

Write-Host "=============================="
Write-Host "Step 2: copy weights"
Write-Host "=============================="
& $py -u scripts\02_copy_weights.py
if ($LASTEXITCODE -ne 0) { Write-Error "Step 2 failed"; exit $LASTEXITCODE }

Write-Host ""
Write-Host "=============================="
Write-Host "Step 3: make .pt files"
Write-Host "=============================="
& $py -u scripts\03_make_pt_files.py
if ($LASTEXITCODE -ne 0) { Write-Error "Step 3 failed"; exit $LASTEXITCODE }

Write-Host ""
Write-Host "=============================="
Write-Host "Step 4: ensemble evaluation"
Write-Host "=============================="
& $py -u scripts\04_evaluate_eegnet_only.py
if ($LASTEXITCODE -ne 0) { Write-Error "Step 4 failed"; exit $LASTEXITCODE }

Write-Host ""
Write-Host "=============================="
Write-Host "Step 5: aggregate results"
Write-Host "=============================="
& $py -u scripts\05_aggregate_results.py
if ($LASTEXITCODE -ne 0) { Write-Error "Step 5 failed"; exit $LASTEXITCODE }

Write-Host ""
Write-Host "=============================="
Write-Host "Done!"
Write-Host "=============================="
