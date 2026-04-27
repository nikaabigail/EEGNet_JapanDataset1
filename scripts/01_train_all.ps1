# Train EEGNet for all 10 calibration sessions (10-fold CV each).
# PowerShell version — uses the repo-local .venv\Scripts\python.exe directly.
# Run from repo root:
#   powershell -ExecutionPolicy Bypass -File scripts\01_train_all.ps1
# Or:
#   .\scripts\01_train_all.ps1

# NOTE: NOT using $ErrorActionPreference = "Stop" here on purpose.
# In Windows PowerShell 5.1, when a native exe (python.exe) writes to stderr
# AND the outer invocation redirects with 2>&1 | Tee-Object, each stderr line
# gets wrapped as a NativeCommandError. With ErrorActionPreference=Stop, that
# makes a harmless torch UserWarning fatal and kills the whole training loop
# before epoch 1. We rely on explicit $LASTEXITCODE checks below instead.
$ErrorActionPreference = "Continue"

# Pick python: prefer repo-local .venv, then uv, then python on PATH.
# Use -ErrorAction Stop locally for setup checks, since these failures must abort.
$py = $null
if (Test-Path ".\.venv\Scripts\python.exe") {
    $py = ".\.venv\Scripts\python.exe"
} elseif (Get-Command uv -ErrorAction SilentlyContinue) {
    $py = "uv"
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $py = "python"
} else {
    Write-Error "No python found (tried .venv\Scripts\python.exe, uv, python on PATH)" -ErrorAction Stop
    exit 1
}
Write-Host "Using: $py"

# Ensure the repo root is on PYTHONPATH so `import uhd_eeg` works.
# (The package isn't pip-installed into .venv; trainer.py is launched as a script.)
$env:PYTHONPATH = (Get-Location).Path
Write-Host "PYTHONPATH: $($env:PYTHONPATH)"

# Force UTF-8 stdout/stderr so torchinfo.summary's box-drawing chars don't
# crash on Russian-locale Windows consoles (cp1251).
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

# Unbuffered stdout/stderr so we see real-time progress through Tee-Object,
# not 8KB chunks. Without this, training may look "frozen" for minutes.
$env:PYTHONUNBUFFERED = "1"

$sets = @(
    "subject1-1",
    "subject1-2",
    "subject1-3",
    "subject2-1",
    "subject2-2",
    "subject2-3",
    "subject3-1",
    "subject3-2",
    "subject3-3",
    "subject3-4"
)

foreach ($set in $sets) {
    Write-Host "============================================"
    Write-Host "Training: $set  (gpu forced to 0)"
    Write-Host "============================================"
    if ($py -eq "uv") {
        & uv run python -u scripts/_run_trainer.py "parallel_sets=$set" "$set.gpu=0"
    } else {
        & $py -u scripts/_run_trainer.py "parallel_sets=$set" "$set.gpu=0"
    }
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Training failed for $set (exit code $LASTEXITCODE)"
        exit $LASTEXITCODE
    }
    Write-Host "Done: $set"
    Write-Host ""
}

Write-Host "All training complete!"
