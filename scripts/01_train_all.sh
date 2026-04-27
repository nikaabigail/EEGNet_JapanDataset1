#!/bin/bash
# Train EEGNet for all 10 calibration sessions (10-fold CV each)
# Run from repo root: bash scripts/01_train_all.sh
#
# IMPORTANT: Forces gpu=0 for all runs (single-GPU setup).
# The original config has gpu: 0-4 for multi-GPU clusters.
# We override each parallel_set's gpu field to 0.
#
# Already done: subject1-1
# Remaining: subject1-2, subject1-3, subject2-1..3, subject3-1..4

set -e

# Prefer an activated env's python; otherwise fall back to the repo's local .venv
# (works on Windows Git Bash and on Linux/macOS).
if command -v uv >/dev/null 2>&1; then
    PY=(uv run python)
elif [ -x ".venv/Scripts/python.exe" ]; then
    PY=("./.venv/Scripts/python.exe")
elif [ -x ".venv/bin/python" ]; then
    PY=("./.venv/bin/python")
elif command -v python >/dev/null 2>&1; then
    PY=(python)
else
    echo "ERROR: no python found (tried uv, .venv/Scripts/python.exe, .venv/bin/python, python on PATH)" >&2
    exit 1
fi
echo "Using: ${PY[*]}"

SETS=(
    "subject1-2"
    "subject1-3"
    "subject2-1"
    "subject2-2"
    "subject2-3"
    "subject3-1"
    "subject3-2"
    "subject3-3"
    "subject3-4"
)

for SET in "${SETS[@]}"; do
    echo "============================================"
    echo "Training: $SET  (gpu forced to 0)"
    echo "============================================"
    "${PY[@]}" uhd_eeg/trainers/trainer.py parallel_sets=$SET ${SET}.gpu=0
    echo "Done: $SET"
    echo ""
done

echo "All training complete!"
