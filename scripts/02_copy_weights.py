"""
Copy trained model weights from outputs/ to data/ in the format expected by evaluate_accs.py.

Expected target layout:
  data/{subject}/{date}/config_color_backup_{YYMMDD}_{sub_idx}_EEGNet/
    model_weight_config_color_N5_cv{0..9}.pth
    loss_val_config_color_avg5.npy
    loss_tr_config_color_avg5.npy
    acc_val_config_color_avg5.npy
    acc_tr_config_color_avg5.npy

Usage: uv run python scripts/02_copy_weights.py
"""

import json
import shutil
from pathlib import Path

from natsort import natsorted

DATA_ROOT = Path("data")
OUTPUTS_ROOT = Path("outputs")

# Mapping: parallel_set -> (subject, date, sub_idx)
PARALLEL_SETS = {
    "subject1-1": ("subject1", "20230511", 1),
    "subject1-2": ("subject1", "20230529", 1),
    "subject1-3": ("subject1", "20230529", 2),
    "subject2-1": ("subject2", "20230512", 1),
    "subject2-2": ("subject2", "20230512", 2),
    "subject2-3": ("subject2", "20230516", 1),
    "subject3-1": ("subject3", "20230523", 1),
    "subject3-2": ("subject3", "20230523", 2),
    "subject3-3": ("subject3", "20230524", 1),
    "subject3-4": ("subject3", "20230524", 2),
}

MODEL_NAME = "EEGNet"


def find_output_dir(parallel_set: str) -> Path | None:
    """Find the hydra output directory for a given parallel_set."""
    candidates = []
    for date_dir in sorted(OUTPUTS_ROOT.iterdir()):
        if not date_dir.is_dir():
            continue
        for time_dir in sorted(date_dir.iterdir()):
            if not time_dir.is_dir():
                continue
            overrides_file = time_dir / ".hydra" / "overrides.yaml"
            if overrides_file.exists():
                content = overrides_file.read_text()
                if f"parallel_sets={parallel_set}" in content:
                    # Check it actually has model weights
                    if list(time_dir.glob("model_weight_*.pth")):
                        candidates.append(time_dir)
    if candidates:
        return candidates[-1]  # most recent
    return None


def main():
    for pset, (subject, date, sub_idx) in PARALLEL_SETS.items():
        src_dir = find_output_dir(pset)
        if src_dir is None:
            print(f"SKIP {pset}: no trained output found in outputs/")
            continue

        short_date = date[2:]  # 20230511 -> 230511
        dst_dir = DATA_ROOT / subject / date / f"config_color_backup_{short_date}_{sub_idx}_{MODEL_NAME}"
        dst_dir.mkdir(parents=True, exist_ok=True)

        # Copy model weights
        copied = 0
        for src_file in natsorted(src_dir.glob("model_weight_*.pth")):
            dst_file = dst_dir / src_file.name
            shutil.copy2(src_file, dst_file)
            copied += 1

        # Copy metric arrays
        # NOTE: bal_acc_val_*.npy / bal_acc_tr_*.npy are the Sato 2024 Table 1
        # metric (balanced_accuracy). eval_accs.py falls back to plain accuracy
        # if these aren't present, so forgetting them silently gives wrong
        # off_bal numbers (equal to off_acc).
        for pattern in [
            "loss_val_*.npy",
            "loss_tr_*.npy",
            "acc_val_*.npy",
            "acc_tr_*.npy",
            "bal_acc_val_*.npy",
            "bal_acc_tr_*.npy",
        ]:
            for src_file in src_dir.glob(pattern):
                shutil.copy2(src_file, dst_dir / src_file.name)

        print(f"OK {pset} -> {dst_dir} ({copied} weights)")

    print("\nDone! All weights copied.")


if __name__ == "__main__":
    main()
