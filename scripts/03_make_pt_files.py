"""
Convert per-trial preprocessed npy files (128, 1600) from eeg_after_preproc_wo_avg/
to trial-averaged pt tensors (1, 128, 320) in eeg_after_preproc/.

This is the missing step between make_preproc_files.py and evaluate_accs.py.

The npy files have shape (n_ch, 1600) = channels x (5 reps x 320 samples).
We reshape to (n_ch, 5, 320), average over the 5 repetitions -> (n_ch, 320),
then save as torch tensor (1, 1, n_ch, 320) — matching EEGNet input (batch, 1, channels, time).

Also does the same for emg_after_preproc_wo_avg -> emg_after_preproc
and eeg_wo_adapt_filt -> eeg_after_preproc_wo_adapt_filt.

Usage: uv run python scripts/03_make_pt_files.py
"""

from pathlib import Path

import numpy as np
import torch
from natsort import natsorted

DATA_ROOT = Path("data")
N_REPS = 5
SAMPLES_PER_REP = 320


def convert_dir(src_base: str, dst_base: str, n_ch: int | None = None):
    """Convert all npy files in src dirs to averaged pt files in dst dirs."""
    for src_dir in sorted(DATA_ROOT.rglob(src_base)):
        if not src_dir.is_dir():
            continue
        # src_dir like: data/subject1/20230511/eeg_after_preproc_wo_avg/20230511_backup_online_1
        for session_dir in sorted(src_dir.iterdir()):
            if not session_dir.is_dir():
                continue
            npy_files = natsorted(list(session_dir.glob("*.npy")))
            if not npy_files:
                continue

            # Create destination directory
            dst_dir = Path(str(session_dir).replace(src_base, dst_base))
            dst_dir.mkdir(parents=True, exist_ok=True)

            for npy_path in npy_files:
                data = np.load(str(npy_path))  # (n_ch, 1600) or (n_ch, 1600)
                if n_ch is not None:
                    data = data[:n_ch]

                # Take last N_REPS * SAMPLES_PER_REP samples
                total_samples = N_REPS * SAMPLES_PER_REP
                data = data[:, -total_samples:]  # (n_ch, 1600)

                # Reshape and average
                data = data.reshape(data.shape[0], N_REPS, SAMPLES_PER_REP)  # (n_ch, 5, 320)
                data_avg = data.mean(axis=1)  # (n_ch, 320)

                # Save as tensor (1, 1, n_ch, 320) — batch=1, conv_ch=1, EEG_ch, time
                # eval_accs.py feeds this directly to EEGNet which expects (batch, 1, n_ch, T)
                tensor = torch.from_numpy(data_avg).float().unsqueeze(0).unsqueeze(0)
                pt_path = dst_dir / npy_path.name.replace(".npy", ".pt")
                torch.save(tensor, str(pt_path))

            print(f"  {session_dir.name}: {len(npy_files)} files -> {dst_dir}")


def main():
    print("Converting EEG after preproc (with adaptive filter)...")
    convert_dir("eeg_after_preproc_wo_avg", "eeg_after_preproc")

    print("\nConverting EEG after preproc (without adaptive filter)...")
    convert_dir("eeg_wo_adapt_filt_wo_avg", "eeg_after_preproc_wo_adapt_filt")

    print("\nConverting EMG after preproc...")
    convert_dir("emg_after_preproc_wo_avg", "emg_after_preproc")

    print("\nDone! All pt files created.")


if __name__ == "__main__":
    main()
