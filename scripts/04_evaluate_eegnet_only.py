"""
Evaluate only EEGNet models (not LSTM, CovTanSVM, etc.)
This is a simplified version of plot_figures/evaluate_accs.py

Usage: uv run python scripts/04_evaluate_eegnet_only.py
"""

import torch
from tqdm import tqdm

from plot_figures.src.eval_accs import eval_ensemble_save

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def main() -> None:
    data_tuple = [
        ("20230511", 1, "subject1"),
        ("20230529", 1, "subject1"),
        ("20230529", 2, "subject1"),
        ("20230512", 1, "subject2"),
        ("20230512", 2, "subject2"),
        ("20230516", 1, "subject2"),
        ("20230523", 1, "subject3"),
        ("20230523", 2, "subject3"),
        ("20230524", 1, "subject3"),
        ("20230524", 2, "subject3"),
    ]
    # Only EEGNet — the only model we trained
    models = ["EEGNet"]

    for input_tuple in data_tuple:
        for model in tqdm(models):
            date, sub_idx, subject = input_tuple
            print(f"\nEvaluating {subject}/{date}/idx={sub_idx} with {model}...")
            eval_ensemble_save(date, sub_idx, subject, model, device=DEVICE)


if __name__ == "__main__":
    main()
