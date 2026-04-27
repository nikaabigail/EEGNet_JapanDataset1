"""
Aggregate offline decoding results by condition (overt / minimally overt / covert)
to reproduce Table 1 from Sato et al. 2024 (bioRxiv 2024.05.09.591996).

Paper metric (Table 1):
  - "balanced accuracy was used to evaluate the performance of the decoding model"
  - Loaded by plot_figures/plot_accs.py::get_on_off_accs from offline_balanced_accs.npy
  - Aggregated by plot_figures/plot_accs.py::plot_accs_save as:
      per-session: mean across 10 CV folds
      per-condition: mean across sessions in that condition (ALL sessions, pooled)

We report TWO aggregations for every metric:

  [A] Paper-CODE style (matches plot_accs.py exactly):
      pool all sessions in a task → per-fold mean → mean across folds
      (= simple mean of 10 per-fold means across all sessions of that condition)

  [B] Paper-TEXT style (per-subject first, then across 3 subjects):
      per-session mean over 10 folds → per-subject mean over sessions → mean across subjects
      Respects "Avg accuracy (3 subjects)" wording in Table 1.

Both are shown; expect them to differ by 1-3 pp because subject3 has 2
minimally-overt sessions (20230523_idx2 + 20230524_idx2).

Reference numbers from paper Table 1 (EEGNet):
  Overt            94.6%
  Minimally overt  94.9%
  Covert           91.1%

Expects evaluate_accs.py (step 4) to have already saved:
  data/{subject}/{date}/config_color_backup_{YYMMDD}_{sub_idx}_EEGNet/
    offline_accs.npy                    # plain acc per CV fold (legacy)
    offline_balanced_accs.npy           # balanced_acc per CV fold (Sato 2024 Table 1 metric)
    online_accs.npy, online_balanced_accs.npy
    accs_dict.pkl, online_balanced_accs_dict.pkl

Usage: uv run python scripts/05_aggregate_results.py
"""

import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

DATA_ROOT = Path("data")

DATA_TUPLE = [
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

MODEL = "EEGNet"

# plot_accs.py uses online_accs_dict["zscore_mean"][topk-1] with topk=4
ONLINE_ENSEMBLE_METHOD = "zscore_mean"
ONLINE_BAL_ENSEMBLE_METHOD = "mean"  # plot_accs.py uses "mean" for balanced ensemble
ONLINE_TOPK = 4  # indexing: topk - 1 = 3

PAPER_TABLE1 = {
    "overt": 94.6,
    "minimally overt": 94.9,
    "covert": 91.1,
}


def get_task(subject, date, sub_idx):
    meta_path = DATA_ROOT / subject / date / "metadata.json"
    with open(meta_path, encoding="utf-8") as f:
        metadata = json.load(f)
    return metadata[f"backup_calibrated_{sub_idx}"]["task"]


def load_session_metrics(model_dir):
    """Return dict of per-session metrics, all in %:
      offline_acc (per-fold array, plain)
      offline_balanced_acc (per-fold array, balanced — Sato 2024 Table 1)
      online_acc_ensemble (scalar, zscore_mean @ topk=4, plain)
      online_bal_ensemble (scalar, mean @ topk=4, balanced)
      online_single_acc (per-fold array, plain)
      online_single_bal (per-fold array, balanced)
    or None if the required files are missing.
    """
    off_plain_path = model_dir / "offline_accs.npy"
    off_bal_path = model_dir / "offline_balanced_accs.npy"
    if not off_plain_path.exists():
        return None

    out = {}
    out["offline_acc"] = np.load(str(off_plain_path)) * 100  # (10,)
    if off_bal_path.exists():
        out["offline_balanced_acc"] = np.load(str(off_bal_path)) * 100
    else:
        out["offline_balanced_acc"] = None  # older runs without balanced tracking

    on_plain_path = model_dir / "online_accs.npy"
    if on_plain_path.exists():
        out["online_single_acc"] = np.load(str(on_plain_path)) * 100
    else:
        out["online_single_acc"] = None
    on_bal_path = model_dir / "online_balanced_accs.npy"
    if on_bal_path.exists():
        out["online_single_bal"] = np.load(str(on_bal_path)) * 100
    else:
        out["online_single_bal"] = None

    # Ensemble (paper uses fixed method + topk=4, NOT argmax-best-method)
    out["online_acc_ensemble"] = None
    accs_dict_path = model_dir / "accs_dict.pkl"
    if accs_dict_path.exists():
        with open(accs_dict_path, "rb") as f:
            accs_dict = pickle.load(f)
        if ONLINE_ENSEMBLE_METHOD in accs_dict:
            out["online_acc_ensemble"] = accs_dict[ONLINE_ENSEMBLE_METHOD][ONLINE_TOPK - 1] * 100

    out["online_bal_ensemble"] = None
    bal_dict_path = model_dir / "online_balanced_accs_dict.pkl"
    if bal_dict_path.exists():
        with open(bal_dict_path, "rb") as f:
            bal_dict = pickle.load(f)
        if ONLINE_BAL_ENSEMBLE_METHOD in bal_dict:
            out["online_bal_ensemble"] = (
                bal_dict[ONLINE_BAL_ENSEMBLE_METHOD][ONLINE_TOPK - 1] * 100
            )

    return out


def aggregate_paper_code_style(per_session_fold_arrays):
    """Paper's plot_accs.py logic for offline metric:
      - per_session_fold_arrays: list of (10,) arrays, one per session in the task
      - concat vertically → (n_sessions, 10)
      - .mean(axis=0) over sessions → (10,)  (= per-fold mean across pooled sessions)
      - .mean() over folds → scalar
    """
    if not per_session_fold_arrays:
        return None
    arr = np.vstack(per_session_fold_arrays)  # (n_sessions, 10)
    return arr.mean(axis=0).mean()


def aggregate_paper_text_style(session_info):
    """Per-subject-first, then across 3 subjects.
      session_info: list of (subject, (10,) fold_array)
    """
    per_subj = defaultdict(list)
    for subj, fold_arr in session_info:
        per_subj[subj].append(fold_arr.mean())  # per-session mean first
    if not per_subj:
        return None
    subj_means = [np.mean(v) for v in per_subj.values()]
    return float(np.mean(subj_means))


def aggregate_scalar_per_subject(session_info):
    """For already-scalar per-session metrics (e.g. ensemble@topk=4)."""
    per_subj = defaultdict(list)
    for subj, val in session_info:
        if val is None:
            continue
        per_subj[subj].append(val)
    if not per_subj:
        return None
    subj_means = [np.mean(v) for v in per_subj.values()]
    return float(np.mean(subj_means))


def aggregate_scalar_pooled(scalars):
    """Mean over all sessions pooled (paper-code style for scalars)."""
    scalars = [s for s in scalars if s is not None]
    if not scalars:
        return None
    return float(np.mean(scalars))


def main():
    # condition → list of dicts: {subject, metrics}
    by_condition = defaultdict(list)
    missing = []

    print("=" * 78)
    print(f"Offline Decoding Performance ({MODEL}) — Sato 2024 reproduction")
    print("=" * 78)

    for date, sub_idx, subject in DATA_TUPLE:
        short_date = date[2:]
        model_dir = (
            DATA_ROOT
            / subject
            / date
            / f"config_color_backup_{short_date}_{sub_idx}_{MODEL}"
        )
        task = get_task(subject, date, sub_idx)
        metrics = load_session_metrics(model_dir)
        if metrics is None:
            print(f"  [MISSING] {model_dir} ({task})")
            missing.append(model_dir)
            continue
        by_condition[task].append(
            {"subject": subject, "date": date, "sub_idx": sub_idx, **metrics}
        )

        bal_mean = (
            f"{metrics['offline_balanced_acc'].mean():.1f}"
            if metrics["offline_balanced_acc"] is not None
            else "n/a"
        )
        ens_bal = (
            f"{metrics['online_bal_ensemble']:.1f}"
            if metrics["online_bal_ensemble"] is not None
            else "n/a"
        )
        print(
            f"  {subject} {date} idx={sub_idx} {task:<16s}"
            f"  off_acc={metrics['offline_acc'].mean():.1f}"
            f"  off_bal={bal_mean}"
            f"  on_bal_ens@top4={ens_bal}"
        )

    if missing:
        print(f"\n{len(missing)} session(s) missing. Run steps 2-4 first.\n")

    print()
    print("=" * 78)
    print("AGGREGATED RESULTS")
    print("=" * 78)

    header_fmt = "{:<18} | {:>10} {:>10} | {:>10} {:>10} | {:>10}"
    print(
        header_fmt.format(
            "Condition",
            "off_acc[A]",
            "off_acc[B]",
            "off_bal[A]",
            "off_bal[B]",
            "Paper",
        )
    )
    print(
        header_fmt.format(
            "", "(pool)", "(subj)", "(pool)", "(subj)", "Table 1"
        )
    )
    print("-" * 78)

    for cond in ["overt", "minimally overt", "covert"]:
        sessions = by_condition.get(cond, [])
        if not sessions:
            print(f"{cond:<18} | {'--':>10} {'--':>10} | {'--':>10} {'--':>10}")
            continue

        # [A] paper-code style (session-pooled)
        off_plain_arrs = [s["offline_acc"] for s in sessions]
        off_bal_arrs = [s["offline_balanced_acc"] for s in sessions if s["offline_balanced_acc"] is not None]

        off_plain_pool = aggregate_paper_code_style(off_plain_arrs)
        off_bal_pool = aggregate_paper_code_style(off_bal_arrs) if off_bal_arrs else None

        # [B] paper-text style (per-subject first)
        off_plain_subj = aggregate_paper_text_style(
            [(s["subject"], s["offline_acc"]) for s in sessions]
        )
        off_bal_subj = aggregate_paper_text_style(
            [
                (s["subject"], s["offline_balanced_acc"])
                for s in sessions
                if s["offline_balanced_acc"] is not None
            ]
        )

        def fmt(v):
            return f"{v:.1f}" if v is not None else "  n/a"

        print(
            header_fmt.format(
                cond,
                fmt(off_plain_pool),
                fmt(off_plain_subj),
                fmt(off_bal_pool),
                fmt(off_bal_subj),
                f"{PAPER_TABLE1[cond]:.1f}",
            )
        )

    print("-" * 78)
    print("[A] = pool all sessions (plot_accs.py code style)")
    print("[B] = per-subject-first, then across subjects (paper text: '3 subjects')")
    print("off_acc  = plain accuracy (legacy metric, not paper's Table 1 metric)")
    print("off_bal  = balanced_accuracy (Sato 2024 Table 1 metric)")
    print()

    # Online ensemble too (paper Table 2-ish)
    print("=" * 78)
    print("ONLINE ENSEMBLE (paper: zscore_mean @ topk=4 plain, mean @ topk=4 balanced)")
    print("=" * 78)
    on_header = "{:<18} | {:>12} {:>12} | {:>12} {:>12}"
    print(
        on_header.format(
            "Condition", "on_acc[pool]", "on_acc[subj]", "on_bal[pool]", "on_bal[subj]"
        )
    )
    print("-" * 78)
    for cond in ["overt", "minimally overt", "covert"]:
        sessions = by_condition.get(cond, [])
        if not sessions:
            continue
        on_pool = aggregate_scalar_pooled([s["online_acc_ensemble"] for s in sessions])
        on_subj = aggregate_scalar_per_subject(
            [(s["subject"], s["online_acc_ensemble"]) for s in sessions]
        )
        on_bal_pool = aggregate_scalar_pooled(
            [s["online_bal_ensemble"] for s in sessions]
        )
        on_bal_subj = aggregate_scalar_per_subject(
            [(s["subject"], s["online_bal_ensemble"]) for s in sessions]
        )

        def fmt(v):
            return f"{v:.1f}" if v is not None else "  n/a"

        print(
            on_header.format(
                cond, fmt(on_pool), fmt(on_subj), fmt(on_bal_pool), fmt(on_bal_subj)
            )
        )
    print()


if __name__ == "__main__":
    main()
