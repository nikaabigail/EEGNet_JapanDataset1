"""
Preflight diagnostic — runs each stage of subject1-2 training with timing and flushing,
so we can see exactly where the "freeze" is (if any).

Usage (from repo root):
    $env:PYTHONPATH = (Get-Location).Path
    .\.venv\Scripts\python.exe -u scripts/preflight_check.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path


def stage(name: str):
    print(f"\n=== [{time.strftime('%H:%M:%S')}] {name} ===", flush=True)
    return time.time()


def done(t0: float):
    print(f"    ok ({time.time() - t0:.1f}s)", flush=True)


# ---- Stage 1: basic imports ----
t0 = stage("imports (torch, hydra, numpy, uhd_eeg)")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

# DatasetUHD calls hydra.utils.get_original_cwd(), which only works when a
# @hydra.main function is active. We're not inside one, so short-circuit it.
import hydra.utils as _hu  # noqa: E402
_hu.get_original_cwd = lambda: os.getcwd()
# DatasetUHD imports get_original_cwd into its module namespace; patch there too.
import importlib  # noqa: E402
_ds_mod = importlib.import_module("uhd_eeg.datasets.DatasetUHD")
_ds_mod.get_original_cwd = lambda: os.getcwd()

print(f"    torch {torch.__version__}, cuda={torch.cuda.is_available()}", flush=True)
if torch.cuda.is_available():
    print(f"    device: {torch.cuda.get_device_name(0)} cc={torch.cuda.get_device_capability(0)}", flush=True)
done(t0)

# ---- Stage 2: CUDA warm-up (JIT compile on first use) ----
t0 = stage("CUDA warm-up: conv2d on (1,1,128,320) with (1,30) kernel, padding='same'")
if torch.cuda.is_available():
    x = torch.randn(1, 1, 128, 320, device="cuda:0")
    w = torch.randn(16, 1, 1, 30, device="cuda:0")
    y = torch.nn.functional.conv2d(x, w, padding="same")
    torch.cuda.synchronize()
    print(f"    out shape {tuple(y.shape)}", flush=True)
else:
    print("    SKIP (no CUDA)", flush=True)
done(t0)

# ---- Stage 3: load hydra config ----
t0 = stage("load config_color_multirun.yaml")
from hydra import compose, initialize  # noqa: E402

with initialize(config_path="../configs/trainer", version_base=None):
    cfg = compose(
        config_name="config_color_multirun",
        overrides=["parallel_sets=subject1-2", "subject1-2.gpu=0"],
    )
# Hydra's trainer does some extra munging; emulate the trainer's approach.
pset = cfg[cfg.parallel_sets]
print(f"    parallel_set={cfg.parallel_sets}", flush=True)
print(f"    npy_dir={pset.npy_dir}", flush=True)
print(f"    csv_dir={pset.csv_dir}", flush=True)
done(t0)

# ---- Stage 4: build args exactly like trainer.run() does ----
t0 = stage("build args namespace (trainer.run style)")
from uhd_eeg.trainers.trainer import run  # noqa: E402  # just to verify import

# Mirror trainer.run(): set gpu at top level and mirror the parallel-set block
# under args.gmail (the dataset reads args.gmail.csv_dir / npy_dir / csv_header).
args = cfg
OmegaConf.set_struct(args, False)
OmegaConf.update(args, "gpu", args[args.parallel_sets]["gpu"], merge=True)
OmegaConf.update(args, "gmail", args[args.parallel_sets], merge=True)
OmegaConf.set_struct(args, True)
print(f"    args.gpu={args.gpu}, args.num_channels={args.num_channels}, args.n_class={args.n_class}", flush=True)
print(f"    args.n_epochs={args.n_epochs}, n_splits={args.n_splits}, batch_size={args.batch_size}", flush=True)
print(f"    args.gmail.csv_dir={args.gmail.csv_dir}", flush=True)
print(f"    args.gmail.npy_dir={args.gmail.npy_dir}", flush=True)
done(t0)

# ---- Stage 5: instantiate EEGDataset (loads + preprocesses all 100 npys) ----
t0 = stage("instantiate EEGDataset (loads + preprocesses all trials on-the-fly)")
from uhd_eeg.datasets.DatasetUHD import EEGDataset  # noqa: E402

dataset = EEGDataset(args)
print(f"    len(dataset)={len(dataset)}, window_eegnet={dataset.window_eegnet}, device={dataset.device}", flush=True)
done(t0)

# ---- Stage 6: build EEGNet, move to GPU, run one forward ----
t0 = stage("build EEGNet + move to GPU + one forward pass")
from uhd_eeg.models.CNN.EEGNet import EEGNet  # noqa: E402

net = EEGNet(args, T=dataset.window_eegnet)
net.to(dataset.device)
xb = torch.randn(args.batch_size, 1, args.num_channels, dataset.window_eegnet, device=dataset.device)
with torch.no_grad():
    yb = net(xb)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print(f"    forward out shape {tuple(yb.shape)}", flush=True)
done(t0)

# ---- Stage 7: one train step (backward + optimizer) ----
t0 = stage("one training step (forward + backward + optimizer.step)")
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(net.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
# real batch from dataset
loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=0, shuffle=True)
inputs, labels = next(iter(loader))
inputs = inputs.to(dataset.device)
labels = labels.to(dataset.device)
print(f"    batch input {tuple(inputs.shape)}, labels {tuple(labels.shape)}", flush=True)
optimizer.zero_grad()
out = net(inputs)
loss = criterion(out, labels)
loss.backward()
optimizer.step()
if torch.cuda.is_available():
    torch.cuda.synchronize()
print(f"    loss={loss.item():.4f}", flush=True)
done(t0)

# ---- Stage 8: time 10 epochs to estimate total wall time ----
t0 = stage("time 10 epochs on full dataset (extrapolate to 1000 epochs x 10 folds x 9 sessions)")
net.train()
loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=0, shuffle=True)
epoch_times = []
for epoch in range(10):
    te = time.time()
    for inputs, labels in loader:
        inputs = inputs.to(dataset.device)
        labels = labels.to(dataset.device)
        optimizer.zero_grad()
        out = net(inputs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.time() - te
    epoch_times.append(dt)
    print(f"    epoch {epoch}: {dt:.2f}s (loss={loss.item():.3f})", flush=True)
mean_ep = np.mean(epoch_times[2:])  # exclude warm-up epochs
per_session = mean_ep * args.n_epochs * args.n_splits
total = per_session * 9
print(f"    mean epoch (after warmup) = {mean_ep*1000:.0f}ms", flush=True)
print(f"    estimated per-session wall time: {per_session/60:.1f} min", flush=True)
print(f"    estimated TOTAL (9 sessions): {total/60:.1f} min = {total/3600:.2f} h", flush=True)
done(t0)

print("\n=== ALL STAGES OK ===", flush=True)
