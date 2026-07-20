from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    ensure_dir(path.parent)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def normalize01(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    lo = float(np.nanmin(x))
    hi = float(np.nanmax(x))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(x, dtype=np.float64)
    return (x - lo) / (hi - lo)


def robust_trace(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    x = x - np.median(x)
    scale = max(float(np.percentile(np.abs(x), 98.0)), 1e-12)
    return 0.5 + 0.42 * np.clip(x / scale, -1.0, 1.0)


def moving_average(values: np.ndarray, width: int) -> np.ndarray:
    width = max(1, int(width))
    if width <= 1:
        return np.asarray(values, dtype=np.float64)
    kernel = np.ones(width, dtype=np.float64) / float(width)
    return np.convolve(np.asarray(values, dtype=np.float64), kernel, mode="same")


def pick_spaced_peaks(
    score: np.ndarray,
    n_peaks: int,
    min_distance: int,
    start: int = 0,
    end: int | None = None,
    absolute: bool = False,
) -> list[int]:
    score = np.asarray(score, dtype=np.float64)
    values = np.abs(score) if absolute else score
    start = max(0, int(start))
    end = len(values) if end is None else min(int(end), len(values))
    order = np.argsort(values[start:end])[::-1] + start
    selected: list[int] = []
    for idx in order:
        idx = int(idx)
        if all(abs(idx - old) >= min_distance for old in selected):
            selected.append(idx)
            if len(selected) >= n_peaks:
                break
    return sorted(selected)


def split_time_ordered(peaks: Iterable[int], n_groups: int) -> list[list[int]]:
    arr = np.array(sorted(map(int, peaks)), dtype=np.int64)
    return [list(map(int, x)) for x in np.array_split(arr, n_groups)]


def standardize_train_apply(train: np.ndarray, data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.asarray(train, dtype=np.float64).mean(axis=0)
    std = np.asarray(train, dtype=np.float64).std(axis=0)
    std = np.maximum(std, 1e-6)
    return ((np.asarray(data, dtype=np.float64) - mean) / std).astype(np.float32), mean, std


def cpa_curve(traces: np.ndarray, labels: np.ndarray) -> np.ndarray:
    x = np.asarray(traces, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean()
    num = np.sum(xc * yc[:, None], axis=0)
    den = np.sqrt(np.sum(xc * xc, axis=0)) * np.sqrt(max(float(np.sum(yc * yc)), 1e-12))
    return num / np.maximum(den, 1e-12)


def load_dataset(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    textin = np.load(data_dir / "textin.npy", mmap_mode="r")
    textout = np.load(data_dir / "textout.npy", mmap_mode="r")
    trace = np.load(data_dir / "trace.npy", mmap_mode="r")
    return textin, textout, trace

