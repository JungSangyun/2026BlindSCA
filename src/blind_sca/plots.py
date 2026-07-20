from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .aes import CPA_M_REFERENCE, CPA_Y_REFERENCE, theoretical_my_distribution
from .joint import calibrate_hw, to_hw
from .utils import ensure_dir, normalize01, robust_trace


def plot_pois_on_waveform(
    outpath: Path,
    trace: np.ndarray,
    m_pois: list[int],
    y_pois: list[int],
    m_region: tuple[int, int],
    y_region: tuple[int, int],
    title: str,
    n_rows: int = 3000,
) -> None:
    view = np.asarray(trace[: min(n_rows, trace.shape[0])], dtype=np.float64)
    mean = view.mean(axis=0)
    std = view.std(axis=0)
    fig, axes = plt.subplots(2, 1, figsize=(15, 7.2), sharex=False)
    for ax, region, pois, refs, label in [
        (axes[0], m_region, m_pois, CPA_M_REFERENCE, "m POIs"),
        (axes[1], y_region, y_pois, CPA_Y_REFERENCE, "y POIs"),
    ]:
        lo, hi = region
        xs = np.arange(lo, hi)
        ax.plot(xs, robust_trace(mean[lo:hi]), color="#222222", lw=0.9, label="mean trace")
        ax.plot(xs, 0.08 + 0.28 * normalize01(std[lo:hi]), color="#6B7280", lw=0.85, label="std")
        for poi in pois:
            ax.axvline(poi, color="#D62728", lw=0.9, alpha=0.72)
        for ref in refs:
            ax.axvline(int(ref), color="#1F77B4", lw=0.35, alpha=0.24)
        ax.set_ylim(0, 1.04)
        ax.set_title(label)
        ax.grid(alpha=0.16)
        ax.legend(loc="upper right")
    axes[0].set_title(f"{title}: m POIs")
    axes[1].set_title(f"{title}: y POIs")
    axes[1].set_xlabel("sample index")
    fig.tight_layout()
    ensure_dir(outpath.parent)
    fig.savefig(outpath, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_importance_with_pois(
    outpath: Path,
    trace: np.ndarray,
    scores: dict[str, tuple[np.ndarray, np.ndarray]],
    m_pois_by_map: dict[str, list[int]],
    y_pois_by_map: dict[str, list[int]],
    m_region: tuple[int, int],
    y_region: tuple[int, int],
    title: str,
    n_rows: int = 3000,
) -> None:
    view = np.asarray(trace[: min(n_rows, trace.shape[0])], dtype=np.float64)
    mean = view.mean(axis=0)
    rows = max(1, len(scores))
    fig, axes = plt.subplots(rows, 2, figsize=(16, max(4.2, 2.3 * rows)), sharex=False)
    if rows == 1:
        axes = np.array([axes])
    colors = ["#D62728", "#2CA02C", "#9467BD", "#FF7F0E"]
    for r, (name, (m_score, y_score)) in enumerate(scores.items()):
        for c, (region, score, pois, label) in enumerate(
            [
                (m_region, m_score, m_pois_by_map[name], "m"),
                (y_region, y_score, y_pois_by_map[name], "y"),
            ]
        ):
            ax = axes[r, c]
            lo, hi = region
            xs = np.arange(lo, hi)
            ax.plot(xs, robust_trace(mean[lo:hi]), color="#222222", lw=0.75, label="mean trace")
            ax.plot(xs, normalize01(score[lo:hi]), color=colors[r % len(colors)], lw=1.0, label=f"{name} importance")
            for poi in pois:
                ax.axvline(poi, color="#D62728", lw=0.8, alpha=0.68)
            ax.set_ylim(0, 1.05)
            ax.set_title(f"{name}: {label}")
            ax.grid(alpha=0.16)
            ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(title, y=0.995)
    fig.tight_layout()
    ensure_dir(outpath.parent)
    fig.savefig(outpath, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_rank_summary(outpath: Path, rows: list[dict], title: str) -> None:
    xs = np.arange(16)
    true_ranks = np.array([int(r["true_rank"]) for r in rows], dtype=np.float64)
    tc_ranks = np.array([int(r["true_or_complement_rank"]) for r in rows], dtype=np.float64)
    fig, axes = plt.subplots(2, 1, figsize=(13.2, 6.2), sharex=True)
    axes[0].bar(xs, true_ranks, color="#4C78A8")
    axes[0].set_ylabel("rank")
    axes[0].set_title("true-key rank")
    axes[0].grid(axis="y", alpha=0.22)
    axes[1].bar(xs, tc_ranks, color="#E45756")
    axes[1].set_ylabel("rank")
    axes[1].set_xlabel("byte index")
    axes[1].set_title("true-or-complement rank")
    axes[1].set_xticks(xs)
    axes[1].grid(axis="y", alpha=0.22)
    fig.suptitle(title)
    fig.tight_layout()
    ensure_dir(outpath.parent)
    fig.savefig(outpath, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_joint_distribution_3d(
    outpath: Path,
    trace: np.ndarray,
    row: dict,
    n_score: int,
    noise_std: float,
    title: str,
) -> None:
    n = min(int(n_score), trace.shape[0])
    mp = int(row["m_poi"])
    yp = int(row["y_poi"])
    sm = float(row["sign_m"])
    sy = float(row["sign_y"])
    cols = np.asarray(trace[:n, [mp, yp]], dtype=np.float64)
    cal_m = calibrate_hw(cols[:, 0], noise_std, sm)
    cal_y = calibrate_hw(cols[:, 1], noise_std, sy)
    obs_hw = np.stack([to_hw(cols[:, 0], cal_m, sm), to_hw(cols[:, 1], cal_y, sy)], axis=1)
    hist, xedges, yedges = np.histogram2d(obs_hw[:, 0], obs_hw[:, 1], bins=[np.linspace(-0.5, 8.5, 31), np.linspace(-0.5, 8.5, 31)])
    hist = hist / max(float(hist.sum()), 1.0)
    xc = 0.5 * (xedges[:-1] + xedges[1:])
    yc = 0.5 * (yedges[:-1] + yedges[1:])
    xx, yy = np.meshgrid(xc, yc, indexing="ij")
    probs = theoretical_my_distribution()
    best = probs[int(row["best_key"])]
    true = probs[int(row["true_key"])]
    fig = plt.figure(figsize=(13.6, 8.0))
    ax1 = fig.add_subplot(2, 3, 1)
    im = ax1.imshow(hist.T, origin="lower", extent=[-0.5, 8.5, -0.5, 8.5], cmap="viridis", aspect="auto")
    ax1.set_title("observed HW(m),HW(y)")
    ax1.set_xlabel("HW(m)")
    ax1.set_ylabel("HW(y)")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.imshow(best.T, origin="lower", cmap="viridis", aspect="auto")
    ax2.set_title(f"theory best key 0x{int(row['best_key']):02x}")
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.imshow(true.T, origin="lower", cmap="viridis", aspect="auto")
    ax3.set_title(f"theory true key 0x{int(row['true_key']):02x}")
    ax4 = fig.add_subplot(2, 3, 4, projection="3d")
    ax4.plot_surface(xx, yy, hist, cmap="viridis", linewidth=0, antialiased=True)
    ax4.set_xlabel("HW(m)")
    ax4.set_ylabel("HW(y)")
    ax4.set_zlabel("prob.")
    ax4.set_title("observed 3D distribution")
    ax5 = fig.add_subplot(2, 3, 5)
    diff = hist[:9, :9] - best
    im = ax5.imshow(diff.T, origin="lower", cmap="coolwarm", aspect="auto")
    ax5.set_title("observed - best theory")
    fig.colorbar(im, ax=ax5, fraction=0.046, pad=0.04)
    ax6 = fig.add_subplot(2, 3, 6)
    diff_true = hist[:9, :9] - true
    im = ax6.imshow(diff_true.T, origin="lower", cmap="coolwarm", aspect="auto")
    ax6.set_title("observed - true theory")
    fig.colorbar(im, ax=ax6, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    fig.tight_layout()
    ensure_dir(outpath.parent)
    fig.savefig(outpath, dpi=170, bbox_inches="tight")
    plt.close(fig)

