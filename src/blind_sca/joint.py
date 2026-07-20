from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .aes import AES128_KEY, ranks_from_scores, theoretical_my_distribution


@dataclass(frozen=True)
class HwCalibration:
    alpha: float
    beta: float
    sigma_hw: float


def estimate_noise_std(trace: np.ndarray, n_rows: int = 8000, percentile: float = 20.0) -> float:
    view = np.asarray(trace[: min(n_rows, trace.shape[0])], dtype=np.float64)
    std = view.std(axis=0)
    return max(float(np.percentile(std, percentile)), 1e-9)


def calibrate_hw(values: np.ndarray, noise_std: float, sign: float) -> HwCalibration:
    x = np.asarray(values, dtype=np.float64)
    centered_var = max(float(np.var(x)) - float(noise_std) ** 2, 1e-12)
    alpha = max(float(np.sqrt(centered_var / 2.0)), 1e-9)
    beta = float(np.mean(x) - sign * alpha * 4.0)
    sigma_hw = max(float(noise_std / alpha), 0.08)
    return HwCalibration(alpha=alpha, beta=beta, sigma_hw=sigma_hw)


def to_hw(values: np.ndarray, cal: HwCalibration, sign: float) -> np.ndarray:
    return (np.asarray(values, dtype=np.float64) - cal.beta) / (sign * cal.alpha)


def score_hw_observations(obs: np.ndarray, sigmas: np.ndarray, probs: np.ndarray) -> np.ndarray:
    grid = np.array(np.meshgrid(np.arange(9), np.arange(9), indexing="ij")).reshape(2, -1).T
    log_probs = np.log(np.maximum(probs.reshape(256, -1), 1e-300))
    sig = np.maximum(np.asarray(sigmas, dtype=np.float64), 1e-6)
    const = -np.log(sig * np.sqrt(2.0 * np.pi)).sum()
    scores = np.zeros(256, dtype=np.float64)
    for start in range(0, len(obs), 4096):
        block = np.asarray(obs[start : start + 4096], dtype=np.float64)
        z = (block[:, None, :] - grid[None, :, :]) / sig[None, None, :]
        log_noise = const - 0.5 * np.sum(z * z, axis=2)
        vals = log_noise[:, None, :] + log_probs[None, :, :]
        m = np.max(vals, axis=2)
        scores += (m + np.log(np.maximum(np.exp(vals - m[:, :, None]).sum(axis=2), 1e-300))).sum(axis=0)
    return scores


def score_poi_pair(
    trace: np.ndarray,
    m_poi: int,
    y_poi: int,
    true_key: int,
    n_score: int,
    noise_std: float,
    sign_m: float,
    sign_y: float,
) -> dict:
    n = min(int(n_score), trace.shape[0])
    cols = np.asarray(trace[:n, [int(m_poi), int(y_poi)]], dtype=np.float64)
    cal_m = calibrate_hw(cols[:, 0], noise_std, sign_m)
    cal_y = calibrate_hw(cols[:, 1], noise_std, sign_y)
    obs = np.stack([to_hw(cols[:, 0], cal_m, sign_m), to_hw(cols[:, 1], cal_y, sign_y)], axis=1)
    scores = score_hw_observations(obs, np.array([cal_m.sigma_hw, cal_y.sigma_hw]), theoretical_my_distribution())
    ranks = ranks_from_scores(scores)
    order = np.argsort(-scores)
    comp = int(true_key) ^ 0xFF
    return {
        "best_key": int(order[0]),
        "second_key": int(order[1]),
        "confidence": float(scores[order[0]] - scores[order[1]]),
        "true_rank": int(ranks[int(true_key)]),
        "complement_rank": int(ranks[comp]),
        "true_or_complement_rank": int(min(ranks[int(true_key)], ranks[comp])),
        "sign_m": float(sign_m),
        "sign_y": float(sign_y),
        "sigma_m": float(cal_m.sigma_hw),
        "sigma_y": float(cal_y.sigma_hw),
        "top5": ";".join(f"{rank}:0x{idx:02x}:{float(scores[idx]):.2f}" for rank, idx in enumerate(order[:5])),
    }


def score_experiment_pois(
    trace: np.ndarray,
    m_pois: list[int],
    y_pois: list[int],
    n_score: int,
    noise_std: float,
) -> tuple[list[dict], list[dict]]:
    """Score all bytes and also enumerate four globally fixed signs."""

    per_byte: list[dict] = []
    by_sign: dict[tuple[float, float], list[dict]] = {(sm, sy): [] for sm in [1.0, -1.0] for sy in [1.0, -1.0]}
    for byte, (mp, yp) in enumerate(zip(m_pois, y_pois)):
        true_key = int(AES128_KEY[byte])
        candidates = []
        for sm in [1.0, -1.0]:
            for sy in [1.0, -1.0]:
                row = score_poi_pair(trace, mp, yp, true_key, n_score, noise_std, sm, sy)
                row.update({"byte": byte, "m_poi": int(mp), "y_poi": int(yp), "true_key": true_key})
                candidates.append(row)
                by_sign[(sm, sy)].append(row)
        best_conf = max(candidates, key=lambda r: r["confidence"])
        best_rank = min(candidates, key=lambda r: (r["true_or_complement_rank"], r["true_rank"], -r["confidence"]))
        out = dict(best_conf)
        out["oracle_true_rank"] = int(best_rank["true_rank"])
        out["oracle_complement_rank"] = int(best_rank["complement_rank"])
        out["oracle_true_or_complement_rank"] = int(best_rank["true_or_complement_rank"])
        per_byte.append(out)

    sign_rows = []
    for (sm, sy), rows in by_sign.items():
        true0 = sum(int(r["true_rank"]) == 0 for r in rows)
        tc0 = sum(int(r["true_or_complement_rank"]) == 0 for r in rows)
        med_tc = float(np.median([int(r["true_or_complement_rank"]) for r in rows]))
        mean_conf = float(np.mean([float(r["confidence"]) for r in rows]))
        sign_rows.append(
            {
                "sign_m": sm,
                "sign_y": sy,
                "exact_true_rank0": true0,
                "true_or_complement_rank0": tc0,
                "median_true_or_complement_rank": med_tc,
                "mean_confidence": mean_conf,
            }
        )
    sign_rows.sort(key=lambda r: (-r["mean_confidence"], -r["true_or_complement_rank0"], r["median_true_or_complement_rank"]))
    return per_byte, sign_rows

