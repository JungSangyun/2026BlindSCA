from __future__ import annotations

import numpy as np

from .aes import AES128_KEY, SBOX, HW
from .utils import cpa_curve, normalize01, pick_spaced_peaks, split_time_ordered


def variance_selection(
    trace: np.ndarray,
    n_rows: int,
    m_region: tuple[int, int],
    y_region: tuple[int, int],
    min_distance: int,
    use_regions: bool,
) -> tuple[list[int], list[int], np.ndarray, np.ndarray]:
    view = np.asarray(trace[: min(n_rows, trace.shape[0])], dtype=np.float64)
    std = view.std(axis=0)
    score = normalize01(std)
    if use_regions:
        m_pois = pick_spaced_peaks(score, 16, min_distance, m_region[0], m_region[1])
        y_pois = pick_spaced_peaks(score, 16, min_distance, y_region[0], y_region[1])
    else:
        peaks = pick_spaced_peaks(score, 32, min_distance, 0, len(score))
        groups = split_time_ordered(peaks, 2)
        m_pois, y_pois = groups[0][:16], groups[1][:16]
    return m_pois, y_pois, score, score


def cpa_selection(
    trace: np.ndarray,
    textin: np.ndarray,
    n_rows: int,
    m_region: tuple[int, int],
    y_region: tuple[int, int],
    min_distance: int,
    use_regions: bool,
) -> tuple[list[int], list[int], np.ndarray, np.ndarray, list[dict]]:
    n = min(n_rows, trace.shape[0], textin.shape[0])
    x = np.asarray(trace[:n], dtype=np.float64)
    pt = np.asarray(textin[:n], dtype=np.uint8)
    m_scores = np.zeros((16, trace.shape[1]), dtype=np.float64)
    y_scores = np.zeros((16, trace.shape[1]), dtype=np.float64)
    rows = []
    for byte in range(16):
        hm = HW[pt[:, byte]].astype(np.float64)
        m_scores[byte] = np.abs(cpa_curve(x, hm))
        best_key = 0
        best_peak = -np.inf
        best_curve = None
        for key in range(256):
            hy = HW[SBOX[np.bitwise_xor(pt[:, byte], np.uint8(key))]].astype(np.float64)
            curve = np.abs(cpa_curve(x, hy))
            peak = float(curve[y_region[0] : y_region[1]].max() if use_regions else curve.max())
            if peak > best_peak:
                best_peak = peak
                best_key = key
                best_curve = curve
        assert best_curve is not None
        y_scores[byte] = best_curve
        rows.append({"byte": byte, "cpa_y_select_key": int(best_key), "true_key": int(AES128_KEY[byte]), "peak": best_peak})

    if use_regions:
        m_pois = [
            pick_spaced_peaks(m_scores[b], 1, min_distance, m_region[0], m_region[1], absolute=True)[0]
            for b in range(16)
        ]
        y_pois = [
            pick_spaced_peaks(y_scores[b], 1, min_distance, y_region[0], y_region[1], absolute=True)[0]
            for b in range(16)
        ]
    else:
        m_pois = [pick_spaced_peaks(m_scores[b], 1, min_distance, 0, trace.shape[1], absolute=True)[0] for b in range(16)]
        y_pois = [pick_spaced_peaks(y_scores[b], 1, min_distance, 0, trace.shape[1], absolute=True)[0] for b in range(16)]
    return m_pois, y_pois, normalize01(m_scores.max(axis=0)), normalize01(y_scores.max(axis=0)), rows


def model_score_selection(
    m_score: np.ndarray,
    y_score: np.ndarray,
    m_region: tuple[int, int],
    y_region: tuple[int, int],
    min_distance: int,
    use_regions: bool,
) -> tuple[list[int], list[int]]:
    if use_regions:
        return (
            pick_spaced_peaks(m_score, 16, min_distance, m_region[0], m_region[1]),
            pick_spaced_peaks(y_score, 16, min_distance, y_region[0], y_region[1]),
        )
    peaks = pick_spaced_peaks(normalize01(m_score) + normalize01(y_score), 32, min_distance, 0, len(m_score))
    groups = split_time_ordered(peaks, 2)
    return groups[0][:16], groups[1][:16]

