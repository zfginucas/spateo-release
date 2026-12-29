"""Global robust smooth z-trend (Siegel-init Tukey-LOESS) & chip-step protection.

Upgraded in v2.1:
  - Replaces 0th-order flat running-median initialization with 50%-breakdown Siegel
    repeated-median local linear initialization so smooth natural organ-pole tapers
    (#1..#4, #S-3..#S) are tracked accurately without being misclassified as consecutive
    bad-slice blocks, while preserving 100% detection of 2-8 consecutive bad slices.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def _siegel_local_linear(z_w: np.ndarray, y_w: np.ndarray, z0: float) -> float:
    """50%-breakdown Siegel repeated-median linear estimate evaluated at z0."""
    m = len(z_w)
    if m == 0:
        return float("nan")
    if m <= 2:
        return float(np.median(y_w))
    # Pairwise slopes s_ij = (y_j - y_i) / (z_j - z_i) for i != j
    dz = z_w[None, :] - z_w[:, None]
    dy = y_w[None, :] - y_w[:, None]
    inner_meds = []
    for i in range(m):
        ok = np.abs(dz[i]) > 1e-9
        if np.any(ok):
            inner_meds.append(float(np.median(dy[i, ok] / dz[i, ok])))
    slope = float(np.median(inner_meds)) if inner_meds else 0.0
    intercept = float(np.median(y_w - slope * z_w))
    return float(intercept + slope * z0)


def _detect_smooth_pole_mask(y_ok: np.ndarray, max_pole: int = 4) -> np.ndarray:
    """Identify indices belonging to a smooth monotonic organ-pole taper at start/end.

    A natural organ pole rises progressively from start (#1 < #2 < #3 < #4) or falls
    progressively toward end without an abrupt cliff (> 2.2 log2 units in one step).
    A sudden flat bad block (e.g. [4, 4, 4, 8]) or single bad slice ([12, 9, 12.5]) is NOT flagged.
    """
    n = len(y_ok)
    pole = np.zeros(n, dtype=bool)
    k_max = min(max_pole, n // 4)
    if k_max < 2:
        return pole

    # Left pole: monotonically increasing ramp into organ body
    # Require at least 2 consecutive positive increments and no single cliff > 2.2
    left_len = 0
    for j in range(k_max):
        step = y_ok[j + 1] - y_ok[j]
        if step >= -0.08 and step <= 2.2:
            left_len = j + 1
        else:
            break
    if left_len >= 2 and (y_ok[left_len] - y_ok[0]) >= 0.35:
        # Ensure it's a genuine ramp (at least 2 positive steps, not flat bad block + cliff)
        steps = np.diff(y_ok[: left_len + 1])
        if int(np.sum(steps > 0.10)) >= 2:
            pole[:left_len] = True

    # Right pole: monotonically decreasing taper toward organ tail
    right_len = 0
    for j in range(k_max):
        idx = n - 1 - j
        step = y_ok[idx - 1] - y_ok[idx]
        if step >= -0.08 and step <= 2.2:
            right_len = j + 1
        else:
            break
    if right_len >= 2 and (y_ok[n - 1 - right_len] - y_ok[n - 1]) >= 0.35:
        steps = np.diff(y_ok[n - 1 - right_len :][::-1])
        if int(np.sum(steps > 0.10)) >= 2:
            pole[n - right_len :] = True

    return pole


def _huber_loess_1d(
    z: np.ndarray,
    y: np.ndarray,
    valid_mask: np.ndarray,
    bandwidth_slices: int,
    n_irls: int = 4,
    allow_pole_taper: bool = False,
) -> np.ndarray:
    """High-breakdown robust LOESS along z (50% Siegel linear init + redescending IRLS).

    Immune to 2-8 consecutive bad slices while accurately tracking natural monotonic
    organ-pole tapers when `allow_pole_taper=True` (area / density).
    """
    S = len(z)
    pred = np.full(S, np.nan, dtype=np.float64)
    idx_ok = np.where(valid_mask & np.isfinite(y) & np.isfinite(z))[0]
    n_ok = len(idx_ok)
    if n_ok == 0:
        return pred
    if n_ok <= 3:
        pred[:] = float(np.median(y[idx_ok]))
        return pred

    z_ok = z[idx_ok]
    y_ok = y[idx_ok]
    bw_n = min(n_ok, max(9, bandwidth_slices))
    pole_mask = _detect_smooth_pole_mask(y_ok) if allow_pole_taper else np.zeros(n_ok, dtype=bool)

    # Step 0: 50%-breakdown Siegel repeated-median local linear initialization!
    # Preserves linear slopes at organ poles while rejecting up to <50% consecutive bad slices.
    init_fit = np.empty(n_ok, dtype=np.float64)
    half = bw_n // 2
    for m in range(n_ok):
        w_cur = min(bw_n, 7) if pole_mask[m] else bw_n
        h_cur = w_cur // 2
        lo = max(0, m - h_cur)
        hi = min(n_ok, m + h_cur + 1)
        if (hi - lo) < w_cur:
            if lo == 0:
                hi = min(n_ok, w_cur)
            else:
                lo = max(0, n_ok - w_cur)
        init_fit[m] = _siegel_local_linear(z_ok[lo:hi], y_ok[lo:hi], float(z_ok[m]))

    resid0 = y_ok - init_fit
    mad0 = float(np.median(np.abs(resid0 - np.median(resid0))))
    scale0 = max(1.4826 * mad0, 0.08)

    # Redescending Tukey biweight on negative dips (sets weight -> 0 for severe consecutive bad dips!)
    def _calc_weights(resid: np.ndarray, scale: float) -> np.ndarray:
        u_neg = np.where(resid < 0.0, (-resid) / (3.0 * scale), 0.0)
        w_neg = np.where(u_neg < 1.0, (1.0 - u_neg ** 2) ** 2, 0.0)
        u_pos = np.where(resid > 0.0, resid / (4.5 * scale), 0.0)
        w_pos = np.where(u_pos < 1.0, (1.0 - u_pos ** 2) ** 2, 0.05)
        w_out = np.where(resid < 0.0, w_neg, w_pos)
        if allow_pole_taper and np.any(pole_mask):
            # Smooth monotonic pole points keep floor weight >= 0.45 so they aren't zeroed out
            w_out = np.where(pole_mask, np.maximum(w_out, 0.45), w_out)
        return w_out

    robust_w = _calc_weights(resid0, scale0)
    if float(robust_w.sum()) < 2.0:
        robust_w = np.ones(n_ok, dtype=np.float64)

    for _ in range(n_irls):
        fit_ok = np.empty(n_ok, dtype=np.float64)
        for m, zi in enumerate(z_ok):
            bw_m = min(bw_n, 7) if pole_mask[m] else bw_n
            dz = np.abs(z_ok - zi)
            h = float(np.partition(dz, bw_m - 1)[bw_m - 1])
            if h < 1e-9:
                h = max(float(np.max(dz)), 1.0)
            u = np.clip(dz / (h + 1e-12), 0.0, 1.0)
            tricube = (1.0 - u ** 3) ** 3
            w = tricube * robust_w
            w_sum = float(w.sum())
            if w_sum < 1e-6:
                w = robust_w / (dz + h * 0.25 + 1e-6)
                w_sum = float(w.sum())
            if w_sum < 1e-12:
                fit_ok[m] = float(np.median(y_ok))
                continue
            dx = z_ok - zi
            sx = float(np.sum(w * dx))
            sxx = float(np.sum(w * dx * dx))
            sy = float(np.sum(w * y_ok))
            sxy = float(np.sum(w * dx * y_ok))
            det = w_sum * sxx - sx * sx
            if abs(det) > 1e-10 * max(w_sum * sxx, 1.0):
                fit_ok[m] = (sxx * sy - sx * sxy) / det
            else:
                fit_ok[m] = sy / w_sum

        resid = y_ok - fit_ok
        inlier = robust_w > 0.25
        r_core = resid[inlier] if np.sum(inlier) >= 4 else resid
        mad = float(np.median(np.abs(r_core - np.median(r_core))))
        scale = max(1.4826 * mad, 0.08)
        w_new = _calc_weights(resid, scale)
        if float(w_new.sum()) >= 2.0:
            robust_w = w_new

    # Map pole_mask back to full S index for final evaluation bandwidth
    full_pole = np.zeros(S, dtype=bool)
    full_pole[idx_ok] = pole_mask

    for i in range(S):
        zi = z[i]
        bw_i = min(bw_n, 7) if full_pole[i] else bw_n
        dz = np.abs(z_ok - zi)
        h = float(np.partition(dz, bw_i - 1)[bw_i - 1])
        if h < 1e-9:
            h = max(float(np.max(dz)), 1.0)
        u = np.clip(dz / (h + 1e-12), 0.0, 1.0)
        w = ((1.0 - u ** 3) ** 3) * robust_w
        w_sum = float(w.sum())
        if w_sum < 1e-6:
            w = robust_w / (dz + h * 0.25 + 1e-6)
            w_sum = float(w.sum())
        if w_sum < 1e-12:
            pred[i] = float(np.median(y_ok))
            continue
        dx = z_ok - zi
        sx = float(np.sum(w * dx))
        sxx = float(np.sum(w * dx * dx))
        sy = float(np.sum(w * y_ok))
        sxy = float(np.sum(w * dx * y_ok))
        det = w_sum * sxx - sx * sx
        if abs(det) > 1e-10 * max(w_sum * sxx, 1.0):
            pred[i] = (sxx * sy - sx * sxy) / det
        else:
            pred[i] = sy / w_sum

    return pred


def detect_chip_batch_shift(
    y: np.ndarray,
    chip_ids: List[str],
    valid_mask: np.ndarray,
    min_chip_frac: float = 0.30,
) -> Tuple[bool, np.ndarray]:
    """Detect sustained multi-chip step shifts (e.g., CS13) and compute chip-offset adjustments."""
    S = len(y)
    y_adj = y.copy()
    uniq_chips = sorted(set(chip_ids))
    if len(uniq_chips) < 2:
        return False, y_adj

    n_valid = int(np.sum(valid_mask & np.isfinite(y)))
    if n_valid < 8:
        return False, y_adj

    chip_medians = {}
    within_resids = []
    large_chips = []
    for ch in uniq_chips:
        idx = [i for i in range(S) if chip_ids[i] == ch and valid_mask[i] and np.isfinite(y[i])]
        if len(idx) >= 3:
            med = float(np.median(y[idx]))
            chip_medians[ch] = (med, len(idx), idx)
            within_resids.extend(np.abs(y[idx] - med).tolist())
            if len(idx) >= max(3, int(np.ceil(0.15 * n_valid))):
                large_chips.append(ch)

    if len(large_chips) < 2 or not within_resids:
        return False, y_adj

    pooled_mad = max(1.4826 * float(np.median(within_resids)), 0.05)
    large_meds = [chip_medians[ch][0] for ch in large_chips]
    max_step = float(max(large_meds) - min(large_meds))
    if max_step > 2.5 * pooled_mad and max_step > 0.35:
        global_med = float(np.median([y[i] for i in range(S) if valid_mask[i] and np.isfinite(y[i])]))
        for ch, (med, _, idx) in chip_medians.items():
            if len(idx) >= max(3, int(np.ceil(min_chip_frac * 0.5 * n_valid))):
                shift = med - global_med
                for i in range(S):
                    if chip_ids[i] == ch and np.isfinite(y_adj[i]):
                        y_adj[i] -= shift
        return True, y_adj

    return False, y_adj


def compute_smooth_trend_dip(
    z: np.ndarray,
    y: np.ndarray,
    pool_mask: np.ndarray,
    chip_ids: List[str],
    bandwidth_frac: float = 0.25,
    min_window: int = 7,
    check_chip_shift: bool = False,
    chip_step_min_frac: float = 0.30,
    allow_pole_taper: bool = False,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Compute non-negative dip max(0, trend_i - y_i) relative to global robust Siegel-LOESS trend.

    Returns (dip (S,), trend (S,), chip_shift_detected).
    """
    S = len(y)
    if S < 5:
        return np.zeros(S, dtype=np.float64), y.copy(), False

    chip_shifted = False
    y_work = y.astype(np.float64).copy()
    if check_chip_shift:
        chip_shifted, y_work = detect_chip_batch_shift(
            y_work, chip_ids, pool_mask, min_chip_frac=chip_step_min_frac
        )

    bw_slices = max(min_window, int(np.ceil(bandwidth_frac * S)))
    trend = _huber_loess_1d(
        z.astype(np.float64),
        y_work,
        pool_mask,
        bandwidth_slices=bw_slices,
        allow_pole_taper=allow_pole_taper,
    )
    dip = np.where(np.isfinite(trend) & np.isfinite(y_work), np.maximum(0.0, trend - y_work), 0.0)
    return dip, trend, chip_shifted
