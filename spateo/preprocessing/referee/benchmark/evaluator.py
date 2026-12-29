"""Unified Tier 1 classical external baselines and exact set-difference benchmark evaluator.

Shared identically by Pool A (DEV), Pool B (TEST-INTERNAL), and Pool C (EXTERNAL-VAULT).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..config import RefereeConfig, RefereeReport
from ..engine import RefereeEngine
from ..geometry import (
    build_local_grid,
    compute_k_density,
    estimate_slice_spacing,
    rasterize_slice,
)
from ..io_profile import SeriesData


def _robust_mad(x: np.ndarray) -> Tuple[float, float]:
    fin = x[np.isfinite(x)]
    if fin.size == 0:
        return 0.0, 1.0
    med = float(np.median(fin))
    mad = float(np.median(np.abs(fin - med)))
    return med, max(1.4826 * mad, 1e-4)


def run_baseline_series_mad(series: SeriesData, k_excl: float = 3.5, k_flag: float = 2.5) -> List[str]:
    """Tier 1 Baseline B1: Global Series-MAD (no z-locality, no dual-pool, no alignment)."""
    S = series.n_slices
    n_cells = np.array([s.coords.shape[0] for s in series.slices], dtype=np.float64)
    q75 = np.full(S, np.nan)
    dens = np.full(S, np.nan)
    area = np.full(S, np.nan)
    main_cc = np.full(S, np.nan)

    h_list = []
    for s in series.slices:
        if s.coords.shape[0] >= 30:
            hi, _ = estimate_slice_spacing(s.coords)
            if np.isfinite(hi):
                h_list.append(hi)
    char_h = float(np.median(h_list)) if h_list else 1.0

    for i, s in enumerate(series.slices):
        n = s.coords.shape[0]
        if n < 5:
            continue
        if series.expr_scale_mode == "raw_counts" and s.total_counts is not None:
            q75[i] = np.log2(float(np.nanpercentile(s.total_counts, 75)) + 1.0)
        if n >= 30:
            dens[i] = compute_k_density(s.coords, k=30, max_query=15000)
        g = build_local_grid(s.coords, char_h)
        r = rasterize_slice(s.coords, g, total_counts=None)
        area[i] = np.log2(r.area_phys + 1e-6) if r.area_phys > 0 else np.nan
        main_cc[i] = r.main_cc_frac

    feats = [np.log2(np.maximum(n_cells, 1.0)), dens, area, main_cc]
    if series.expr_scale_mode == "raw_counts":
        feats.append(q75)

    z_max = np.zeros(S, dtype=np.float64)
    for f in feats:
        med, sc = _robust_mad(f)
        # One-sided negative drop z-score
        zf = np.where(np.isfinite(f), np.maximum(0.0, (med - f) / sc), 0.0)
        z_max = np.maximum(z_max, zf)

    verdicts = []
    for i in range(S):
        if n_cells[i] < 5 or z_max[i] >= k_excl:
            verdicts.append("Exclude")
        elif z_max[i] >= k_flag:
            verdicts.append("Flag")
        else:
            verdicts.append("Keep")
    return verdicts


def run_baseline_scater_single_slice(series: SeriesData) -> List[str]:
    """Tier 1 Baseline B0: Single-slice scater/MAD QC (no 3D cross-slice geometry/continuity).

    Uses absolute low-cell / low-UMI / extreme cell-level dispersion heuristics typical of
    2D single-slice pipelines applied slice-by-slice.
    """
    S = series.n_slices
    verdicts = []
    n_cells = np.array([s.coords.shape[0] for s in series.slices], dtype=np.float64)
    med_n = float(np.median(n_cells[n_cells >= 5])) if np.any(n_cells >= 5) else 100.0
    q75s = []
    for s in series.slices:
        if series.expr_scale_mode == "raw_counts" and s.total_counts is not None and s.coords.shape[0] >= 5:
            q75s.append(float(np.nanpercentile(s.total_counts, 75)))
    med_q = float(np.median(q75s)) if q75s else 500.0

    for i, s in enumerate(series.slices):
        n = s.coords.shape[0]
        if n < 50 or n < 0.25 * med_n:
            verdicts.append("Exclude")
            continue
        if series.expr_scale_mode == "raw_counts" and s.total_counts is not None:
            q = float(np.nanpercentile(s.total_counts, 75))
            if q < 50.0 or q < 0.35 * med_q:
                verdicts.append("Exclude")
                continue
            if q < 0.55 * med_q or n < 0.45 * med_n:
                verdicts.append("Flag")
                continue
        elif n < 0.45 * med_n:
            verdicts.append("Flag")
            continue
        verdicts.append("Keep")
    return verdicts


def run_baseline_neighbor_raw(series: SeriesData, k_excl: float = 3.5, k_flag: float = 2.3) -> List[str]:
    """Tier 1 Baseline B2: Naive uncalibrated adjacent-neighbor residual Z-score.

    Uses only +/-1 adjacent difference with NO dual-pool peeling, NO global trend,
    NO species-balanced calibration, and NO rigid pre-alignment.
    """
    S = series.n_slices
    n_cells = np.array([s.coords.shape[0] for s in series.slices], dtype=np.float64)
    q75 = np.full(S, np.nan)
    dens = np.full(S, np.nan)
    area = np.full(S, np.nan)
    main_cc = np.full(S, np.nan)

    h_list = []
    for s in series.slices:
        if s.coords.shape[0] >= 30:
            hi, _ = estimate_slice_spacing(s.coords)
            if np.isfinite(hi):
                h_list.append(hi)
    char_h = float(np.median(h_list)) if h_list else 1.0

    for i, s in enumerate(series.slices):
        n = s.coords.shape[0]
        if n < 5:
            continue
        if series.expr_scale_mode == "raw_counts" and s.total_counts is not None:
            q75[i] = np.log2(float(np.nanpercentile(s.total_counts, 75)) + 1.0)
        if n >= 30:
            dens[i] = compute_k_density(s.coords, k=30, max_query=15000)
        g = build_local_grid(s.coords, char_h)
        r = rasterize_slice(s.coords, g, total_counts=None)
        area[i] = np.log2(r.area_phys + 1e-6) if r.area_phys > 0 else np.nan
        main_cc[i] = r.main_cc_frac

    feats = [dens, area, main_cc]
    if series.expr_scale_mode == "raw_counts":
        feats.append(q75)

    z_max = np.zeros(S, dtype=np.float64)
    for f in feats:
        diffs = np.zeros(S, dtype=np.float64)
        for i in range(S):
            if not np.isfinite(f[i]):
                continue
            nbrs = [f[j] for j in (i - 1, i + 1) if 0 <= j < S and np.isfinite(f[j])]
            if nbrs:
                diffs[i] = max(0.0, float(np.mean(nbrs)) - f[i])
        med, sc = _robust_mad(diffs)
        zf = np.maximum(0.0, (diffs - med) / max(sc, 0.08))
        z_max = np.maximum(z_max, zf)

    # Naive HVG cosine jump (Flag only)
    c_flag = np.zeros(S, dtype=bool)
    if series.hvg_pseudobulk is not None and S >= 4:
        pb = series.hvg_pseudobulk.astype(np.float64)
        pb = pb / np.maximum(np.linalg.norm(pb, axis=1, keepdims=True), 1e-8)
        cd = np.zeros(S, dtype=np.float64)
        for i in range(1, S - 1):
            dl = 1.0 - float(np.dot(pb[i], pb[i - 1]))
            dr = 1.0 - float(np.dot(pb[i], pb[i + 1]))
            cd[i] = 0.5 * (dl + dr)
        med_c, sc_c = _robust_mad(cd)
        c_flag = (cd - med_c) / max(sc_c, 0.03) >= k_flag

    verdicts = []
    for i in range(S):
        if n_cells[i] < 5 or z_max[i] >= k_excl:
            verdicts.append("Exclude")
        elif z_max[i] >= k_flag or c_flag[i]:
            verdicts.append("Flag")
        else:
            verdicts.append("Keep")
    return verdicts


def exact_set_difference_collateral(
    orig_verdicts: List[str],
    pert_verdicts: List[str],
    target_indices: List[int],
) -> Dict[str, float]:
    """Exact set-difference collateral damage rate on non-target originally-Keep slices."""
    tset = set(target_indices)
    S = len(orig_verdicts)
    orig_excl = {i for i, v in enumerate(orig_verdicts) if v == "Exclude"}
    pert_excl = {i for i, v in enumerate(pert_verdicts) if v == "Exclude"}
    orig_any = {i for i, v in enumerate(orig_verdicts) if v in ("Exclude", "Flag")}
    pert_any = {i for i, v in enumerate(pert_verdicts) if v in ("Exclude", "Flag")}

    n_other_non_excl = max(1, sum(1 for i in range(S) if i not in tset and i not in orig_excl))
    n_other_keep = max(1, sum(1 for i in range(S) if i not in tset and i not in orig_any))

    new_excl = (pert_excl - orig_excl) - tset
    new_any = (pert_any - orig_any) - tset
    return {
        "n_coll_excl": int(len(new_excl)),
        "n_coll_any": int(len(new_any)),
        "rate_coll_excl": float(len(new_excl) / n_other_non_excl),
        "rate_coll_any": float(len(new_any) / n_other_keep),
    }


def mask_dice_score(pred_idx: Optional[List[int]], gt_mask: Optional[np.ndarray]) -> float:
    """Compute cell-level Dice between predicted SpatialMask indices and ground-truth boolean mask."""
    if gt_mask is None or not np.any(gt_mask):
        return float("nan")
    if not pred_idx:
        return 0.0
    pred = np.zeros(len(gt_mask), dtype=bool)
    valid = [i for i in pred_idx if 0 <= i < len(gt_mask)]
    pred[valid] = True
    inter = int(np.logical_and(pred, gt_mask).sum())
    denom = int(pred.sum() + gt_mask.sum())
    return float(2.0 * inter / max(denom, 1))
