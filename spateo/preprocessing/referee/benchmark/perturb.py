"""Deterministic synthetic defect injector shared identically across Pool A, Pool B, and Pool C.

Never mutates the source SeriesData. Returns (perturbed_series, target_indices, gt_masks_by_idx).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..io_profile import SeriesData, SliceData


@dataclass(frozen=True)
class PerturbSpec:
    """Immutable specification of a single benchmark perturbation trial."""

    trial_id: str
    series_id: str
    target_idx: int
    kind: str  # E_global | E_local | D_global | D_local | M_missing | M_hole | M_frag | C_swap | C_foreign | COMPOUND_mild | CONSEC_E | CONSEC_M | CONSEC_D
    severity: float
    block_len: int = 1
    seed: int = 42
    expected_tier: str = "Exclude"  # "Keep" (hard neg) | "Flag" | "Exclude"


def _clone_slice(sl: SliceData) -> SliceData:
    return SliceData(
        name=sl.name,
        z=sl.z,
        coords=sl.coords.copy(),
        total_counts=sl.total_counts.copy() if sl.total_counts is not None else None,
        n_genes=sl.n_genes.copy() if sl.n_genes is not None else None,
        labels=sl.labels.copy() if sl.labels is not None else None,
        chip_id=sl.chip_id,
        landmark_idx=sl.landmark_idx.copy() if sl.landmark_idx is not None else None,
        landmark_pca=sl.landmark_pca.copy() if sl.landmark_pca is not None else None,
    )


def _clone_series(series: SeriesData) -> SeriesData:
    return SeriesData(
        series_id=series.series_id,
        group=series.group,
        tech=series.tech,
        expr_scale_mode=series.expr_scale_mode,
        slices=[_clone_slice(s) for s in series.slices],
        label_vocab=list(series.label_vocab),
        hvg_pseudobulk=series.hvg_pseudobulk.copy() if series.hvg_pseudobulk is not None else None,
        hvg_names=list(series.hvg_names),
        source_meta=dict(series.source_meta),
    )


def _subset_slice(sl: SliceData, keep_mask: np.ndarray) -> None:
    sl.coords = sl.coords[keep_mask]
    if sl.total_counts is not None:
        sl.total_counts = sl.total_counts[keep_mask]
    if sl.n_genes is not None:
        sl.n_genes = sl.n_genes[keep_mask]
    if sl.labels is not None:
        sl.labels = sl.labels[keep_mask]
    sl.landmark_idx = None
    sl.landmark_pca = None


def _attenuate_umi(tc: np.ndarray, drop_frac: float, rng: np.random.Generator) -> np.ndarray:
    keep_p = float(np.clip(1.0 - drop_frac, 0.01, 1.0))
    # Exact binomial thinning preserves realistic low-count Poisson/binomial variance
    tc_int = np.maximum(np.round(tc), 0).astype(np.int64)
    # Cap huge Visium counts smoothly via Gaussian approximation if > 1e6
    out = np.empty_like(tc, dtype=np.float32)
    big = tc_int > 1000000
    if np.any(~big):
        out[~big] = rng.binomial(tc_int[~big], keep_p).astype(np.float32)
    if np.any(big):
        out[big] = (tc[big] * keep_p).astype(np.float32)
    return out


def _apply_single_defect(
    ser: SeriesData,
    idx: int,
    kind: str,
    severity: float,
    rng: np.random.Generator,
) -> Optional[np.ndarray]:
    """Mutate slice `idx` in-place inside cloned `ser`. Return optional cell-level gt_mask."""
    sl = ser.slices[idx]
    n = sl.coords.shape[0]
    if n < 20:
        return None

    if kind == "E_global":
        if sl.total_counts is not None:
            sl.total_counts = _attenuate_umi(sl.total_counts, severity, rng)
        return None

    if kind == "E_local":
        # Pick a contiguous circular patch covering `severity` fraction of cells, drop UMI by 80%
        c_idx = int(rng.integers(0, n))
        center = sl.coords[c_idx]
        d = np.linalg.norm(sl.coords - center, axis=1)
        r_thr = float(np.percentile(d, np.clip(severity * 100.0, 5.0, 75.0)))
        patch = d <= r_thr
        if sl.total_counts is not None:
            sl.total_counts[patch] = _attenuate_umi(sl.total_counts[patch], 0.80, rng)
        return patch

    if kind == "D_global":
        keep_p = float(np.clip(1.0 - severity, 0.05, 0.99))
        keep = rng.random(n) < keep_p
        if np.sum(keep) < 5:
            keep[:5] = True
        _subset_slice(sl, keep)
        return None

    if kind == "D_local":
        # Thin density by 82% inside a contiguous spatial disk covering `severity` of cells
        c_idx = int(rng.integers(0, n))
        center = sl.coords[c_idx]
        d = np.linalg.norm(sl.coords - center, axis=1)
        r_thr = float(np.percentile(d, np.clip(severity * 100.0, 8.0, 65.0)))
        in_patch = d <= r_thr
        keep = (~in_patch) | (rng.random(n) < 0.18)
        if np.sum(keep) < 20:
            keep[:20] = True
        patch_after = in_patch[keep]
        _subset_slice(sl, keep)
        return patch_after

    if kind == "M_missing":
        # Cut a clean half-plane removing `severity` fraction of cells along a random angle
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        proj = sl.coords[:, 0] * np.cos(ang) + sl.coords[:, 1] * np.sin(ang)
        thr = float(np.percentile(proj, np.clip(severity * 100.0, 3.0, 80.0)))
        keep = proj >= thr
        if np.sum(keep) < 20:
            keep[:20] = True
        _subset_slice(sl, keep)
        return None

    if kind == "M_hole":
        # Punch an interior circular hole near tissue median center covering `severity` area fraction
        med = np.median(sl.coords, axis=0)
        d = np.linalg.norm(sl.coords - med, axis=1)
        # Small random offset within inner 30% radius so hole remains strictly enclosed
        r30 = float(np.percentile(d, 30))
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        center = med + 0.35 * r30 * np.array([np.cos(ang), np.sin(ang)])
        dc = np.linalg.norm(sl.coords - center, axis=1)
        r_hole = float(np.percentile(dc, np.clip(severity * 100.0, 1.5, 45.0)))
        keep = dc > r_hole
        if np.sum(keep) < 20:
            keep[:20] = True
        # Cells in thin ring bordering the hole serve as gt_mask
        ring = (dc <= r_hole * 1.25)[keep]
        _subset_slice(sl, keep)
        return ring

    if kind == "M_frag":
        # Carve 1 or 2 clean transverse clefts splitting tissue into disconnected fragments
        ang = float(rng.uniform(0.0, np.pi))
        proj = sl.coords[:, 0] * np.cos(ang) + sl.coords[:, 1] * np.sin(ang)
        p_lo, p_hi = float(np.percentile(proj, 5)), float(np.percentile(proj, 95))
        span = max(p_hi - p_lo, 1e-6)
        gap_w = max(0.10, min(0.28, 0.35 * severity)) * span
        # Split near 38% and (if severe) 65% of span
        mid1 = p_lo + 0.42 * span
        keep = np.abs(proj - mid1) > (0.5 * gap_w)
        if severity >= 0.45:
            mid2 = p_lo + 0.72 * span
            keep &= np.abs(proj - mid2) > (0.4 * gap_w)
        if np.sum(keep) < 20:
            keep[:20] = True
        _subset_slice(sl, keep)
        return None

    if kind == "C_swap":
        # Swap biological identity (labels + HVG pseudobulk) with a distant slice in same series
        # Keep capture depth aligned with swapped cell types so C_swap tests pure misordering (not fake E drop!)
        S = ser.n_slices
        far_cands = [j for j in range(S) if abs(j - idx) >= max(4, S // 3) and ser.slices[j].coords.shape[0] >= 50]
        if not far_cands:
            far_cands = [0 if idx >= S // 2 else S - 1]
        far_idx = int(far_cands[int(rng.integers(0, len(far_cands)))])
        if ser.hvg_pseudobulk is not None:
            ser.hvg_pseudobulk[idx] = ser.hvg_pseudobulk[far_idx].copy()
        if sl.labels is not None and ser.slices[far_idx].labels is not None:
            far_l = ser.slices[far_idx].labels
            pick = rng.integers(0, len(far_l), size=n)
            sl.labels = far_l[pick].astype(np.int32)
            if sl.total_counts is not None and ser.slices[far_idx].total_counts is not None:
                far_tc = ser.slices[far_idx].total_counts
                # Rescale matched far_tc to preserve local series median UMI scale (pure misorder, zero E artifact)
                med_cur = float(np.nanmedian(sl.total_counts)) + 1e-6
                med_far = float(np.nanmedian(far_tc)) + 1e-6
                sl.total_counts = (far_tc[pick] * (med_cur / med_far)).astype(np.float32)
        return None

    if kind == "C_foreign":
        # Foreign / contaminated biological profile (orthogonal shuffled gene profile + shifted labels)
        if ser.hvg_pseudobulk is not None:
            v = ser.hvg_pseudobulk[idx].copy()
            perm = rng.permutation(len(v))
            ser.hvg_pseudobulk[idx] = (1.0 - severity) * v + severity * v[perm]
        if sl.labels is not None and len(ser.label_vocab) >= 2:
            n_vocab = len(ser.label_vocab)
            flip = rng.random(n) < severity
            sl.labels[flip] = ((sl.labels[flip] + 1) % n_vocab).astype(np.int32)
        return None

    raise ValueError(f"Unknown defect kind={kind}")


def apply_perturbation(
    series: SeriesData,
    spec: PerturbSpec,
) -> Tuple[SeriesData, List[int], Dict[int, np.ndarray]]:
    """Apply PerturbSpec to a deep-cloned copy of `series` and return (ser, target_indices, gt_masks)."""
    ser = _clone_series(series)
    rng = np.random.default_rng(spec.seed)
    t = spec.target_idx
    gt_masks: Dict[int, np.ndarray] = {}

    if spec.kind == "COMPOUND_mild":
        # Multi-defect compound slice: mild E_global + mild D_global + mild M_missing
        # Each individual defect is moderate (~severity), testing joint utility detection!
        _apply_single_defect(ser, t, "E_global", min(0.55, 0.90 * spec.severity), rng)
        _apply_single_defect(ser, t, "D_global", min(0.55, 0.85 * spec.severity), rng)
        _apply_single_defect(ser, t, "M_missing", min(0.35, 0.55 * spec.severity), rng)
        return ser, [t], gt_masks

    if spec.kind.startswith("CONSEC_"):
        base_kind = {
            "CONSEC_E": "E_global",
            "CONSEC_M": "M_missing",
            "CONSEC_D": "D_global",
        }[spec.kind]
        targets = [t + k for k in range(spec.block_len) if 0 <= (t + k) < ser.n_slices]
        # Use same orientation for consecutive missing edge to make the test HARDEST!
        shared_ang = float(rng.uniform(0.0, 2.0 * np.pi))
        for idx in targets:
            if base_kind == "M_missing":
                sl = ser.slices[idx]
                if sl.coords.shape[0] >= 20:
                    proj = sl.coords[:, 0] * np.cos(shared_ang) + sl.coords[:, 1] * np.sin(shared_ang)
                    thr = float(np.percentile(proj, np.clip(spec.severity * 100.0, 5.0, 80.0)))
                    keep = proj >= thr
                    if np.sum(keep) >= 20:
                        _subset_slice(sl, keep)
            else:
                _apply_single_defect(ser, idx, base_kind, spec.severity, rng)
        return ser, targets, gt_masks

    mask = _apply_single_defect(ser, t, spec.kind, spec.severity, rng)
    if mask is not None:
        gt_masks[t] = mask
    return ser, [t], gt_masks
