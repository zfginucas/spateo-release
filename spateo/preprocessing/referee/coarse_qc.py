"""Stage 1: Coordinate-invariant coarse pre-screen executed BEFORE rigid pre-alignment.

Purpose: Isolate chain-breaking catastrophic slices (empty, dead capture, shattered,
or extreme biological order spikes) using strictly rotation/translation/mirror-invariant
physics so they cannot jam Stage 2 rigid pre-alignment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .config import RefereeConfig, SeriesProfile
from .geometry import build_local_grid, rasterize_slice
from .io_profile import SeriesData


@dataclass
class CoarseQCResult:
    """Output of Stage 1 coordinate-invariant coarse pre-screening."""

    empty_indices: List[int] = field(default_factory=list)
    isolated_indices: List[int] = field(default_factory=list)
    surviving_indices: List[int] = field(default_factory=list)
    reasons: Dict[int, List[str]] = field(default_factory=dict)


def _hvg_cosine_dist(pb: np.ndarray, i: int, j: int) -> float:
    a = pb[i].astype(np.float64)
    b = pb[j].astype(np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 1.0
    return float(1.0 - np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def run_coarse_qc(
    series: SeriesData,
    profile: SeriesProfile,
    cfg: RefereeConfig,
) -> CoarseQCResult:
    """Identify catastrophic slices using strictly coordinate-invariant metrics."""
    S = series.n_slices
    reasons: Dict[int, List[str]] = {}
    empty_indices: List[int] = []
    isolated_set = set()

    n_cells = np.array([s.coords.shape[0] for s in series.slices], dtype=np.int64)
    nonempty = [i for i in range(S) if n_cells[i] >= cfg.empty_min_cells]
    med_n = float(np.median(n_cells[nonempty])) if nonempty else 0.0

    q75s = np.full(S, np.nan, dtype=np.float64)
    areas = np.zeros(S, dtype=np.float64)
    main_ccs = np.zeros(S, dtype=np.float64)

    for i, sl in enumerate(series.slices):
        if n_cells[i] < cfg.empty_min_cells:
            empty_indices.append(i)
            isolated_set.add(i)
            reasons.setdefault(i, []).append("empty_slice_lt5")
            continue

        if series.expr_scale_mode == "raw_counts" and sl.total_counts is not None:
            tc_fin = sl.total_counts[np.isfinite(sl.total_counts)]
            if tc_fin.size >= cfg.empty_min_cells:
                q75s[i] = float(np.percentile(tc_fin, 75))

        g_loc = build_local_grid(sl.coords, profile.char_spacing_h, cfg.grid_min_res, cfg.grid_max_res)
        rast = rasterize_slice(sl.coords, g_loc, total_counts=None)
        areas[i] = rast.area_phys
        main_ccs[i] = rast.main_cc_frac

    q75_med = float(np.nanmedian(q75s)) if np.any(np.isfinite(q75s)) else float("nan")
    area_pos = areas[areas > 0]
    area_med = float(np.median(area_pos)) if area_pos.size > 0 else 0.0
    cc_pos = main_ccs[main_ccs > 0]
    cc_med = float(np.median(cc_pos)) if cc_pos.size > 0 else 1.0

    for i in nonempty:
        # 1. Extreme cell-count collapse (<10% median AND <50 cells)
        if med_n > 0 and n_cells[i] < 50 and (n_cells[i] / med_n) < 0.10:
            isolated_set.add(i)
            reasons.setdefault(i, []).append("coarse_severe_count_collapse")

        # 2. Absolute capture floor (E_floor)
        if (
            series.expr_scale_mode == "raw_counts"
            and np.isfinite(q75s[i])
            and np.isfinite(q75_med)
            and q75s[i] < cfg.e_floor_abs_q75
            and q75s[i] < cfg.e_floor_rel_series_med * q75_med
        ):
            isolated_set.add(i)
            reasons.setdefault(i, []).append("coarse_e_floor")

        # 3. Severe fragmentation drop (>0.60 below series median)
        if (cc_med - main_ccs[i]) > cfg.coarse_frag_drop_floor:
            isolated_set.add(i)
            reasons.setdefault(i, []).append("coarse_severe_fragmentation")

        # 4. Catastrophic area collapse (<20% of flanking neighbors median; interior only)
        if 0 < i < S - 1:
            nbr_areas = [areas[j] for j in (i - 1, i + 1) if areas[j] > 0]
            if nbr_areas and area_med > 0:
                ref_a = float(np.median(nbr_areas))
                if (areas[i] / (ref_a + 1e-12)) < cfg.coarse_area_frac_floor:
                    isolated_set.add(i)
                    reasons.setdefault(i, []).append("coarse_area_collapse")

    # 5. Extreme biological order V-spike (LR >= 5.0 AND d_cos >= 3x series median step)
    if series.hvg_pseudobulk is not None and len(nonempty) >= 4:
        pb = series.hvg_pseudobulk
        adj_d = [_hvg_cosine_dist(pb, nonempty[k], nonempty[k + 1]) for k in range(len(nonempty) - 1)]
        med_step = float(np.median(adj_d)) if adj_d else 0.0
        for k in range(1, len(nonempty) - 1):
            im, ic, ip = nonempty[k - 1], nonempty[k], nonempty[k + 1]
            d_l = _hvg_cosine_dist(pb, ic, im)
            d_r = _hvg_cosine_dist(pb, ic, ip)
            d_skip = _hvg_cosine_dist(pb, im, ip)
            lr = (d_l + d_r) / (2.0 * d_skip + 1e-3)
            mean_d = 0.5 * (d_l + d_r)
            if lr >= cfg.coarse_cont_lr_floor and mean_d > max(0.15, 3.0 * med_step):
                isolated_set.add(ic)
                reasons.setdefault(ic, []).append(f"coarse_order_spike_LR={lr:.2f}")

    # Safety floor: never isolate more than 50% of non-empty slices prior to alignment
    non_empty_iso = [i for i in sorted(isolated_set) if i not in empty_indices]
    max_iso = max(0, len(nonempty) - max(cfg.min_pool_abs, int(np.ceil(0.5 * len(nonempty)))))
    if len(non_empty_iso) > max_iso:
        # Keep only empty slices + the top-most severe ones (priority: e_floor/count > frag > order)
        keep_iso = set(empty_indices)
        prio = sorted(
            non_empty_iso,
            key=lambda idx: (
                0 if any("e_floor" in r or "count_collapse" in r for r in reasons.get(idx, [])) else 1,
                idx,
            ),
        )[:max_iso]
        keep_iso.update(prio)
        isolated_set = keep_iso

    isolated_indices = sorted(isolated_set)
    surviving_indices = [i for i in range(S) if i not in isolated_set]
    return CoarseQCResult(
        empty_indices=empty_indices,
        isolated_indices=isolated_indices,
        surviving_indices=surviving_indices,
        reasons=reasons,
    )
