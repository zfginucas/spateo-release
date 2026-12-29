"""Multi-objective downstream 3D reconstruction utility oracle (Pool A ONLY for Head B training!).

Measures BOTH:
  1. L_expr: 3D spatial capture/density field & HVG expression reconstruction error
  2. L_geom: 3D tissue silhouette IoU error & geometric continuity drift

Compares 3 concrete downstream actions on a clean 5-slice window [t-2, t-1, t, t+1, t+2]:
  - Keep: use perturbed slice t directly
  - Exclude: drop slice t and linearly interpolate its 2D spatial fields & profile from (t-1, t+1)
  - Flag+Mask: keep unmasked cells of slice t and impute ONLY the masked region from (t-1, t+1)
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..geometry import build_common_grid, rasterize_slice
from ..io_profile import SeriesData


def _field_rmse(a: np.ndarray, b: np.ndarray, domain: np.ndarray) -> float:
    valid = domain & np.isfinite(a) & np.isfinite(b)
    if not np.any(valid):
        return 0.0
    diff = a[valid] - b[valid]
    return float(np.sqrt(np.mean(diff * diff)))


def _cos_err(u: np.ndarray, v: np.ndarray) -> float:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-8 or nv < 1e-8:
        return 0.0
    return float(1.0 - np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))


def evaluate_window_utility(
    clean_series: SeriesData,
    pert_series: SeriesData,
    target_idx: int,
    char_h: float,
    mask_cells: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute multi-objective downstream 3D reconstruction errors & utility gains for target_idx."""
    t = target_idx
    if t <= 0 or t >= clean_series.n_slices - 1:
        return {
            "L_expr_keep": 0.0,
            "L_expr_excl": 0.0,
            "L_expr_mask": 0.0,
            "L_geom_keep": 0.0,
            "L_geom_excl": 0.0,
            "L_geom_mask": 0.0,
            "L_tot_keep": 0.0,
            "L_tot_excl": 0.0,
            "L_tot_mask": 0.0,
            "gain_excl": 0.0,
            "gain_mask": 0.0,
        }

    # Build shared evaluation grid over the clean flanking window [t-1, t, t+1]
    win_coords = [
        clean_series.slices[t - 1].coords,
        clean_series.slices[t].coords,
        clean_series.slices[t + 1].coords,
    ]
    grid = build_common_grid(win_coords, char_h, min_res=48, max_res=160)

    has_raw = clean_series.expr_scale_mode == "raw_counts"
    r_prev = rasterize_slice(
        clean_series.slices[t - 1].coords,
        grid,
        total_counts=clean_series.slices[t - 1].total_counts if has_raw else None,
    )
    r_next = rasterize_slice(
        clean_series.slices[t + 1].coords,
        grid,
        total_counts=clean_series.slices[t + 1].total_counts if has_raw else None,
    )
    r_gt = rasterize_slice(
        clean_series.slices[t].coords,
        grid,
        total_counts=clean_series.slices[t].total_counts if has_raw else None,
    )
    r_pert = rasterize_slice(
        pert_series.slices[t].coords,
        grid,
        total_counts=pert_series.slices[t].total_counts if has_raw else None,
    )

    # z-weighted neighbor linear interpolation (the "Exclude + interpolate" reconstruction)
    z = clean_series.z_coords
    dz_tot = max(abs(z[t + 1] - z[t - 1]), 1e-6)
    lam = float(abs(z[t + 1] - z[t]) / dz_tot)

    rho_interp = lam * r_prev.log_density + (1.0 - lam) * r_next.log_density
    sil_interp = (r_prev.silhouette & r_next.silhouette) | (
        (lam * r_prev.silhouette.astype(float) + (1.0 - lam) * r_next.silhouette.astype(float)) >= 0.5
    )

    if has_raw:
        u_prev = r_prev.log_umi_med
        u_next = r_next.log_umi_med
        both_u = np.isfinite(u_prev) & np.isfinite(u_next)
        u_interp = np.where(
            both_u,
            lam * np.nan_to_num(u_prev) + (1.0 - lam) * np.nan_to_num(u_next),
            np.where(np.isfinite(u_prev), u_prev, u_next),
        )
    else:
        u_interp = np.full_like(r_gt.log_umi_med, np.nan)

    # Build Flag+Mask reconstruction if a localized cell mask is provided
    if mask_cells is not None and len(mask_cells) == len(r_pert.cell_ix) and np.any(mask_cells):
        # Project cell mask to grid bins
        grid_mask = np.zeros((grid.nx, grid.ny), dtype=bool)
        v_m = mask_cells & (r_pert.cell_ix >= 0) & (r_pert.cell_iy >= 0)
        grid_mask[r_pert.cell_ix[v_m], r_pert.cell_iy[v_m]] = True
        rho_mask = np.where(grid_mask, rho_interp, r_pert.log_density)
        u_mask = np.where(grid_mask, u_interp, r_pert.log_umi_med) if has_raw else u_interp
        sil_mask = np.where(grid_mask, sil_interp, r_pert.silhouette)
    else:
        rho_mask = r_pert.log_density
        u_mask = r_pert.log_umi_med
        sil_mask = r_pert.silhouette

    # Evaluation support domain = union of GT and flanking silhouettes
    dom = r_gt.silhouette | sil_interp

    # 1. Objective 1A: Spatial Cell-Density Field Error (dimensionless)
    dens_scale = max(float(np.median(r_gt.log_density[r_gt.silhouette])) if np.any(r_gt.silhouette) else 1.0, 1.0)
    e_rho_keep = _field_rmse(r_pert.log_density, r_gt.log_density, dom) / dens_scale
    e_rho_excl = _field_rmse(rho_interp, r_gt.log_density, dom) / dens_scale
    e_rho_mask = _field_rmse(rho_mask, r_gt.log_density, dom) / dens_scale

    # 1. Objective 1B: Spatial Transcriptomic Capture Field Error (log2 UMI)
    if has_raw and np.any(np.isfinite(r_gt.log_umi_med)):
        u_gt_f = r_gt.log_umi_med
        u_keep_f = np.where(np.isfinite(r_pert.log_umi_med), r_pert.log_umi_med, 0.0)
        u_excl_f = np.where(np.isfinite(u_interp), u_interp, 0.0)
        u_mask_f = np.where(np.isfinite(u_mask), u_mask, 0.0)
        # Scale by ~1.5 log2 units (a 65% capture drop -> error ~1.0)
        e_u_keep = _field_rmse(u_keep_f, u_gt_f, r_gt.silhouette) / 1.5
        e_u_excl = _field_rmse(u_excl_f, u_gt_f, r_gt.silhouette) / 1.5
        e_u_mask = _field_rmse(u_mask_f, u_gt_f, r_gt.silhouette) / 1.5
    else:
        e_u_keep = e_u_excl = e_u_mask = 0.0

    # HVG pseudobulk continuity error (captures biological C_swap / C_foreign!)
    if clean_series.hvg_pseudobulk is not None and pert_series.hvg_pseudobulk is not None:
        pb_gt = clean_series.hvg_pseudobulk[t]
        pb_keep = pert_series.hvg_pseudobulk[t]
        pb_excl = lam * clean_series.hvg_pseudobulk[t - 1] + (1.0 - lam) * clean_series.hvg_pseudobulk[t + 1]
        e_pb_keep = _cos_err(pb_keep, pb_gt) * 3.0
        e_pb_excl = _cos_err(pb_excl, pb_gt) * 3.0
        e_pb_mask = e_pb_keep
    else:
        e_pb_keep = e_pb_excl = e_pb_mask = 0.0

    L_expr_keep = float(0.35 * e_rho_keep + 0.45 * e_u_keep + 0.20 * e_pb_keep)
    L_expr_excl = float(0.35 * e_rho_excl + 0.45 * e_u_excl + 0.20 * e_pb_excl)
    L_expr_mask = float(0.35 * e_rho_mask + 0.45 * e_u_mask + 0.20 * e_pb_mask)

    # 2. Objective 2: 3D Geometric Silhouette & Topology Fidelity Error
    def _sil_err(sil_pred: np.ndarray) -> float:
        inter = int(np.logical_and(sil_pred, r_gt.silhouette).sum())
        union = int(np.logical_or(sil_pred, r_gt.silhouette).sum())
        return 1.0 - float(inter / (union + 1e-12)) if union > 0 else 1.0

    topo_pen_keep = abs(r_pert.main_cc_frac - r_gt.main_cc_frac) + 2.5 * abs(r_pert.hole_ratio - r_gt.hole_ratio)
    L_geom_keep = float(_sil_err(r_pert.silhouette) + 0.65 * topo_pen_keep)
    L_geom_excl = float(_sil_err(sil_interp))
    L_geom_mask = float(_sil_err(sil_mask))

    # Balanced multi-objective composite error:
    # A slice harms 3D reconstruction if it breaks expression capture, density, OR geometry!
    L_tot_keep = 0.50 * L_expr_keep + 0.50 * L_geom_keep
    L_tot_excl = 0.50 * L_expr_excl + 0.50 * L_geom_excl
    L_tot_mask = 0.50 * L_expr_mask + 0.50 * L_geom_mask

    # Channel-specific & joint utility gains (so severe UMI collapse is NOT masked by intact silhouette!)
    gain_u = float(e_u_keep - e_u_excl) if has_raw else -1.0
    gain_rho = float(e_rho_keep - e_rho_excl)
    gain_geom = float(L_geom_keep - L_geom_excl)
    gain_joint = float(L_tot_keep - L_tot_excl)
    # Exclude is beneficial if joint reconstruction improves OR any single physical modality suffers
    # catastrophic net loss (>0.12 worse than neighbor interpolation!)
    gain_excl_multi = float(max(gain_joint, 0.55 * gain_u - 0.08, 0.55 * gain_rho - 0.06, 0.55 * gain_geom - 0.05))
    gain_mask_multi = float(
        max(L_tot_keep - L_tot_mask, 0.60 * (e_u_keep - e_u_mask), 0.60 * (e_rho_keep - e_rho_mask))
    )

    return {
        "L_expr_keep": L_expr_keep,
        "L_expr_excl": L_expr_excl,
        "L_expr_mask": L_expr_mask,
        "L_geom_keep": L_geom_keep,
        "L_geom_excl": L_geom_excl,
        "L_geom_mask": L_geom_mask,
        "L_tot_keep": L_tot_keep,
        "L_tot_excl": L_tot_excl,
        "L_tot_mask": L_tot_mask,
        "gain_excl": gain_excl_multi,
        "gain_mask": gain_mask_multi,
    }
