"""Stage 3 (Route 2 Core): Unified Multi-Scale 3D Prediction Residual Field Engine.

Computes the 12 dimensionless non-negative physical residuals across 3 orthogonal fields
(Geometry/Density, Capture Intensity, Biological Continuity), native cell-level SpatialMasks,
global Huber-LOESS trend dips (consecutive bad-slice defense), and explicit status codes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

from .config import RESIDUAL_NAMES, RefereeConfig, SeriesProfile
from .geometry import (
    GridSpec,
    SliceRaster,
    build_common_grid,
    build_local_grid,
    compute_k_density,
    rasterize_slice,
)
from .io_profile import SeriesData
from .trend_peeling import compute_smooth_trend_dip


@dataclass
class PrecomputedSlicePrimitives:
    """Per-slice quantities computed ONCE per series (independent of reference pools)."""

    effective_aligned: bool
    grid_common: Optional[GridSpec]
    rasters: List[SliceRaster]
    n_cells: np.ndarray  # (S,) int64
    q75_global: np.ndarray  # (S,) float64
    log2_q75: np.ndarray  # (S,) float64
    k30_density: np.ndarray  # (S,) float64
    log2_area: np.ndarray  # (S,) float64
    area_phys: np.ndarray  # (S,) float64
    main_cc_frac: np.ndarray  # (S,) float64
    n_cc: np.ndarray  # (S,) int32
    hole_ratio: np.ndarray  # (S,) float64
    # Per-slice cell-type capture tables (only if raw_counts & n_labels_eff >= 2)
    label_props: Optional[np.ndarray]  # (S, L) float64 smoothed proportions
    label_counts: Optional[np.ndarray]  # (S, L) int32
    label_q75: Optional[np.ndarray]  # (S, L) float64
    hvg_pb_norm: Optional[np.ndarray]  # (S, K) float64 L2-normalized HVG pseudobulk
    dz_med: float


@dataclass
class ResidualEvalOutput:
    """Output of evaluating all 12 dimensionless residuals for a given (pool_geom, pool_expr, pool_cont)."""

    residuals: np.ndarray  # (S, 12) float64 >= 0
    active_mask: np.ndarray  # (S, 12) bool
    status_hints: List[Dict[str, str]]  # length S, pre-threshold status (PASS/INFO/SKIP_*/ENDPOINT_EXEMPT)
    is_edge_geom: np.ndarray  # (S,) bool one-sided in pool_geom
    is_edge_expr: np.ndarray  # (S,) bool one-sided in pool_expr
    e_floor_triggered: np.ndarray  # (S,) bool hard physical capture floor
    empty_triggered: np.ndarray  # (S,) bool hard physical empty (<5 cells)
    chip_shift_detected: bool
    mask_cap_cells: List[Optional[np.ndarray]]  # per-slice bool cell mask from E2
    mask_thin_cells: List[Optional[np.ndarray]]  # per-slice bool cell mask from D2
    mask_hole_cells: List[Optional[np.ndarray]]  # per-slice bool cell mask from M2
    notes: List[List[str]] = field(default_factory=list)


def precompute_primitives(
    series: SeriesData,
    coords_used: List[np.ndarray],
    profile: SeriesProfile,
    effective_aligned: bool,
    cfg: RefereeConfig,
) -> PrecomputedSlicePrimitives:
    """Compute per-slice rasters, density, capture, and biological summaries once."""
    S = series.n_slices
    n_cells = np.array([c.shape[0] for c in coords_used], dtype=np.int64)
    grid_common = (
        build_common_grid(coords_used, profile.char_spacing_h, cfg.grid_min_res, cfg.grid_max_res)
        if effective_aligned
        else None
    )

    rasters: List[SliceRaster] = []
    q75_global = np.full(S, np.nan, dtype=np.float64)
    k30_density = np.full(S, np.nan, dtype=np.float64)
    area_phys = np.zeros(S, dtype=np.float64)
    main_cc_frac = np.zeros(S, dtype=np.float64)
    n_cc = np.zeros(S, dtype=np.int32)
    hole_ratio = np.zeros(S, dtype=np.float64)

    n_vocab = len(series.label_vocab)
    use_labels = (profile.n_labels_eff >= 2) and (n_vocab >= 2)
    label_props = np.zeros((S, n_vocab), dtype=np.float64) if use_labels else None
    label_counts = np.zeros((S, n_vocab), dtype=np.int32) if use_labels else None
    label_q75 = (
        np.full((S, n_vocab), np.nan, dtype=np.float64)
        if (use_labels and series.expr_scale_mode == "raw_counts")
        else None
    )

    for i, sl in enumerate(series.slices):
        c = coords_used[i]
        n = c.shape[0]
        tc = sl.total_counts if series.expr_scale_mode == "raw_counts" else None
        g_use = (
            grid_common
            if grid_common is not None
            else build_local_grid(c, profile.char_spacing_h, cfg.grid_min_res, cfg.grid_max_res)
        )
        rast = rasterize_slice(c, g_use, total_counts=tc if effective_aligned else None)
        rasters.append(rast)
        area_phys[i] = rast.area_phys
        main_cc_frac[i] = rast.main_cc_frac
        n_cc[i] = rast.n_cc
        hole_ratio[i] = rast.hole_ratio

        if n >= cfg.empty_min_cells:
            if tc is not None:
                tc_fin = tc[np.isfinite(tc)]
                if tc_fin.size >= cfg.empty_min_cells:
                    q75_global[i] = float(np.percentile(tc_fin, 75))
            if n >= 100:
                k30_density[i] = compute_k_density(
                    c, k=cfg.density_k, max_query=cfg.density_subsample_max, seed=cfg.random_seed + i
                )
            elif n >= cfg.empty_min_cells:
                # Regime B (5-99 cells): store log2(N) scaled later via count ratio
                k30_density[i] = float("nan")

        if use_labels and sl.labels is not None and n >= cfg.empty_min_cells:
            valid = (sl.labels >= 0) & (sl.labels < n_vocab)
            if np.any(valid):
                lv = sl.labels[valid]
                cnts = np.bincount(lv, minlength=n_vocab)
                label_counts[i] = cnts
                p = cnts.astype(np.float64) + 1e-6
                label_props[i] = p / p.sum()
                if label_q75 is not None and tc is not None:
                    tc_v = tc[valid]
                    for cid in np.where(cnts >= 10)[0]:
                        vals = tc_v[lv == cid]
                        vals = vals[np.isfinite(vals)]
                        if vals.size >= 10:
                            label_q75[i, cid] = float(np.percentile(vals, 75))

    log2_q75 = np.where(np.isfinite(q75_global), np.log2(np.maximum(q75_global, 0.0) + 1.0), np.nan)
    log2_area = np.where(area_phys > 0, np.log2(area_phys + 1e-6), np.nan)

    hvg_pb_norm = None
    if series.hvg_pseudobulk is not None and series.hvg_pseudobulk.size > 0:
        pb = series.hvg_pseudobulk.astype(np.float64)
        norms = np.linalg.norm(pb, axis=1, keepdims=True)
        hvg_pb_norm = pb / np.maximum(norms, 1e-8)

    z = series.z_coords
    dz = np.diff(z)
    dz_pos = dz[dz > 1e-12]
    dz_med = float(np.median(dz_pos)) if dz_pos.size > 0 else 1.0

    return PrecomputedSlicePrimitives(
        effective_aligned=effective_aligned,
        grid_common=grid_common,
        rasters=rasters,
        n_cells=n_cells,
        q75_global=q75_global,
        log2_q75=log2_q75,
        k30_density=k30_density,
        log2_area=log2_area,
        area_phys=area_phys,
        main_cc_frac=main_cc_frac,
        n_cc=n_cc,
        hole_ratio=hole_ratio,
        label_props=label_props,
        label_counts=label_counts,
        label_q75=label_q75,
        hvg_pb_norm=hvg_pb_norm,
        dz_med=dz_med,
    )


def _flanking_neighbors(i: int, pool_sorted: List[int]) -> Tuple[Optional[int], Optional[int]]:
    """Return nearest left (< i) and right (> i) indices in sorted reference pool."""
    left = None
    right = None
    for idx in pool_sorted:
        if idx < i:
            left = idx
        elif idx > i:
            right = idx
            break
    return left, right


def _window_neighbors(
    i: int,
    pool_sorted: List[int],
    z: np.ndarray,
    dz_med: float,
    radius: int = 3,
) -> Tuple[List[int], np.ndarray]:
    """Return up to `radius` left + `radius` right pool indices and Gaussian z-weights."""
    lefts = [idx for idx in pool_sorted if idx < i][-radius:]
    rights = [idx for idx in pool_sorted if idx > i][:radius]
    nbrs = lefts + rights
    if not nbrs:
        return [], np.empty(0, dtype=np.float64)
    sigma = max(2.0 * dz_med, 1e-6)
    dz = np.abs(z[nbrs] - z[i])
    w = np.exp(-0.5 * (dz / sigma) ** 2)
    w = w / max(float(w.sum()), 1e-12)
    return nbrs, w


def _largest_cc_mask(binary_map: np.ndarray) -> Tuple[np.ndarray, int]:
    """Return (largest 8-connected component bool mask, pixel count)."""
    if not np.any(binary_map):
        return np.zeros_like(binary_map, dtype=bool), 0
    lbl, n = ndimage.label(binary_map, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        return np.zeros_like(binary_map, dtype=bool), 0
    sizes = np.bincount(lbl.ravel())[1:]
    best = int(np.argmax(sizes)) + 1
    return (lbl == best), int(sizes[best - 1])


def _grid_mask_to_cells(rast: SliceRaster, grid_mask: np.ndarray) -> np.ndarray:
    """Project a 2D boolean raster mask back to per-cell boolean mask."""
    n = len(rast.cell_ix)
    out = np.zeros(n, dtype=bool)
    if n == 0 or not np.any(grid_mask):
        return out
    valid = (rast.cell_ix >= 0) & (rast.cell_iy >= 0)
    out[valid] = grid_mask[rast.cell_ix[valid], rast.cell_iy[valid]]
    return out


def _js_distance(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log((p + 1e-12) / (m + 1e-12))))
    kl_qm = float(np.sum(q * np.log((q + 1e-12) / (m + 1e-12))))
    jsd = max(0.0, 0.5 * (kl_pm + kl_qm)) / np.log(2.0)
    return float(np.sqrt(min(jsd, 1.0)))


def _cos_distance(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.clip(1.0 - float(np.dot(u, v)), 0.0, 2.0))


def evaluate_residuals(
    series: SeriesData,
    prim: PrecomputedSlicePrimitives,
    profile: SeriesProfile,
    pool_geom: List[int],
    pool_expr: List[int],
    pool_cont: List[int],
    cfg: RefereeConfig,
    freeze_geom_from: Optional[ResidualEvalOutput] = None,
) -> ResidualEvalOutput:
    """Compute all 12 dimensionless residuals, SpatialMasks, and explicit status codes."""
    S = series.n_slices
    z = series.z_coords
    chip_ids = [s.chip_id for s in series.slices]
    residuals = np.zeros((S, len(RESIDUAL_NAMES)), dtype=np.float64)
    active = np.zeros((S, len(RESIDUAL_NAMES)), dtype=bool)
    hints: List[Dict[str, str]] = [{name: "PASS" for name in RESIDUAL_NAMES} for _ in range(S)]
    notes: List[List[str]] = [[] for _ in range(S)]

    is_edge_geom = np.zeros(S, dtype=bool)
    is_edge_expr = np.zeros(S, dtype=bool)
    empty_trig = prim.n_cells < cfg.empty_min_cells
    e_floor_trig = np.zeros(S, dtype=bool)

    mask_cap_cells: List[Optional[np.ndarray]] = [None] * S
    mask_thin_cells: List[Optional[np.ndarray]] = [None] * S
    mask_hole_cells: List[Optional[np.ndarray]] = [None] * S

    pool_geom_s = sorted(pool_geom)
    pool_expr_s = sorted(pool_expr)
    pool_cont_s = sorted(pool_cont)
    mask_geom_arr = np.zeros(S, dtype=bool)
    mask_geom_arr[pool_geom_s] = True
    mask_expr_arr = np.zeros(S, dtype=bool)
    mask_expr_arr[pool_expr_s] = True

    # Chip boundary annotations
    chip_bset = set(profile.chip_boundary_indices)
    for i in range(S):
        if (i in chip_bset) or ((i - 1) in chip_bset):
            notes[i].append("CROSS_CHIP_BOUNDARY")

    # =========================================================================
    # A. GLOBAL SMOOTH Z-TREND DIPS (Consecutive-bad-slice defense!)
    # =========================================================================
    chip_shift_cap = False
    if series.expr_scale_mode == "raw_counts":
        dip_cap, _, chip_shift_cap = compute_smooth_trend_dip(
            z,
            prim.log2_q75,
            mask_expr_arr,
            chip_ids,
            bandwidth_frac=cfg.trend_bandwidth_frac,
            min_window=cfg.trend_min_window,
            check_chip_shift=True,
            chip_step_min_frac=cfg.chip_step_min_frac,
        )
    else:
        dip_cap = np.zeros(S, dtype=np.float64)

    dip_dens, _, _ = compute_smooth_trend_dip(
        z,
        prim.k30_density,
        mask_expr_arr,
        chip_ids,
        bandwidth_frac=cfg.trend_bandwidth_frac,
        min_window=cfg.trend_min_window,
        check_chip_shift=False,
        allow_pole_taper=True,
    )
    dip_area, _, _ = compute_smooth_trend_dip(
        z,
        prim.log2_area,
        mask_geom_arr,
        chip_ids,
        bandwidth_frac=cfg.trend_bandwidth_frac,
        min_window=cfg.trend_min_window,
        check_chip_shift=False,
        allow_pole_taper=True,
    )

    # Series median Q75 (for E_floor)
    q75_pool = prim.q75_global[mask_expr_arr]
    q75_pool = q75_pool[np.isfinite(q75_pool)]
    q75_series_med = float(np.median(q75_pool)) if q75_pool.size > 0 else float("nan")

    # =========================================================================
    # B. CAPTURE FIELD (E: indices 0, 1, 2) & DENSITY FIELD (D: indices 3, 4, 5)
    # =========================================================================
    for i in range(S):
        if empty_trig[i]:
            # Empty slice (<5 cells): D1 short-circuit Exclude, others skipped
            residuals[i, 3] = 10.0
            active[i, 3] = True
            hints[i]["r_dens_glob"] = "EXCLUDE"
            notes[i].append("empty_slice_lt5")
            for k_idx, name in enumerate(RESIDUAL_NAMES):
                if k_idx != 3:
                    hints[i][name] = "SKIP_EMPTY"
            continue

        nbrs_e, w_e = _window_neighbors(i, pool_expr_s, z, prim.dz_med, radius=cfg.neighbor_window_radius)
        le, re = _flanking_neighbors(i, pool_expr_s)
        is_edge_expr[i] = (le is None) or (re is None)

        # --- E1: r_cap_glob (idx 0) & r_cap_trend (idx 1) ---
        if series.expr_scale_mode != "raw_counts":
            sk = "SKIP_NO_EXPR" if series.expr_scale_mode == "missing" else "SKIP_LOG_NORM"
            hints[i]["r_cap_glob"] = sk
            hints[i]["r_cap_trend"] = sk
            hints[i]["r_cap_loc"] = sk
        else:
            if (
                np.isfinite(prim.q75_global[i])
                and np.isfinite(q75_series_med)
                and prim.q75_global[i] < cfg.e_floor_abs_q75
                and prim.q75_global[i] < cfg.e_floor_rel_series_med * q75_series_med
            ):
                e_floor_trig[i] = True
                notes[i].append("E_floor")

            if nbrs_e and np.isfinite(prim.q75_global[i]):
                # Cell-type composition adjusted expected capture baseline
                used_type_adj = False
                if prim.label_q75 is not None and prim.label_counts is not None:
                    valid_c = np.where((prim.label_counts[i] >= 10) & np.isfinite(prim.label_q75[i]))[0]
                    num = 0.0
                    den = 0.0
                    for cid in valid_c:
                        ref_vals = prim.label_q75[nbrs_e, cid]
                        ok_r = np.isfinite(ref_vals)
                        if np.any(ok_r):
                            wr = w_e[ok_r]
                            ref_q = float(np.sum(wr * ref_vals[ok_r]) / np.sum(wr))
                            p_c = float(prim.label_counts[i, cid])
                            num += p_c * (-np.log2((prim.label_q75[i, cid] + 1.0) / (ref_q + 1.0)))
                            den += p_c
                    if den > 0:
                        residuals[i, 0] = max(0.0, num / den)
                        used_type_adj = True
                if not used_type_adj:
                    ref_q_arr = prim.q75_global[nbrs_e]
                    ok_r = np.isfinite(ref_q_arr)
                    if np.any(ok_r):
                        wr = w_e[ok_r]
                        ref_q = float(np.sum(wr * ref_q_arr[ok_r]) / np.sum(wr))
                        residuals[i, 0] = max(0.0, -np.log2((prim.q75_global[i] + 1.0) / (ref_q + 1.0)))
                active[i, 0] = True
            else:
                hints[i]["r_cap_glob"] = "SKIP_NO_REF"

            # Global smooth trend dip (r_cap_trend, idx 1)
            if S >= 7 and np.isfinite(prim.log2_q75[i]):
                residuals[i, 1] = float(dip_cap[i])
                active[i, 1] = True
            else:
                hints[i]["r_cap_trend"] = "SKIP_SHORT_SERIES"

            # --- E2: r_cap_loc (idx 2) ---
            if not prim.effective_aligned:
                hints[i]["r_cap_loc"] = "SKIP_UNALIGNED"
            elif not nbrs_e:
                hints[i]["r_cap_loc"] = "SKIP_NO_REF"
            else:
                # Reference capture raster from weighted window neighbors
                u_i = prim.rasters[i].log_umi_med
                stack_u = np.stack([prim.rasters[j].log_umi_med for j in nbrs_e], axis=0)
                valid_u = np.isfinite(stack_u)
                w_b = w_e[:, None, None] * valid_u
                w_sum = w_b.sum(axis=0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    u_ref = np.where(
                        w_sum > 0, np.nansum(w_b * np.nan_to_num(stack_u, nan=0.0), axis=0) / w_sum, np.nan
                    )
                both = np.isfinite(u_i) & np.isfinite(u_ref)
                n_both = int(both.sum())
                if n_both >= 16:
                    diff = u_i[both] - u_ref[both]
                    med_d = float(np.median(diff))
                    mad_d = max(1.4826 * float(np.median(np.abs(diff - med_d))), 0.15)
                    z_map = np.zeros_like(u_i, dtype=np.float64)
                    d_map = np.zeros_like(u_i, dtype=np.float64)
                    d_map[both] = u_i[both] - u_ref[both]
                    z_map[both] = (d_map[both] - med_d) / mad_d
                    low_bin = both & (d_map < -1.0) & (z_map < -2.0)
                    cc_mask, cc_n = _largest_cc_mask(low_bin)
                    frac = float(cc_n / float(n_both))

                    # ±5 same-position persistent anatomical dark-zone shield
                    if cc_n >= 4 and frac > 0.02:
                        lo_p = max(0, i - cfg.persist_shield_radius)
                        hi_p = min(S, i + cfg.persist_shield_radius + 1)
                        checked = 0
                        dark_cnt = 0
                        for j in range(lo_p, hi_p):
                            if j == i or empty_trig[j]:
                                continue
                            uj = prim.rasters[j].log_umi_med
                            ov = cc_mask & np.isfinite(uj) & np.isfinite(u_ref)
                            if int(ov.sum()) >= max(3, int(0.4 * cc_n)):
                                checked += 1
                                if float(np.median(uj[ov] - u_ref[ov])) < -0.85:
                                    dark_cnt += 1
                        if (
                            checked >= cfg.persist_shield_min_slices
                            and (dark_cnt / float(checked)) > cfg.persist_shield_min_frac
                        ):
                            hints[i]["r_cap_loc"] = "INFO_PERSISTENT_STRUCTURE"
                            notes[i].append(f"E2_persistent_anatomy({dark_cnt}/{checked})")
                            residuals[i, 2] = 0.0
                            active[i, 2] = False
                        else:
                            residuals[i, 2] = frac
                            active[i, 2] = True
                            mask_cap_cells[i] = _grid_mask_to_cells(prim.rasters[i], cc_mask)
                    else:
                        residuals[i, 2] = frac
                        active[i, 2] = True
                else:
                    hints[i]["r_cap_loc"] = "SKIP_LOW_OVERLAP"

        # --- D1: r_dens_glob (idx 3) & r_dens_trend (idx 4) ---
        if nbrs_e:
            if prim.n_cells[i] < 100:
                # Regime B (5-99 cells): negative log2 relative cell-count ratio
                ref_n = float(np.sum(w_e * prim.n_cells[nbrs_e]))
                residuals[i, 3] = max(0.0, -np.log2((prim.n_cells[i] + 1.0) / (ref_n + 1.0)))
                active[i, 3] = True
                hints[i]["r_dens_trend"] = "SKIP_SMALL_SLICE"
            else:
                ref_d_arr = prim.k30_density[nbrs_e]
                ok_d = np.isfinite(ref_d_arr)
                if np.any(ok_d) and np.isfinite(prim.k30_density[i]):
                    wd = w_e[ok_d]
                    ref_d = float(np.sum(wd * ref_d_arr[ok_d]) / np.sum(wd))
                    residuals[i, 3] = max(0.0, ref_d - prim.k30_density[i])
                    active[i, 3] = True
                else:
                    hints[i]["r_dens_glob"] = "SKIP_NO_REF"

                if S >= 7 and np.isfinite(prim.k30_density[i]):
                    residuals[i, 4] = float(dip_dens[i])
                    active[i, 4] = True
                else:
                    hints[i]["r_dens_trend"] = "SKIP_SHORT_SERIES"
        else:
            hints[i]["r_dens_glob"] = "SKIP_NO_REF"
            hints[i]["r_dens_trend"] = "SKIP_NO_REF"

        # --- D2: r_thin_loc (idx 5, native Flag+Mask only) ---
        if not prim.effective_aligned:
            hints[i]["r_thin_loc"] = "SKIP_UNALIGNED"
        elif not nbrs_e:
            hints[i]["r_thin_loc"] = "SKIP_NO_REF"
        else:
            ld_i = prim.rasters[i].log_density.astype(np.float64)
            sil_i = prim.rasters[i].silhouette
            # Interpolated or weighted neighbor log_density field
            if le is not None and re is not None:
                dz_tot = max(abs(z[re] - z[le]), 1e-6)
                lam_l = abs(z[re] - z[i]) / dz_tot
                ld_ref = lam_l * prim.rasters[le].log_density + (1.0 - lam_l) * prim.rasters[re].log_density
                sil_ref = prim.rasters[le].silhouette & prim.rasters[re].silhouette
            else:
                ld_ref = np.tensordot(
                    w_e, np.stack([prim.rasters[j].log_density for j in nbrs_e], axis=0), axes=([0], [0])
                )
                sil_ref = np.mean(np.stack([prim.rasters[j].silhouette for j in nbrs_e], axis=0), axis=0) >= 0.5
            both_d = sil_i & sil_ref
            n_bd = int(both_d.sum())
            if n_bd >= 16:
                diff = ld_i[both_d] - ld_ref[both_d]
                med_d = float(np.median(diff))
                mad_d = max(1.4826 * float(np.median(np.abs(diff - med_d))), 0.15)
                d_map = np.zeros_like(ld_i)
                z_map = np.zeros_like(ld_i)
                d_map[both_d] = ld_i[both_d] - ld_ref[both_d]
                z_map[both_d] = (d_map[both_d] - med_d) / mad_d
                thin_bin = both_d & (d_map < -1.0) & (z_map < -2.0)
                cc_mask, cc_n = _largest_cc_mask(thin_bin)
                residuals[i, 5] = float(cc_n / float(n_bd))
                active[i, 5] = True
                if cc_n >= 4:
                    mask_thin_cells[i] = _grid_mask_to_cells(prim.rasters[i], cc_mask)
            else:
                hints[i]["r_thin_loc"] = "SKIP_LOW_OVERLAP"

    # =========================================================================
    # C. MORPHOLOGY FIELD (M: indices 6, 7, 8, 9, 10) — Freezeable from Pass 2!
    # =========================================================================
    if freeze_geom_from is not None:
        geom_cols = [6, 7, 8, 9, 10]
        residuals[:, geom_cols] = freeze_geom_from.residuals[:, geom_cols]
        active[:, geom_cols] = freeze_geom_from.active_mask[:, geom_cols]
        is_edge_geom[:] = freeze_geom_from.is_edge_geom
        for i in range(S):
            mask_hole_cells[i] = freeze_geom_from.mask_hole_cells[i]
            for c_idx in geom_cols:
                cname = RESIDUAL_NAMES[c_idx]
                hints[i][cname] = freeze_geom_from.status_hints[i][cname]
    else:
        for i in range(S):
            if empty_trig[i]:
                continue
            lg, rg = _flanking_neighbors(i, pool_geom_s)
            is_edge_geom[i] = (lg is None) or (rg is None)
            nbrs_g = [x for x in (lg, rg) if x is not None]
            is_natural_endpoint = (i == 0) or (i == S - 1)

            if not nbrs_g:
                for cname in ("r_miss_or_area", "r_area_trend", "r_hole_iso", "r_frag", "r_hole_tot"):
                    hints[i][cname] = "SKIP_NO_REF"
                continue

            # --- M1: r_miss_or_area (idx 6) ---
            if is_natural_endpoint:
                # Natural endpoint: ENDPOINT_EXEMPT unless >80% single-side drop (Flag only)
                ref_a = prim.area_phys[nbrs_g[0]]
                drop = max(0.0, 1.0 - prim.area_phys[i] / (ref_a + 1e-12)) if ref_a > 0 else 0.0
                if drop >= cfg.endpoint_severe_area_drop:
                    residuals[i, 6] = drop
                    active[i, 6] = True
                    hints[i]["r_miss_or_area"] = "ENDPOINT_FLAG_ONLY"
                    notes[i].append(f"endpoint_severe_shrink({drop:.2f})")
                else:
                    hints[i]["r_miss_or_area"] = "ENDPOINT_EXEMPT"
            elif prim.effective_aligned and (lg is not None) and (rg is not None):
                a_inter = prim.rasters[lg].silhouette & prim.rasters[rg].silhouette
                n_inter = int(a_inter.sum())
                if n_inter >= 16:
                    miss_pix = int((a_inter & (~prim.rasters[i].silhouette)).sum())
                    residuals[i, 6] = float(miss_pix / float(n_inter))
                    active[i, 6] = True
                else:
                    # Fallback to area drop if flanking intersection is degenerate
                    ref_a = float(np.median([prim.area_phys[j] for j in nbrs_g]))
                    residuals[i, 6] = max(0.0, 1.0 - prim.area_phys[i] / (ref_a + 1e-12)) if ref_a > 0 else 0.0
                    active[i, 6] = True
            else:
                # Unaligned or one-sided interior: coordinate-invariant area drop
                ref_a = float(np.median([prim.area_phys[j] for j in nbrs_g]))
                residuals[i, 6] = max(0.0, 1.0 - prim.area_phys[i] / (ref_a + 1e-12)) if ref_a > 0 else 0.0
                active[i, 6] = True

            # --- Global area trend dip: r_area_trend (idx 7) ---
            if is_natural_endpoint:
                hints[i]["r_area_trend"] = "ENDPOINT_EXEMPT"
            elif S >= 7 and np.isfinite(prim.log2_area[i]):
                residuals[i, 7] = float(dip_area[i])
                active[i, 7] = True
            else:
                hints[i]["r_area_trend"] = "SKIP_SHORT_SERIES"

            # --- M2: r_hole_iso (idx 8) ---
            if not prim.effective_aligned:
                hints[i]["r_hole_iso"] = "SKIP_UNALIGNED"
            elif is_natural_endpoint or (lg is None) or (rg is None):
                hints[i]["r_hole_iso"] = "ENDPOINT_EXEMPT"
            else:
                a_inter = prim.rasters[lg].silhouette & prim.rasters[rg].silhouette
                n_inter = int(a_inter.sum())
                if n_inter >= 16:
                    iso_hole = prim.rasters[i].holes & a_inter
                    n_iso = int(iso_hole.sum())
                    residuals[i, 8] = float(n_iso / float(n_inter))
                    active[i, 8] = True
                    if n_iso >= 2:
                        # Dilate hole by 1 grid cell to mark cells bordering the tear
                        ring = (
                            ndimage.binary_dilation(iso_hole, structure=np.ones((3, 3), dtype=bool))
                            & prim.rasters[i].silhouette
                        )
                        mask_hole_cells[i] = _grid_mask_to_cells(prim.rasters[i], ring)
                else:
                    hints[i]["r_hole_iso"] = "SKIP_LOW_OVERLAP"

            # --- M3: r_frag (idx 9, coordinate-invariant) ---
            ref_main = float(np.median([prim.main_cc_frac[j] for j in nbrs_g]))
            ref_kcc = max(1.0, float(np.median([prim.n_cc[j] for j in nbrs_g])))
            frag_drop = max(0.0, ref_main - prim.main_cc_frac[i])
            k_inc = max(0.0, np.log2(max(float(prim.n_cc[i]), 1.0) / ref_kcc))
            residuals[i, 9] = frag_drop + 0.15 * k_inc
            active[i, 9] = True

            # --- M4: r_hole_tot (idx 10, aligned Exclude/Flag, unaligned Flag-only) ---
            ref_hr = float(np.median([prim.hole_ratio[j] for j in nbrs_g]))
            residuals[i, 10] = max(0.0, prim.hole_ratio[i] - ref_hr)
            active[i, 10] = True
            if not prim.effective_aligned:
                hints[i]["r_hole_tot"] = "UNALIGNED_FLAG_ONLY"

    # =========================================================================
    # D. BIOLOGICAL CONTINUITY FIELD (C: index 11, strictly Flag-only)
    # =========================================================================
    has_c1 = prim.label_props is not None
    has_c2 = prim.hvg_pb_norm is not None

    for i in range(S):
        if empty_trig[i]:
            continue
        if (not has_c1) and (not has_c2):
            hints[i]["r_cont_spike"] = "SKIP_NO_EXPR_NO_LABELS"
            continue

        lc, rc = _flanking_neighbors(i, pool_cont_s)
        if lc is None and rc is None:
            hints[i]["r_cont_spike"] = "SKIP_NO_REF"
            continue

        def _z_scale(a: int, b: int) -> float:
            dz_ab = abs(z[b] - z[a])
            return float(np.sqrt(max(dz_ab / (prim.dz_med + 1e-9), 0.25)))

        scores_c = []
        if has_c1:
            p_i = prim.label_props[i]
            if lc is not None and rc is not None:
                d_l = _js_distance(p_i, prim.label_props[lc])
                d_r = _js_distance(p_i, prim.label_props[rc])
                d_skip = _js_distance(prim.label_props[lc], prim.label_props[rc])
                lr = (d_l + d_r) / (2.0 * d_skip + 1e-3)
                d_norm = 0.5 * (d_l / _z_scale(i, lc) + d_r / _z_scale(i, rc))
                scores_c.append(d_norm if lr >= cfg.continuity_lr_threshold else 0.0)
            else:
                nb = lc if lc is not None else rc
                scores_c.append(_js_distance(p_i, prim.label_props[nb]) / _z_scale(i, nb))

        if has_c2:
            v_i = prim.hvg_pb_norm[i]
            if lc is not None and rc is not None:
                d_l = _cos_distance(v_i, prim.hvg_pb_norm[lc])
                d_r = _cos_distance(v_i, prim.hvg_pb_norm[rc])
                d_skip = _cos_distance(prim.hvg_pb_norm[lc], prim.hvg_pb_norm[rc])
                lr = (d_l + d_r) / (2.0 * d_skip + 1e-3)
                d_norm = 0.5 * (d_l / _z_scale(i, lc) + d_r / _z_scale(i, rc))
                scores_c.append(d_norm if lr >= cfg.continuity_lr_threshold else 0.0)
            else:
                nb = lc if lc is not None else rc
                scores_c.append(_cos_distance(v_i, prim.hvg_pb_norm[nb]) / _z_scale(i, nb))

        residuals[i, 11] = float(max(scores_c)) if scores_c else 0.0
        active[i, 11] = True
        if not has_c1:
            notes[i].append("C1_SKIP_SINGLE_LABEL_USING_C2")

    return ResidualEvalOutput(
        residuals=residuals,
        active_mask=active,
        status_hints=hints,
        is_edge_geom=is_edge_geom,
        is_edge_expr=is_edge_expr,
        e_floor_triggered=e_floor_trig,
        empty_triggered=empty_trig,
        chip_shift_detected=chip_shift_cap,
        mask_cap_cells=mask_cap_cells,
        mask_thin_cells=mask_thin_cells,
        mask_hole_cells=mask_hole_cells,
        notes=notes,
    )
