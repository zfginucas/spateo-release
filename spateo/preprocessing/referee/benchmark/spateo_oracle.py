"""True Real-Spateo 3D Reconstruction Utility Oracle (Route 3 v2.1).

Unlike static 2D interpolation proxies, this oracle runs REAL `st.align.morpho_align`
on BOTH:
  - Action `Keep`: full 5-slice chain [t-2, t-1, t_pert, t+1, t+2]
  - Action `Exclude`: 4-slice bridge [t-2, t-1, t+1, t+2] (dropping slice t)
  - Action `Flag+Mask` (for localized defects): [t-2, t-1, t_unmasked, t+1, t+2]

using REAL raw integer HVG count matrices with standard Spateo `normalize_total + log1p`
preprocessing (and true binomial gene-count downsampling for capture attenuation).

Measures three direct, physically grounded real-3D outcomes against the unperturbed ground truth:
  1. `L_chain`: real 3D registration distortion propagated onto untouched neighbor slice t+1
     (median normalized spatial displacement from true C*_{t+1} in t-1-anchored rigid gauge).
  2. `L_3d_geom`: Spateo-aligned 3D tissue geometry & topology error at layer t (1 - IoU +
     density RMSE + fragmentation drift).
  3. `L_3d_expr_norm`: Spateo-aligned 3D library-size NORMALIZED spatial HVG expression
     cosine error at true cell coordinates C*_t (immune to harmless uniform scaling while
     faithfully capturing true gene-dropout collapse and biological swaps).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import anndata as ad
import numpy as np
from scipy.spatial import cKDTree

from ..geometry import build_common_grid, rasterize_slice

try:
    import spateo as st

    HAS_SPATEO = True
except Exception:
    HAS_SPATEO = False


def normalize_log1p_counts(X_raw: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    """Standard Spateo/Scanpy per-cell library-size normalization + log1p."""
    X = np.asarray(X_raw, dtype=np.float32)
    rs = X.sum(axis=1, keepdims=True)
    normed = np.where(rs > 0.0, target_sum * X / np.maximum(rs, 1e-8), 0.0)
    return np.log1p(np.maximum(normed, 0.0)).astype(np.float32)


def _kabsch_so2(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 2D rigid SO(2) transform mapping src -> dst: pred = src @ R.T + t."""
    mu_s = np.mean(src, axis=0)
    mu_d = np.mean(dst, axis=0)
    H = (src - mu_s).T @ (dst - mu_d)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = mu_d - mu_s @ R.T
    return R, t


def _apply_rigid_jitter(xy: np.ndarray, angle_deg: float, shift_frac: float = 0.05, seed: int = 0) -> np.ndarray:
    """Apply a realistic rigid rotation + shift so morpho_align must genuinely register the stack."""
    rng = np.random.default_rng(seed)
    mu = np.median(xy, axis=0)
    r_scale = max(float(np.percentile(np.linalg.norm(xy - mu, axis=1), 75)), 1e-6)
    th = np.radians(angle_deg)
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    shift = rng.uniform(-shift_frac, shift_frac, size=2) * r_scale
    return ((xy.astype(np.float64) - mu) @ R.T + mu + shift).astype(np.float64)


def _make_ad(xy: np.ndarray, X_norm: np.ndarray, labels: Optional[np.ndarray] = None) -> ad.AnnData:
    a = ad.AnnData(X=np.asarray(X_norm, dtype=np.float32))
    a.obsm["spatial"] = np.asarray(xy, dtype=np.float64)[:, :2]
    if labels is not None:
        a.obs["label"] = [str(int(x)) for x in labels]
    else:
        a.obs["label"] = ["0"] * len(xy)
    return a


def run_spateo_morpho_stack(
    adatas: List[ad.AnnData],
    device: str = "cpu",
    max_iter: int = 35,
) -> Tuple[List[np.ndarray], float, Optional[str]]:
    """Run real st.align.morpho_align on a list of AnnData slices."""
    if not HAS_SPATEO:
        return [], 0.0, "SPATEO_NOT_INSTALLED"
    if len(adatas) < 2 or any(a.n_obs < 15 for a in adatas):
        return [], 0.0, "TOO_FEW_CELLS"
    t0 = time.time()
    try:
        aligned, _ = st.align.morpho_align(
            models=[m.copy() for m in adatas],
            spatial_key="spatial",
            key_added="align_spatial",
            mode="SN-S",
            beta=0.1,
            lambdaVF=1.0,
            K=15,
            max_iter=max_iter,
            device=device,
            verbose=False,
        )
        coords_out = [np.asarray(m.obsm["align_spatial"], dtype=np.float64)[:, :2] for m in aligned]
        return coords_out, float(time.time() - t0), None
    except Exception as e:
        return [], float(time.time() - t0), f"{type(e).__name__}: {e}"


def _knn_spatial_expr(
    query_xy: np.ndarray,
    ref_xy: np.ndarray,
    ref_expr: np.ndarray,
    max_dist: float,
    k: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Spatially smooth normalized HVG expression onto query_xy; returns (pred_expr, covered_mask)."""
    n_q = query_xy.shape[0]
    g = ref_expr.shape[1]
    if ref_xy.shape[0] < 3 or n_q == 0:
        return np.zeros((n_q, g), dtype=np.float32), np.zeros(n_q, dtype=bool)
    k_eff = min(k, ref_xy.shape[0])
    tree = cKDTree(ref_xy)
    dists, idx = tree.query(query_xy, k=k_eff, workers=1)
    if k_eff == 1:
        dists = dists[:, None]
        idx = idx[:, None]
    # Gaussian distance weights; points farther than max_dist are uncovered (missing tissue!)
    d_min = dists[:, 0]
    covered = d_min <= max_dist
    sigma = max(max_dist * 0.45, 1e-6)
    w = np.exp(-0.5 * (dists / sigma) ** 2)
    w = np.where(dists <= max_dist * 1.5, w, 0.0)
    w_sum = np.sum(w, axis=1, keepdims=True)
    # Gather weighted normalized expression
    out = np.zeros((n_q, g), dtype=np.float32)
    ok = (w_sum[:, 0] > 1e-12) & covered
    if np.any(ok):
        w_n = (w[ok] / w_sum[ok]).astype(np.float32)
        # Chunked weighted average to keep memory tiny
        idx_ok = idx[ok]
        vals = np.einsum("ij,ijk->ik", w_n, ref_expr[idx_ok])
        out[ok] = vals
    return out, covered


def _mean_cosine_error(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean cell-wise cosine distance 1 - cos(pred_i, gt_i) across cells with non-zero gt."""
    ng = np.linalg.norm(gt, axis=1)
    valid = ng > 1e-6
    if not np.any(valid):
        return 0.0
    p = pred[valid]
    g = gt[valid]
    np_ = np.linalg.norm(p, axis=1)
    cos = np.where(np_ > 1e-6, np.sum(p * g, axis=1) / np.maximum(np_ * ng[valid], 1e-8), 0.0)
    return float(np.mean(1.0 - np.clip(cos, -1.0, 1.0)))


def _score_aligned_action(
    gt_prev_xy: np.ndarray,
    gt_cur_xy: np.ndarray,
    gt_next_xy: np.ndarray,
    gt_cur_expr_smooth: np.ndarray,
    al_prev_xy: np.ndarray,
    al_next_xy: np.ndarray,
    prev_expr: np.ndarray,
    next_expr: np.ndarray,
    al_cur_xy: Optional[np.ndarray],
    cur_expr: Optional[np.ndarray],
    lam_prev: float,
    char_h: float,
    organ_radius: float,
    grid: Any,
    r_gt: Any,
    is_exclude: bool = False,
) -> Dict[str, float]:
    """Compute (L_chain, L_3d_geom, L_3d_expr_norm, L_total) in the t-1-anchored rigid gauge."""
    # 1. Anchor global rigid gauge using untouched slice t-1 (exact 1-to-1 cell correspondence!)
    R_g, t_g = _kabsch_so2(al_prev_xy, gt_prev_xy)
    p_xy = al_prev_xy @ R_g.T + t_g
    n_xy = al_next_xy @ R_g.T + t_g
    c_xy = (al_cur_xy @ R_g.T + t_g) if (al_cur_xy is not None and len(al_cur_xy) > 0) else None

    # 2. L_chain: Exact cell-by-cell spatial distortion propagated onto untouched neighbor t+1!
    disp_next = np.linalg.norm(n_xy - gt_next_xy, axis=1) / max(organ_radius, 1e-6)
    L_chain = float(np.clip(np.median(disp_next), 0.0, 1.5))

    # 3. L_3d_geom: Spateo-aligned 3D geometry & density fidelity at layer t
    r_p = rasterize_slice(p_xy, grid)
    r_n = rasterize_slice(n_xy, grid)
    rho_interp = lam_prev * r_p.log_density + (1.0 - lam_prev) * r_n.log_density
    sil_interp = (r_p.silhouette & r_n.silhouette) | (
        (lam_prev * r_p.silhouette.astype(float) + (1.0 - lam_prev) * r_n.silhouette.astype(float)) >= 0.5
    )

    dens_scale = max(float(np.median(r_gt.log_density[r_gt.silhouette])) if np.any(r_gt.silhouette) else 1.0, 1.0)
    if is_exclude or c_xy is None or len(c_xy) < 10:
        sil_rec = sil_interp
        rho_rec = rho_interp
        topo_pen = 0.0
    else:
        r_c = rasterize_slice(c_xy, grid)
        sil_rec = r_c.silhouette
        rho_rec = r_c.log_density
        topo_pen = 0.45 * abs(r_c.main_cc_frac - r_gt.main_cc_frac) + 1.2 * abs(r_c.hole_ratio - r_gt.hole_ratio)

    inter = int(np.logical_and(sil_rec, r_gt.silhouette).sum())
    union = int(np.logical_or(sil_rec, r_gt.silhouette).sum())
    sil_err = 1.0 - float(inter / max(union, 1))
    dom = r_gt.silhouette | sil_interp
    e_rho = float(np.sqrt(np.mean((rho_rec[dom] - r_gt.log_density[dom]) ** 2)) / dens_scale) if np.any(dom) else 0.0
    L_3d_geom = float(np.clip(0.55 * sil_err + 0.45 * e_rho + topo_pen, 0.0, 2.0))

    # 4. L_3d_expr_norm: Spateo-aligned 3D library-size NORMALIZED spatial HVG expression fidelity
    max_d = max(4.5 * char_h, 0.14 * organ_radius)
    if is_exclude or c_xy is None or cur_expr is None or len(c_xy) < 10:
        ep, _ = _knn_spatial_expr(gt_cur_xy, p_xy, prev_expr, max_dist=max_d, k=10)
        en, _ = _knn_spatial_expr(gt_cur_xy, n_xy, next_expr, max_dist=max_d, k=10)
        expr_rec = lam_prev * ep + (1.0 - lam_prev) * en
    else:
        expr_rec, _ = _knn_spatial_expr(gt_cur_xy, c_xy, cur_expr, max_dist=max_d, k=10)
    L_3d_expr_norm = float(np.clip(_mean_cosine_error(expr_rec, gt_cur_expr_smooth), 0.0, 1.5))

    L_total = float(0.30 * L_chain + 0.35 * L_3d_geom + 0.35 * L_3d_expr_norm)
    return {
        "L_chain": round(L_chain, 5),
        "L_3d_geom": round(L_3d_geom, 5),
        "L_3d_expr_norm": round(L_3d_expr_norm, 5),
        "L_total": round(L_total, 5),
    }


def prepare_window_spateo_baseline(
    win_coords: List[np.ndarray],
    win_X_raw: List[np.ndarray],
    win_labels: List[Optional[np.ndarray]],
    win_z: np.ndarray,
    char_h: float,
    seed: int = 42,
    device: str = "cpu",
    max_iter: int = 35,
) -> Dict[str, Any]:
    """Precompute the clean 5-slice window reference AND the Exclude (4-slice bridge) Spateo run ONCE!

    win_coords / win_X_raw / win_labels have length 5 corresponding to [t-2, t-1, t, t+1, t+2].
    """
    win_X_norm = [normalize_log1p_counts(x) for x in win_X_raw]
    gt_prev, gt_cur, gt_next = win_coords[1], win_coords[2], win_coords[3]
    mu_c = np.median(gt_cur, axis=0)
    organ_radius = max(float(np.percentile(np.linalg.norm(gt_cur - mu_c, axis=1), 75)), 1e-6)
    grid = build_common_grid([gt_prev, gt_cur, gt_next], char_h, min_res=48, max_res=140)
    r_gt = rasterize_slice(gt_cur, grid)

    dz_tot = max(abs(float(win_z[3] - win_z[1])), 1e-6)
    lam_prev = float(abs(float(win_z[3] - win_z[2])) / dz_tot)

    max_d = max(4.5 * char_h, 0.14 * organ_radius)
    gt_cur_expr_smooth, _ = _knn_spatial_expr(gt_cur, gt_cur, win_X_norm[2], max_dist=max_d, k=10)

    # Deterministic realistic rigid jitter applied identically to Keep, Exclude, and Mask!
    rng = np.random.default_rng(seed)
    angles = [0.0] + rng.uniform(-18.0, 18.0, size=4).tolist()
    jit_coords = [
        win_coords[0].astype(np.float64),
        _apply_rigid_jitter(win_coords[1], angles[1], 0.04, seed + 1),
        _apply_rigid_jitter(win_coords[2], angles[2], 0.04, seed + 2),
        _apply_rigid_jitter(win_coords[3], angles[3], 0.04, seed + 3),
        _apply_rigid_jitter(win_coords[4], angles[4], 0.04, seed + 4),
    ]

    # Run REAL Spateo Exclude action ONCE (4-slice bridge: [t-2, t-1, t+1, t+2])
    ad_excl = [
        _make_ad(jit_coords[0], win_X_norm[0], win_labels[0]),
        _make_ad(jit_coords[1], win_X_norm[1], win_labels[1]),
        _make_ad(jit_coords[3], win_X_norm[3], win_labels[3]),
        _make_ad(jit_coords[4], win_X_norm[4], win_labels[4]),
    ]
    al_excl, sec_excl, err_excl = run_spateo_morpho_stack(ad_excl, device=device, max_iter=max_iter)
    if err_excl is not None:
        return {"status": "ERROR", "error": err_excl}

    excl_metrics = _score_aligned_action(
        gt_prev,
        gt_cur,
        gt_next,
        gt_cur_expr_smooth,
        al_excl[1],
        al_excl[2],
        win_X_norm[1],
        win_X_norm[3],
        None,
        None,
        lam_prev,
        char_h,
        organ_radius,
        grid,
        r_gt,
        is_exclude=True,
    )

    return {
        "status": "OK",
        "win_coords": win_coords,
        "win_X_norm": win_X_norm,
        "win_labels": win_labels,
        "jit_coords": jit_coords,
        "angles": angles,
        "lam_prev": lam_prev,
        "char_h": char_h,
        "organ_radius": organ_radius,
        "grid": grid,
        "r_gt": r_gt,
        "gt_cur_expr_smooth": gt_cur_expr_smooth,
        "excl_metrics": excl_metrics,
        "excl_sec": sec_excl,
    }


def evaluate_spateo_perturbed_slice(
    base: Dict[str, Any],
    pert_xy_gt_frame: np.ndarray,
    pert_X_raw: np.ndarray,
    pert_labels: Optional[np.ndarray] = None,
    mask_cells: Optional[np.ndarray] = None,
    seed: int = 42,
    device: str = "cpu",
    max_iter: int = 35,
) -> Dict[str, Any]:
    """Run REAL Spateo morpho_align on Keep (and Flag+Mask if mask_cells given) vs cached Exclude."""
    if base.get("status") != "OK":
        return {"status": "BASE_ERROR"}

    # Apply the EXACT same rigid jitter angle[2] to the perturbed slice t
    jit_t = (
        _apply_rigid_jitter(pert_xy_gt_frame, base["angles"][2], 0.04, seed + 2)
        if len(pert_xy_gt_frame) >= 5
        else pert_xy_gt_frame.astype(np.float64)
    )
    pert_X_norm = (
        normalize_log1p_counts(pert_X_raw)
        if len(pert_X_raw) > 0
        else np.zeros((0, base["win_X_norm"][2].shape[1]), dtype=np.float32)
    )

    # Action = Keep: run REAL 5-slice st.align.morpho_align([t-2, t-1, t_pert, t+1, t+2])
    if len(jit_t) < 20:
        # Empty / catastrophically sparse slice crashes or degenerates Spateo -> assign severe Keep penalty
        keep_metrics = {"L_chain": 1.2, "L_3d_geom": 1.5, "L_3d_expr_norm": 1.0, "L_total": 1.235}
        sec_keep = 0.0
    else:
        ad_keep = [
            _make_ad(base["jit_coords"][0], base["win_X_norm"][0], base["win_labels"][0]),
            _make_ad(base["jit_coords"][1], base["win_X_norm"][1], base["win_labels"][1]),
            _make_ad(jit_t, pert_X_norm, pert_labels),
            _make_ad(base["jit_coords"][3], base["win_X_norm"][3], base["win_labels"][3]),
            _make_ad(base["jit_coords"][4], base["win_X_norm"][4], base["win_labels"][4]),
        ]
        al_keep, sec_keep, err_keep = run_spateo_morpho_stack(ad_keep, device=device, max_iter=max_iter)
        if err_keep is not None:
            keep_metrics = {"L_chain": 1.0, "L_3d_geom": 1.2, "L_3d_expr_norm": 1.0, "L_total": 1.07}
        else:
            keep_metrics = _score_aligned_action(
                base["win_coords"][1],
                base["win_coords"][2],
                base["win_coords"][3],
                base["gt_cur_expr_smooth"],
                al_keep[1],
                al_keep[3],
                base["win_X_norm"][1],
                base["win_X_norm"][3],
                al_keep[2],
                pert_X_norm,
                base["lam_prev"],
                base["char_h"],
                base["organ_radius"],
                base["grid"],
                base["r_gt"],
                is_exclude=False,
            )

    excl_metrics = base["excl_metrics"]
    gain_excl = float(keep_metrics["L_total"] - excl_metrics["L_total"])

    # Action = Flag+Mask (optional, when localized mask removes bad region before Spateo alignment)
    mask_metrics = None
    gain_mask = 0.0
    if (
        mask_cells is not None
        and len(mask_cells) == len(jit_t)
        and np.any(mask_cells)
        and int(np.sum(~mask_cells)) >= 30
    ):
        keep_m = ~mask_cells
        ad_mask = [
            _make_ad(base["jit_coords"][0], base["win_X_norm"][0], base["win_labels"][0]),
            _make_ad(base["jit_coords"][1], base["win_X_norm"][1], base["win_labels"][1]),
            _make_ad(jit_t[keep_m], pert_X_norm[keep_m], pert_labels[keep_m] if pert_labels is not None else None),
            _make_ad(base["jit_coords"][3], base["win_X_norm"][3], base["win_labels"][3]),
            _make_ad(base["jit_coords"][4], base["win_X_norm"][4], base["win_labels"][4]),
        ]
        al_mask, _, err_mask = run_spateo_morpho_stack(ad_mask, device=device, max_iter=max_iter)
        if err_mask is None:
            mask_metrics = _score_aligned_action(
                base["win_coords"][1],
                base["win_coords"][2],
                base["win_coords"][3],
                base["gt_cur_expr_smooth"],
                al_mask[1],
                al_mask[3],
                base["win_X_norm"][1],
                base["win_X_norm"][3],
                al_mask[2],
                pert_X_norm[keep_m],
                base["lam_prev"],
                base["char_h"],
                base["organ_radius"],
                base["grid"],
                base["r_gt"],
                is_exclude=False,
            )
            gain_mask = float(keep_metrics["L_total"] - mask_metrics["L_total"])

    return {
        "status": "OK",
        "keep_L_chain": keep_metrics["L_chain"],
        "keep_L_3d_geom": keep_metrics["L_3d_geom"],
        "keep_L_3d_expr_norm": keep_metrics["L_3d_expr_norm"],
        "keep_L_total": keep_metrics["L_total"],
        "excl_L_chain": excl_metrics["L_chain"],
        "excl_L_3d_geom": excl_metrics["L_3d_geom"],
        "excl_L_3d_expr_norm": excl_metrics["L_3d_expr_norm"],
        "excl_L_total": excl_metrics["L_total"],
        "gain_excl": round(gain_excl, 5),
        "gain_mask": round(gain_mask, 5),
        "mask_L_total": mask_metrics["L_total"] if mask_metrics is not None else keep_metrics["L_total"],
        "elapsed_keep_sec": round(sec_keep, 2),
    }
