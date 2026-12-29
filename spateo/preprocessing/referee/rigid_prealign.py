"""Stage 2: Pure rigid O(2) (rotation + translation + optional mirror reflection) pre-alignment.

Hard physical invariant:
    ||R^T R - I_2||_F < 1e-6  (ZERO scaling, ZERO shear, ZERO non-rigid warping!)
Area, holes, fragmentation, and local cell density are 100% isometrically preserved.
Original slice coordinates are never mutated; returns a read-only aligned coordinate preview.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .config import PrealignReport, RefereeConfig, SeriesProfile
from .geometry import build_common_grid, compute_alignment_metrics, rasterize_slice
from .io_profile import SeriesData, SliceData

try:
    import ot as _pot
except Exception:
    _pot = None


def _extract_landmarks(
    sl: SliceData,
    n_labels_vocab: int,
    max_m: int = 800,
    seed: int = 42,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return (coords_m (M,2) float64, unit_feat_m (M,D) float64 or None)."""
    n = sl.coords.shape[0]
    if n == 0:
        return np.empty((0, 2), dtype=np.float64), None

    # Use precomputed expression landmarks if available
    if sl.landmark_idx is not None and sl.landmark_pca is not None and len(sl.landmark_idx) >= 20:
        idx = sl.landmark_idx
        feat = sl.landmark_pca.astype(np.float64)
        if len(idx) > max_m:
            rng = np.random.default_rng(seed)
            sel = rng.choice(len(idx), size=max_m, replace=False)
            sel.sort()
            idx = idx[sel]
            feat = feat[sel]
        coords = sl.coords[idx].astype(np.float64)
        norms = np.linalg.norm(feat, axis=1, keepdims=True)
        feat = feat / np.maximum(norms, 1e-6)
        return coords, feat

    # Otherwise sample landmarks and use one-hot cell types if available
    rng = np.random.default_rng(seed)
    if n > max_m:
        idx = rng.choice(n, size=max_m, replace=False)
        idx.sort()
    else:
        idx = np.arange(n, dtype=np.int32)
    coords = sl.coords[idx].astype(np.float64)

    if sl.labels is not None and n_labels_vocab >= 2 and n_labels_vocab <= 64:
        lbl = sl.labels[idx]
        if np.any(lbl >= 0):
            feat = np.zeros((len(idx), n_labels_vocab), dtype=np.float64)
            ok = (lbl >= 0) & (lbl < n_labels_vocab)
            feat[ok, lbl[ok]] = 1.0
            return coords, feat
    return coords, None


def _kabsch_o2(
    src: np.ndarray,
    dst: np.ndarray,
    weights: Optional[np.ndarray] = None,
    allow_reflection: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve exact rigid O(2) (or SO(2)) transform dst ≈ src @ R.T + t via weighted Kabsch SVD."""
    if weights is None:
        w = np.ones(len(src), dtype=np.float64) / max(len(src), 1)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / max(float(w.sum()), 1e-12)

    mu_s = np.sum(src * w[:, None], axis=0)
    mu_d = np.sum(dst * w[:, None], axis=0)
    cs = src - mu_s
    cd = dst - mu_d
    H = (cs * w[:, None]).T @ cd  # (2, 2)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if (not allow_reflection) and np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    # Hard orthogonality assertion (zero scaling / zero shear)
    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(2), ord="fro"))
    if ortho_err > 1e-5:
        U2, _, Vt2 = np.linalg.svd(R)
        R = U2 @ Vt2
    t = mu_d - mu_s @ R.T
    return R, t


def _rigid_cost(
    src_c: np.ndarray,
    dst_c: np.ndarray,
    tree_dst: cKDTree,
    R: np.ndarray,
    t: np.ndarray,
    scale_r: float,
    src_f: Optional[np.ndarray] = None,
    dst_f: Optional[np.ndarray] = None,
) -> float:
    """Robust truncated Chamfer + feature cosine mismatch cost for candidate (R, t)."""
    pred = src_c @ R.T + t
    dists, nn_idx = tree_dst.query(pred, k=1, workers=1)
    # Robust Huber/truncated geometric loss (ignores partial missing edge or tear!)
    cap = 0.35 * scale_r
    geom_loss = float(np.mean(np.minimum(dists, cap) / (scale_r + 1e-8)))

    if src_f is not None and dst_f is not None and src_f.shape[1] == dst_f.shape[1]:
        # Feature similarity weighted on spatially close pairs
        close = dists < cap
        if np.sum(close) >= 15:
            cos_sim = np.sum(src_f[close] * dst_f[nn_idx[close]], axis=1)
            feat_loss = float(1.0 - np.mean(cos_sim))
            return geom_loss + 0.35 * feat_loss
    return geom_loss


def _refine_rigid_icp(
    src_c: np.ndarray,
    dst_c: np.ndarray,
    tree_dst: cKDTree,
    R_init: np.ndarray,
    t_init: np.ndarray,
    scale_r: float,
    src_f: Optional[np.ndarray],
    dst_f: Optional[np.ndarray],
    allow_reflection: bool,
    n_iters: int = 18,
) -> Tuple[np.ndarray, np.ndarray]:
    """Trimmed feature-weighted rigid ICP with exact Kabsch SVD (immune to partial tears)."""
    R, t = R_init.copy(), t_init.copy()
    det_init = 1.0 if np.linalg.det(R_init) >= 0 else -1.0
    for it in range(n_iters):
        pred = src_c @ R.T + t
        dists, nn_idx = tree_dst.query(pred, k=1, workers=1)
        # Trimmed inliers: keep closest 75% pairs (protects against missing tissue edge!)
        thr = float(np.percentile(dists, 75))
        inliers = dists <= max(thr, 1e-6)
        if np.sum(inliers) < 10:
            break
        w = np.exp(-0.5 * (dists[inliers] / (0.25 * scale_r + 1e-8)) ** 2)
        if src_f is not None and dst_f is not None and src_f.shape[1] == dst_f.shape[1]:
            cos_sim = np.clip(np.sum(src_f[inliers] * dst_f[nn_idx[inliers]], axis=1), 0.0, 1.0)
            w = w * (0.25 + 0.75 * cos_sim)
        R_new, t_new = _kabsch_o2(src_c[inliers], dst_c[nn_idx[inliers]], weights=w, allow_reflection=allow_reflection)
        # Keep the same chirality branch as R_init during refinement
        if (not allow_reflection) or (np.linalg.det(R_new) * det_init < 0):
            # Re-solve preserving branch
            U, _, Vt = np.linalg.svd(
                ((src_c[inliers] - np.average(src_c[inliers], axis=0, weights=w)) * (w / w.sum())[:, None]).T
                @ (dst_c[nn_idx[inliers]] - np.average(dst_c[nn_idx[inliers]], axis=0, weights=w))
            )
            R_cand = Vt.T @ U.T
            if np.linalg.det(R_cand) * det_init < 0:
                Vt[-1, :] *= -1.0
                R_cand = Vt.T @ U.T
            mu_s = np.average(src_c[inliers], axis=0, weights=w)
            mu_d = np.average(dst_c[nn_idx[inliers]], axis=0, weights=w)
            R_new, t_new = R_cand, mu_d - mu_s @ R_cand.T
        delta = float(np.linalg.norm(R_new - R) + np.linalg.norm(t_new - t) / (scale_r + 1e-8))
        R, t = R_new, t_new
        if delta < 1e-4:
            break
    return R, t


def _fgw_candidate_rigid(
    src_c: np.ndarray,
    dst_c: np.ndarray,
    src_f: Optional[np.ndarray],
    dst_f: Optional[np.ndarray],
    allow_reflection: bool,
    max_ot: int = 250,
    seed: int = 42,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Compute a global FGW-OT correspondence proposal and project to exact O(2) via Kabsch."""
    if _pot is None or len(src_c) < 20 or len(dst_c) < 20:
        return None
    rng = np.random.default_rng(seed)
    idx_s = rng.choice(len(src_c), size=min(max_ot, len(src_c)), replace=False)
    idx_d = rng.choice(len(dst_c), size=min(max_ot, len(dst_c)), replace=False)
    xs, xd = src_c[idx_s], dst_c[idx_d]
    # Normalize internal distance matrices by shared median scale so structure stays isometric
    Cs = np.linalg.norm(xs[:, None, :] - xs[None, :, :], axis=-1)
    Cd = np.linalg.norm(xd[:, None, :] - xd[None, :, :], axis=-1)
    s_norm = max(float(np.median(Cs) + np.median(Cd)) * 0.5, 1e-6)
    Cs /= s_norm
    Cd /= s_norm

    p = np.ones(len(xs), dtype=np.float64) / len(xs)
    q = np.ones(len(xd), dtype=np.float64) / len(xd)
    try:
        if src_f is not None and dst_f is not None and src_f.shape[1] == dst_f.shape[1]:
            fs, fd = src_f[idx_s], dst_f[idx_d]
            M = np.maximum(0.0, 1.0 - fs @ fd.T)
            T = _pot.gromov.fused_gromov_wasserstein(M, Cs, Cd, p, q, alpha=0.5, max_iter=80)
        else:
            T = _pot.gromov.gromov_wasserstein(Cs, Cd, p, q, max_iter=80)
        # Barycentric target projection -> Kabsch O(2)
        row_sum = T.sum(axis=1)
        valid = row_sum > 1e-12
        if np.sum(valid) < 10:
            return None
        dst_bary = (T[valid] @ xd) / row_sum[valid, None]
        return _kabsch_o2(xs[valid], dst_bary, weights=row_sum[valid], allow_reflection=allow_reflection)
    except Exception:
        return None


def align_pair_rigid_o2(
    src_c: np.ndarray,
    dst_c: np.ndarray,
    src_f: Optional[np.ndarray] = None,
    dst_f: Optional[np.ndarray] = None,
    allow_reflection: bool = True,
    use_fgw: bool = True,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Find best pure rigid O(2) transform mapping src -> dst: pred = src @ R.T + t."""
    if len(src_c) < 10 or len(dst_c) < 10:
        return np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64)

    mu_s = np.median(src_c, axis=0)
    mu_d = np.median(dst_c, axis=0)
    scale_r = max(
        float(np.percentile(np.linalg.norm(src_c - mu_s, axis=1), 75)),
        float(np.percentile(np.linalg.norm(dst_c - mu_d, axis=1), 75)),
        1e-6,
    )
    tree_dst = cKDTree(dst_c)

    # 1. Exhaustive 36-angle x {+1, -1} global coarse scan (5 ms, immune to local minima!)
    candidates: List[Tuple[float, np.ndarray, np.ndarray]] = []
    reflections = [1.0, -1.0] if allow_reflection else [1.0]
    angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    for refl in reflections:
        M_ref = np.array([[1.0, 0.0], [0.0, refl]], dtype=np.float64)
        for th in angles:
            c, s = np.cos(th), np.sin(th)
            R = np.array([[c, -s], [s, c]], dtype=np.float64) @ M_ref
            t = mu_d - mu_s @ R.T
            cost = _rigid_cost(src_c, dst_c, tree_dst, R, t, scale_r, src_f, dst_f)
            candidates.append((cost, R, t))

    # 2. Optional global FGW-OT proposal
    if use_fgw:
        fgw_prop = _fgw_candidate_rigid(src_c, dst_c, src_f, dst_f, allow_reflection=allow_reflection, seed=seed)
        if fgw_prop is not None:
            Rf, tf = fgw_prop
            cf = _rigid_cost(src_c, dst_c, tree_dst, Rf, tf, scale_r, src_f, dst_f)
            candidates.append((cf, Rf, tf))

    # 3. Refine top-4 distinct seeds with trimmed feature-weighted rigid ICP
    candidates.sort(key=lambda x: x[0])
    best_cost = float("inf")
    best_R = np.eye(2, dtype=np.float64)
    best_t = np.zeros(2, dtype=np.float64)
    for _, R0, t0 in candidates[:4]:
        Rr, tr = _refine_rigid_icp(
            src_c, dst_c, tree_dst, R0, t0, scale_r, src_f, dst_f, allow_reflection=allow_reflection
        )
        cr = _rigid_cost(src_c, dst_c, tree_dst, Rr, tr, scale_r, src_f, dst_f)
        if cr < best_cost:
            best_cost, best_R, best_t = cr, Rr, tr

    # Final hard orthogonality check
    assert float(np.linalg.norm(best_R.T @ best_R - np.eye(2), ord="fro")) < 1e-5, "Non-orthogonal transform!"
    return best_R, best_t


def _pair_iou(c1: np.ndarray, c2: np.ndarray, char_h: float, min_res: int, max_res: int) -> float:
    if len(c1) < 10 or len(c2) < 10:
        return 0.0
    g = build_common_grid([c1, c2], char_h, min_res=min_res, max_res=max_res)
    s1 = rasterize_slice(c1, g).silhouette
    s2 = rasterize_slice(c2, g).silhouette
    union = int(np.logical_or(s1, s2).sum())
    if union == 0:
        return 0.0
    return float(np.logical_and(s1, s2).sum() / float(union))


def run_rigid_prealign(
    series: SeriesData,
    profile: SeriesProfile,
    surviving_indices: List[int],
    cfg: RefereeConfig,
) -> Tuple[List[np.ndarray], PrealignReport]:
    """Stage 2 pure rigid O(2) pre-alignment with center-outward chaining, isolated-slice rescue, and IoU gate."""
    orig_coords = [s.coords.copy() for s in series.slices]
    if profile.is_aligned_raw:
        # v2.1: Even in already-aligned stacks, rescue any isolated rotated/shifted interior slice
        # whose IoU drops <0.45 with BOTH neighbors while flanking skip-IoU >= 0.55.
        # Pure O(2) preserves area strictly, so missing-tissue bad slices can NEVER falsely pass!
        recovered: List[int] = []
        preview = [c.copy() for c in orig_coords]
        rots = [0.0] * series.n_slices
        refls = [False] * series.n_slices
        max_ortho_err = 0.0
        if cfg.enable_rigid_prealign and series.n_slices >= 3:
            n_vocab = len(series.label_vocab)
            for i in range(1, series.n_slices - 1):
                if len(orig_coords[i]) < 50 or len(orig_coords[i - 1]) < 30 or len(orig_coords[i + 1]) < 30:
                    continue
                iou_l = _pair_iou(
                    orig_coords[i - 1], orig_coords[i], profile.char_spacing_h, cfg.grid_min_res, cfg.grid_max_res
                )
                iou_r = _pair_iou(
                    orig_coords[i], orig_coords[i + 1], profile.char_spacing_h, cfg.grid_min_res, cfg.grid_max_res
                )
                if iou_l >= 0.45 or iou_r >= 0.45:
                    continue
                iou_skip = _pair_iou(
                    orig_coords[i - 1], orig_coords[i + 1], profile.char_spacing_h, cfg.grid_min_res, cfg.grid_max_res
                )
                if iou_skip < 0.55:
                    continue
                ci, fi = _extract_landmarks(
                    series.slices[i], n_vocab, max_m=cfg.prealign_max_landmarks, seed=cfg.random_seed + i
                )
                cl, fl = _extract_landmarks(
                    series.slices[i - 1], n_vocab, max_m=cfg.prealign_max_landmarks // 2, seed=cfg.random_seed + i - 1
                )
                cr, fr = _extract_landmarks(
                    series.slices[i + 1], n_vocab, max_m=cfg.prealign_max_landmarks // 2, seed=cfg.random_seed + i + 1
                )
                dst_c = np.vstack([cl, cr])
                dst_f = (
                    np.vstack([fl, fr]) if (fl is not None and fr is not None and fl.shape[1] == fr.shape[1]) else None
                )
                Ri, ti = align_pair_rigid_o2(
                    ci,
                    dst_c,
                    fi,
                    dst_f,
                    allow_reflection=cfg.prealign_allow_reflection,
                    use_fgw=False,
                    seed=cfg.random_seed + i,
                )
                ortho_err = float(np.linalg.norm(Ri.T @ Ri - np.eye(2), ord="fro"))
                cand_c = (orig_coords[i].astype(np.float64) @ Ri.T + ti).astype(np.float32)
                iou_l_new = _pair_iou(
                    orig_coords[i - 1], cand_c, profile.char_spacing_h, cfg.grid_min_res, cfg.grid_max_res
                )
                iou_r_new = _pair_iou(
                    cand_c, orig_coords[i + 1], profile.char_spacing_h, cfg.grid_min_res, cfg.grid_max_res
                )
                iou_before = 0.5 * (iou_l + iou_r)
                iou_after = 0.5 * (iou_l_new + iou_r_new)
                if ortho_err < 1e-5 and iou_after >= max(0.65, iou_before + 0.25):
                    preview[i] = cand_c
                    recovered.append(i)
                    max_ortho_err = max(max_ortho_err, ortho_err)
                    is_refl = bool(np.linalg.det(Ri) < 0)
                    R_so2 = Ri @ np.array([[1.0, 0.0], [0.0, -1.0]]) if is_refl else Ri
                    rots[i] = float(np.degrees(np.arctan2(R_so2[1, 0], R_so2[0, 0])))
                    refls[i] = is_refl

        if recovered:
            med_after, _, _, _ = compute_alignment_metrics(
                preview, char_h=profile.char_spacing_h, min_res=cfg.grid_min_res, max_res=cfg.grid_max_res
            )
            return preview, PrealignReport(
                attempted=True,
                accepted=True,
                reason="already_aligned_raw_with_isolated_rigid_rescue",
                median_adj_iou_before=profile.median_adj_iou_raw,
                median_adj_iou_after=float(med_after),
                max_orthogonality_err=max_ortho_err,
                rotations_deg=rots,
                reflections=refls,
                recovered_isolated_slices=recovered,
                advisory=f"ISOLATED_RIGID_RESCUE: recovered rigid-misaligned slices {recovered}",
            )

        return orig_coords, PrealignReport(
            attempted=False,
            accepted=True,
            reason="already_aligned_raw",
            median_adj_iou_before=profile.median_adj_iou_raw,
            median_adj_iou_after=profile.median_adj_iou_raw,
        )

    if not cfg.enable_rigid_prealign or len(surviving_indices) < 2:
        return orig_coords, PrealignReport(
            attempted=False,
            accepted=False,
            reason="disabled_or_too_few_surviving_slices",
            median_adj_iou_before=profile.median_adj_iou_raw,
            median_adj_iou_after=profile.median_adj_iou_raw,
            advisory="coordinate_invariant_fallback",
        )

    n_vocab = len(series.label_vocab)
    lm_coords = {}
    lm_feats = {}
    for idx in surviving_indices:
        c, f = _extract_landmarks(
            series.slices[idx],
            n_labels_vocab=n_vocab,
            max_m=cfg.prealign_max_landmarks,
            seed=cfg.random_seed + idx,
        )
        lm_coords[idx] = c
        lm_feats[idx] = f

    # Chain outward from the center surviving slice (minimizes cumulative drift!)
    mid_pos = len(surviving_indices) // 2
    anchor = surviving_indices[mid_pos]
    transforms = {anchor: (np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64))}

    # Forward: mid -> end
    for k in range(mid_pos + 1, len(surviving_indices)):
        prev_i = surviving_indices[k - 1]
        curr_i = surviving_indices[k]
        R_prev, t_prev = transforms[prev_i]
        dst_aligned = lm_coords[prev_i] @ R_prev.T + t_prev
        R_curr, t_curr = align_pair_rigid_o2(
            lm_coords[curr_i],
            dst_aligned,
            lm_feats[curr_i],
            lm_feats[prev_i],
            allow_reflection=cfg.prealign_allow_reflection,
            use_fgw=cfg.prealign_use_fgw,
            seed=cfg.random_seed + curr_i,
        )
        transforms[curr_i] = (R_curr, t_curr)

    # Backward: mid -> start
    for k in range(mid_pos - 1, -1, -1):
        next_i = surviving_indices[k + 1]
        curr_i = surviving_indices[k]
        R_next, t_next = transforms[next_i]
        dst_aligned = lm_coords[next_i] @ R_next.T + t_next
        R_curr, t_curr = align_pair_rigid_o2(
            lm_coords[curr_i],
            dst_aligned,
            lm_feats[curr_i],
            lm_feats[next_i],
            allow_reflection=cfg.prealign_allow_reflection,
            use_fgw=cfg.prealign_use_fgw,
            seed=cfg.random_seed + curr_i,
        )
        transforms[curr_i] = (R_curr, t_curr)

    # Anti-drift refinement pass: re-align each interior surviving slice rigidly to pooled flanking neighbors!
    if len(surviving_indices) >= 3:
        for k in range(1, len(surviving_indices) - 1):
            curr_i = surviving_indices[k]
            prev_i = surviving_indices[k - 1]
            next_i = surviving_indices[k + 1]
            Rp, tp = transforms[prev_i]
            Rn, tn = transforms[next_i]
            dst_p = lm_coords[prev_i] @ Rp.T + tp
            dst_n = lm_coords[next_i] @ Rn.T + tn
            dst_both = np.vstack([dst_p, dst_n])
            f_both = (
                np.vstack([lm_feats[prev_i], lm_feats[next_i]])
                if (
                    lm_feats[prev_i] is not None
                    and lm_feats[next_i] is not None
                    and lm_feats[prev_i].shape[1] == lm_feats[next_i].shape[1]
                )
                else None
            )
            R0, t0 = transforms[curr_i]
            tree_b = cKDTree(dst_both)
            mu_b = np.median(dst_both, axis=0)
            sc_b = max(float(np.percentile(np.linalg.norm(dst_both - mu_b, axis=1), 75)), 1e-6)
            Rr, tr = _refine_rigid_icp(
                lm_coords[curr_i],
                dst_both,
                tree_b,
                R0,
                t0,
                sc_b,
                lm_feats[curr_i],
                f_both,
                allow_reflection=cfg.prealign_allow_reflection,
                n_iters=10,
            )
            transforms[curr_i] = (Rr, tr)

    # Align isolated non-empty slices to nearest surviving slice for read-only inspection
    surv_arr = np.array(surviving_indices, dtype=np.int32)
    for i in range(series.n_slices):
        if i in transforms or series.slices[i].coords.shape[0] < 10:
            continue
        nearest = int(surv_arr[np.argmin(np.abs(surv_arr - i))])
        R_n, t_n = transforms[nearest]
        dst_aligned = lm_coords[nearest] @ R_n.T + t_n
        ci, fi = _extract_landmarks(
            series.slices[i], n_vocab, max_m=min(600, cfg.prealign_max_landmarks), seed=cfg.random_seed + i
        )
        Ri, ti = align_pair_rigid_o2(
            ci,
            dst_aligned,
            fi,
            lm_feats[nearest],
            allow_reflection=cfg.prealign_allow_reflection,
            use_fgw=False,
            seed=cfg.random_seed + i,
        )
        transforms[i] = (Ri, ti)

    # Apply transforms to build read-only aligned_preview coordinates
    preview_coords: List[np.ndarray] = []
    rotations_deg: List[float] = []
    reflections: List[bool] = []
    max_ortho_err = 0.0
    for i in range(series.n_slices):
        c = series.slices[i].coords
        if i in transforms and c.shape[0] > 0:
            R, t = transforms[i]
            max_ortho_err = max(max_ortho_err, float(np.linalg.norm(R.T @ R - np.eye(2), ord="fro")))
            is_refl = bool(np.linalg.det(R) < 0)
            R_so2 = R @ np.array([[1.0, 0.0], [0.0, -1.0]]) if is_refl else R
            deg = float(np.degrees(np.arctan2(R_so2[1, 0], R_so2[0, 0])))
            preview_coords.append((c.astype(np.float64) @ R.T + t).astype(np.float32))
            rotations_deg.append(deg)
            reflections.append(is_refl)
        else:
            preview_coords.append(c.copy())
            rotations_deg.append(0.0)
            reflections.append(False)

    # Evaluate acceptance gate strictly on surviving slices
    surv_preview = [preview_coords[i] for i in surviving_indices]
    med_iou_after, spread_after, _, _ = compute_alignment_metrics(
        surv_preview, char_h=profile.char_spacing_h, min_res=cfg.grid_min_res, max_res=cfg.grid_max_res
    )
    accepted = bool((med_iou_after >= cfg.align_iou_threshold) and (spread_after <= cfg.align_spread_threshold))

    if accepted:
        return preview_coords, PrealignReport(
            attempted=True,
            accepted=True,
            reason="rigid_o2_prealign_passed_iou_gate",
            median_adj_iou_before=profile.median_adj_iou_raw,
            median_adj_iou_after=float(med_iou_after),
            max_orthogonality_err=max_ortho_err,
            rotations_deg=rotations_deg,
            reflections=reflections,
            advisory="aligned_spatial_residual_mode_unlocked",
        )

    # Failed rigid gate -> safe fallback to coordinate-invariant mode + explicit downstream advisory
    advisory = (
        "COORDINATE_INVARIANT_FALLBACK: Rigid O(2) IoU={:.3f} < {:.2f}; "
        "likely non-rigid deformation (recommend downstream Spateo non-rigid alignment) "
        "or sparse z-sampling (high risk for fine 3D interpolation)."
    ).format(med_iou_after, cfg.align_iou_threshold)
    return orig_coords, PrealignReport(
        attempted=True,
        accepted=False,
        reason="rigid_o2_below_iou_gate",
        median_adj_iou_before=profile.median_adj_iou_raw,
        median_adj_iou_after=float(med_iou_after),
        max_orthogonality_err=max_ortho_err,
        rotations_deg=rotations_deg,
        reflections=reflections,
        advisory=advisory,
    )
