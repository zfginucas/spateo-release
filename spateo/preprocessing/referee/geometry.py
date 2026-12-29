"""Adaptive O(N) spatial rasterization, morphology, and lattice-safe density primitives.

All functions are pure NumPy + SciPy, dimensionless, and designed to run in <30 ms
even on 450,000-cell Cerebellum slices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


@dataclass
class GridSpec:
    """Common or per-slice 2D raster specification."""

    xmin: float
    ymin: float
    dg: float
    nx: int
    ny: int


@dataclass
class SliceRaster:
    """Per-slice rasterized fields and topological masks on a GridSpec."""

    grid: GridSpec
    counts: np.ndarray          # (nx, ny) int32 cell counts per bin
    log_density: np.ndarray     # (nx, ny) float32 log2(counts + 1)
    log_umi_med: np.ndarray     # (nx, ny) float32 median log2(umi + 1), NaN where count < 3
    silhouette: np.ndarray      # (nx, ny) bool solid tissue mask A_i
    holes: np.ndarray           # (nx, ny) bool enclosed interior void mask H_i
    cell_ix: np.ndarray         # (N,) int32 grid x index per cell (-1 if outside)
    cell_iy: np.ndarray         # (N,) int32 grid y index per cell (-1 if outside)
    area_phys: float            # physical area of A_i in coordinate^2 units
    n_cc: int                   # number of significant (>=1%) connected components
    main_cc_frac: float         # fraction of A_i in the largest connected component
    hole_ratio: float           # |H_i| / (|A_i| + |H_i|)


def _deterministic_subsample(coords: np.ndarray, max_n: int, seed: int = 42) -> np.ndarray:
    """Deterministic subsample preserving spatial coverage without sorting jitter."""
    n = coords.shape[0]
    if n <= max_n:
        return coords
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_n, replace=False)
    idx.sort()
    return coords[idx]


def estimate_slice_spacing(
    coords: np.ndarray,
    k_char: int = 6,
    max_n: int = 20000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Return (median k=6 neighbor distance h, 1-NN CV for lattice detection)."""
    n = coords.shape[0]
    if n < 10:
        return float("nan"), float("nan")
    pts = _deterministic_subsample(np.asarray(coords, dtype=np.float64), max_n, seed=seed)
    # Build tree on all points if small, else subsampled points (for h we scale by sqrt(n/len(pts)))
    scale_corr = np.sqrt(len(pts) / float(n))
    tree = cKDTree(pts)
    k_query = min(k_char + 1, len(pts))
    dists, _ = tree.query(pts, k=k_query, workers=1)
    r1 = dists[:, 1]
    r1_pos = r1[r1 > 1e-12]
    if len(r1_pos) >= 5:
        nn1_cv = float(np.std(r1_pos) / (np.mean(r1_pos) + 1e-12))
    else:
        nn1_cv = 0.0
    rk = dists[:, -1] * scale_corr
    h = float(np.median(rk))
    if not np.isfinite(h) or h <= 0:
        span = float(np.max(np.ptp(pts, axis=0)))
        h = max(span / np.sqrt(max(n, 1)), 1e-3)
    return h, nn1_cv


def compute_k_density(
    coords: np.ndarray,
    k: int = 30,
    max_query: int = 25000,
    seed: int = 42,
) -> float:
    """Lattice-safe median k-NN log2 spatial density: median(log2(k / (pi * r_k^2))).

    Queries a deterministic subsample of up to `max_query` points against the FULL
    cKDTree so the exact local density is preserved even for 450,000-cell slices.
    """
    n = coords.shape[0]
    if n < 10:
        return float("nan")
    pts = np.asarray(coords, dtype=np.float64)
    k_eff = min(k, n - 1)
    tree = cKDTree(pts)
    qpts = _deterministic_subsample(pts, max_query, seed=seed)
    dists, _ = tree.query(qpts, k=k_eff + 1, workers=1)
    rk = dists[:, -1]
    area = np.pi * (rk ** 2) + 1e-12
    dens = np.log2(float(k_eff) / area)
    return float(np.median(dens))


def build_common_grid(
    coords_list: List[np.ndarray],
    char_h: float,
    min_res: int = 48,
    max_res: int = 256,
) -> GridSpec:
    """Construct a bounded-resolution shared GridSpec across aligned non-empty slices."""
    xs_lo, xs_hi, ys_lo, ys_hi = [], [], [], []
    for c in coords_list:
        if c.shape[0] < 5:
            continue
        xs_lo.append(float(np.percentile(c[:, 0], 0.5)))
        xs_hi.append(float(np.percentile(c[:, 0], 99.5)))
        ys_lo.append(float(np.percentile(c[:, 1], 0.5)))
        ys_hi.append(float(np.percentile(c[:, 1], 99.5)))
    if not xs_lo:
        return GridSpec(xmin=0.0, ymin=0.0, dg=1.0, nx=min_res, ny=min_res)
    pad = 2.5 * max(char_h, 1e-6)
    xmin = float(np.min(xs_lo)) - pad
    xmax = float(np.max(xs_hi)) + pad
    ymin = float(np.min(ys_lo)) - pad
    ymax = float(np.max(ys_hi)) + pad
    span = max(xmax - xmin, ymax - ymin, 1e-6)
    dg = float(np.clip(2.0 * char_h, span / float(max_res), span / float(min_res)))
    nx = int(np.clip(np.ceil((xmax - xmin) / dg), 8, max_res + 8))
    ny = int(np.clip(np.ceil((ymax - ymin) / dg), 8, max_res + 8))
    return GridSpec(xmin=xmin, ymin=ymin, dg=dg, nx=nx, ny=ny)


def build_local_grid(
    coords: np.ndarray,
    char_h: float,
    min_res: int = 48,
    max_res: int = 256,
) -> GridSpec:
    """Construct a slice-local GridSpec (invariant to rigid rotation/translation)."""
    if coords.shape[0] < 5:
        return GridSpec(xmin=0.0, ymin=0.0, dg=1.0, nx=min_res, ny=min_res)
    pad = 2.5 * max(char_h, 1e-6)
    xmin = float(np.percentile(coords[:, 0], 0.5)) - pad
    xmax = float(np.percentile(coords[:, 0], 99.5)) + pad
    ymin = float(np.percentile(coords[:, 1], 0.5)) - pad
    ymax = float(np.percentile(coords[:, 1], 99.5)) + pad
    span = max(xmax - xmin, ymax - ymin, 1e-6)
    dg = float(np.clip(2.0 * char_h, span / float(max_res), span / float(min_res)))
    nx = int(np.clip(np.ceil((xmax - xmin) / dg), 8, max_res + 8))
    ny = int(np.clip(np.ceil((ymax - ymin) / dg), 8, max_res + 8))
    return GridSpec(xmin=xmin, ymin=ymin, dg=dg, nx=nx, ny=ny)


def _extract_silhouette_and_holes(
    occ: np.ndarray,
    min_comp_frac: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """Extract solid silhouette A_i, enclosed holes H_i, n_cc, and main_cc_frac."""
    if not np.any(occ):
        empty = np.zeros_like(occ, dtype=bool)
        return empty, empty, 0, 0.0

    # Morphological closing of radius 1 grid cell (3x3 cross/square) bridges single-bin gaps
    struct_close = np.ones((3, 3), dtype=bool)
    closed = ndimage.binary_closing(occ, structure=struct_close)

    # 8-connected components for foreground tissue
    struct_8 = np.ones((3, 3), dtype=int)
    lbl, n_raw = ndimage.label(closed, structure=struct_8)
    if n_raw == 0:
        empty = np.zeros_like(occ, dtype=bool)
        return empty, empty, 0, 0.0

    sizes = np.bincount(lbl.ravel())[1:]
    total_pix = float(sizes.sum())
    keep_ids = np.where(sizes >= max(1.0, min_comp_frac * total_pix))[0] + 1
    if len(keep_ids) == 0:
        keep_ids = np.array([int(np.argmax(sizes)) + 1])

    silhouette = np.isin(lbl, keep_ids)
    kept_sizes = sizes[keep_ids - 1]
    n_cc = int(len(kept_sizes))
    main_cc_frac = float(kept_sizes.max() / (kept_sizes.sum() + 1e-12))

    # Flood-fill external background from padded 1-pixel outer ring using 4-connectivity
    inv = ~silhouette
    padded = np.pad(inv, pad_width=1, mode="constant", constant_values=True)
    struct_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
    bg_lbl, _ = ndimage.label(padded, structure=struct_4)
    ext_label = bg_lbl[0, 0]
    ext_bg = (bg_lbl[1:-1, 1:-1] == ext_label)
    holes = inv & (~ext_bg)
    return silhouette, holes, n_cc, main_cc_frac


def rasterize_slice(
    coords: np.ndarray,
    grid: GridSpec,
    total_counts: Optional[np.ndarray] = None,
    min_cells_umi_bin: int = 3,
) -> SliceRaster:
    """Vectorized O(N) rasterization of coordinates and optional total_counts onto GridSpec."""
    n = coords.shape[0]
    nx, ny = grid.nx, grid.ny
    counts = np.zeros((nx, ny), dtype=np.int32)
    log_umi_med = np.full((nx, ny), np.nan, dtype=np.float32)

    if n == 0:
        empty = np.zeros((nx, ny), dtype=bool)
        return SliceRaster(
            grid=grid,
            counts=counts,
            log_density=np.zeros((nx, ny), dtype=np.float32),
            log_umi_med=log_umi_med,
            silhouette=empty,
            holes=empty,
            cell_ix=np.empty(0, dtype=np.int32),
            cell_iy=np.empty(0, dtype=np.int32),
            area_phys=0.0,
            n_cc=0,
            main_cc_frac=0.0,
            hole_ratio=0.0,
        )

    ix = np.floor((coords[:, 0] - grid.xmin) / grid.dg).astype(np.int32)
    iy = np.floor((coords[:, 1] - grid.ymin) / grid.dg).astype(np.int32)
    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    cell_ix = np.where(valid, ix, -1).astype(np.int32)
    cell_iy = np.where(valid, iy, -1).astype(np.int32)

    flat_idx = ix[valid] * ny + iy[valid]
    c_flat = np.bincount(flat_idx, minlength=nx * ny)
    counts = c_flat.reshape(nx, ny).astype(np.int32)
    log_density = np.log2(counts.astype(np.float32) + 1.0)

    if total_counts is not None and len(total_counts) == n and np.any(valid):
        # Fast O(N log N) grouped median via sort on flat bin index
        u_valid = np.log2(np.maximum(total_counts[valid].astype(np.float64), 0.0) + 1.0)
        order = np.argsort(flat_idx, kind="mergesort")
        s_idx = flat_idx[order]
        s_u = u_valid[order]
        uniq, starts, cnts = np.unique(s_idx, return_index=True, return_counts=True)
        out_flat = np.full(nx * ny, np.nan, dtype=np.float32)
        for b, st, ct in zip(uniq, starts, cnts):
            if ct >= min_cells_umi_bin:
                out_flat[b] = float(np.median(s_u[st : st + ct]))
        log_umi_med = out_flat.reshape(nx, ny)

    silhouette, holes, n_cc, main_cc_frac = _extract_silhouette_and_holes(counts >= 1)
    n_sil = int(silhouette.sum())
    n_hol = int(holes.sum())
    area_phys = float(n_sil) * (grid.dg ** 2)
    hole_ratio = float(n_hol / (n_sil + n_hol + 1e-12)) if n_sil > 0 else 0.0

    return SliceRaster(
        grid=grid,
        counts=counts,
        log_density=log_density,
        log_umi_med=log_umi_med,
        silhouette=silhouette,
        holes=holes,
        cell_ix=cell_ix,
        cell_iy=cell_iy,
        area_phys=area_phys,
        n_cc=n_cc,
        main_cc_frac=main_cc_frac,
        hole_ratio=hole_ratio,
    )


def compute_alignment_metrics(
    coords_list: List[np.ndarray],
    char_h: float,
    min_res: int = 48,
    max_res: int = 256,
) -> Tuple[float, float, List[float], float]:
    """Compute (median_adj_iou, centroid_spread_ratio, adj_ious, median_adj_angle_deg)."""
    nonempty = [i for i, c in enumerate(coords_list) if c.shape[0] >= 20]
    if len(nonempty) < 2:
        return 0.0, float("inf"), [], float("nan")

    # Centroids, radii, and principal axis angles
    centroids = []
    radii = []
    angles = []
    for i in nonempty:
        c = coords_list[i]
        mu = np.median(c, axis=0)
        centroids.append(mu)
        d = np.sqrt(np.sum((c - mu) ** 2, axis=1))
        radii.append(float(np.percentile(d, 75)))
        # PCA orientation angle (mod 180 deg)
        sub = _deterministic_subsample(c, 5000, seed=42)
        centered = sub - np.mean(sub, axis=0)
        cov = np.cov(centered.T)
        if cov.shape == (2, 2) and np.all(np.isfinite(cov)):
            eigvals, eigvecs = np.linalg.eigh(cov)
            v = eigvecs[:, 1]
            ang = float(np.degrees(np.arctan2(v[1], v[0])) % 180.0)
        else:
            ang = float("nan")
        angles.append(ang)

    centroids_arr = np.asarray(centroids)
    med_c = np.median(centroids_arr, axis=0)
    med_r = max(float(np.median(radii)), 1e-6)
    spread = float(np.median(np.linalg.norm(centroids_arr - med_c, axis=1)) / med_r)

    # Adjacent principal-axis rotation delta (mod 180)
    da_list = []
    for k in range(len(angles) - 1):
        if np.isfinite(angles[k]) and np.isfinite(angles[k + 1]):
            diff = abs(angles[k + 1] - angles[k]) % 180.0
            da_list.append(min(diff, 180.0 - diff))
    med_da = float(np.median(da_list)) if da_list else float("nan")

    # If centroid spread is huge (>6x), slices sit in completely separate coordinate frames
    if spread > 6.0:
        return 0.0, spread, [0.0] * (len(nonempty) - 1), med_da

    grid = build_common_grid([coords_list[i] for i in nonempty], char_h, min_res=min_res, max_res=max_res)
    sils = [rasterize_slice(coords_list[i], grid, total_counts=None).silhouette for i in nonempty]
    ious = []
    for k in range(len(sils) - 1):
        inter = int(np.logical_and(sils[k], sils[k + 1]).sum())
        union = int(np.logical_or(sils[k], sils[k + 1]).sum())
        ious.append(float(inter / (union + 1e-12)) if union > 0 else 0.0)
    med_iou = float(np.median(ious)) if ious else 0.0
    return med_iou, spread, ious, med_da
