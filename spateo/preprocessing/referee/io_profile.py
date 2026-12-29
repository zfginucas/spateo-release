"""Layer 0 data container, compact .npz cache I/O, and 8-dim modality capability profiler.

Strict invariant: NEVER run cell-level QC filtering (no filter_cells / min_counts).
All cells present in the source series are preserved verbatim so real defects remain intact.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

from .config import RefereeConfig, SeriesProfile
from .geometry import compute_alignment_metrics, estimate_slice_spacing


@dataclass
class SliceData:
    """In-memory lightweight representation of a single 2D slice in a 3D stack."""

    name: str
    z: float
    coords: np.ndarray  # (N, 2) float32
    total_counts: Optional[np.ndarray]  # (N,) float32 or None if missing/log_norm
    n_genes: Optional[np.ndarray]  # (N,) int32 or None
    labels: Optional[np.ndarray]  # (N,) int32 (-1 for missing/NaN), or None
    chip_id: str = "chip0"
    landmark_idx: Optional[np.ndarray] = None  # (M,) int32
    landmark_pca: Optional[np.ndarray] = None  # (M, D) float32 for Stage-2 FGW-OT


@dataclass
class SeriesData:
    """In-memory lightweight representation of a full 3D serial spatial stack."""

    series_id: str
    group: str
    tech: str
    expr_scale_mode: str  # "raw_counts" | "log_norm" | "missing"
    slices: List[SliceData]
    label_vocab: List[str] = field(default_factory=list)
    hvg_pseudobulk: Optional[np.ndarray] = None  # (S, K_hvg) float32 log1p-CPM or mean log_norm
    hvg_names: List[str] = field(default_factory=list)
    source_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_slices(self) -> int:
        return len(self.slices)

    @property
    def z_coords(self) -> np.ndarray:
        return np.array([s.z for s in self.slices], dtype=np.float64)

    def content_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(f"{self.series_id}|{self.expr_scale_mode}|{len(self.slices)}".encode("utf-8"))
        for s in self.slices:
            h.update(f"{s.name}|{s.z:.6f}|{s.coords.shape[0]}|{s.chip_id}".encode("utf-8"))
        return h.hexdigest()


def detect_expr_scale_mode(X: Any) -> Tuple[str, Dict[str, Any]]:
    """Inspect expression matrix X (sparse or dense) without densifying it."""
    if X is None or X.shape[1] == 0:
        return "missing", {"n_vars": 0, "has_nan": False, "has_neg": False, "max_val": 0.0, "frac_int": 1.0}

    n_obs, n_vars = X.shape
    if sparse.issparse(X):
        data = X.data
    else:
        arr = np.asarray(X)
        data = arr[arr != 0]

    if data.size == 0:
        return "raw_counts", {
            "n_vars": int(n_vars),
            "has_nan": False,
            "has_neg": False,
            "max_val": 0.0,
            "frac_int": 1.0,
        }

    # Deterministic subsample of up to 20,000 nonzero entries
    if data.size > 20000:
        step = max(1, data.size // 20000)
        sample = np.asarray(data[::step][:20000], dtype=np.float64)
    else:
        sample = np.asarray(data, dtype=np.float64)

    has_nan = bool(not np.all(np.isfinite(sample)))
    finite = sample[np.isfinite(sample)]
    if finite.size == 0:
        return "missing", {"n_vars": int(n_vars), "has_nan": True, "has_neg": False, "max_val": 0.0, "frac_int": 0.0}

    min_val = float(np.min(finite))
    max_val = float(np.max(finite))
    has_neg = bool(min_val < -1e-6)
    frac_int = float(np.mean(np.abs(finite - np.round(finite)) < 1e-4))

    info = {
        "n_vars": int(n_vars),
        "has_nan": has_nan,
        "has_neg": has_neg,
        "min_val": min_val,
        "max_val": max_val,
        "frac_int": frac_int,
    }
    if (not has_neg) and frac_int >= 0.999 and max_val >= 2.0:
        return "raw_counts", info
    return "log_norm", info


def select_raw_matrix(adata: Any) -> Tuple[Any, str, str, Dict[str, Any]]:
    """Choose the cleanest raw-count matrix from an AnnData without modifying adata."""
    candidates: List[Tuple[str, Any]] = []
    for lk in ("raw", "counts", "counts_X", "total"):
        if hasattr(adata, "layers") and lk in adata.layers:
            candidates.append((f"layers[{lk}]", adata.layers[lk]))
    candidates.append(("X", adata.X))
    if getattr(adata, "raw", None) is not None and adata.raw.X is not None:
        candidates.append(("raw.X", adata.raw.X))

    best_fallback = None
    for src, mat in candidates:
        mode, info = detect_expr_scale_mode(mat)
        if mode == "raw_counts":
            return mat, mode, src, info
        if best_fallback is None:
            best_fallback = (mat, mode, src, info)
    assert best_fallback is not None
    return best_fallback


def compute_hvg_pseudobulk(
    slice_gene_sums: List[np.ndarray],
    slice_counts: List[int],
    expr_scale_mode: str,
    gene_names: Optional[Sequence[str]] = None,
    top_k: int = 500,
) -> Tuple[Optional[np.ndarray], List[str]]:
    """Compute (S, K_hvg) standardized pseudobulk expression matrix across a series."""
    if expr_scale_mode == "missing" or not slice_gene_sums:
        return None, []
    S = len(slice_gene_sums)
    G = len(slice_gene_sums[0])
    if G == 0:
        return None, []

    mat = np.zeros((S, G), dtype=np.float64)
    nonempty = []
    for i, (vec, n_c) in enumerate(zip(slice_gene_sums, slice_counts)):
        if n_c < 5:
            continue
        nonempty.append(i)
        if expr_scale_mode == "raw_counts":
            tot = float(np.sum(vec))
            if tot > 0:
                mat[i] = np.log1p(1e4 * (vec / tot))
        else:
            mat[i] = vec / max(float(n_c), 1.0)

    if len(nonempty) < 2:
        k_use = min(top_k, G)
        names = (
            [str(gene_names[j]) for j in range(k_use)] if gene_names is not None else [f"g{j}" for j in range(k_use)]
        )
        return mat[:, :k_use].astype(np.float32), names

    sub = mat[nonempty]
    expr_slices = np.sum(sub > 0, axis=0)
    min_slices = max(2, int(np.ceil(0.20 * len(nonempty))))
    cand = np.where(expr_slices >= min_slices)[0]
    if len(cand) < min(20, G):
        cand = np.where(expr_slices >= 1)[0]
    if len(cand) == 0:
        cand = np.arange(min(top_k, G))

    variances = np.var(sub[:, cand], axis=0)
    order = np.argsort(-variances)[: min(top_k, len(cand))]
    sel = cand[order]
    names = [str(gene_names[j]) for j in sel] if gene_names is not None else [f"g{j}" for j in sel]
    return mat[:, sel].astype(np.float32), names


def save_series_cache(series: SeriesData, path: str) -> None:
    """Persist SeriesData to a single compact compressed .npz file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    S = series.n_slices
    offsets = np.zeros(S + 1, dtype=np.int64)
    for i, sl in enumerate(series.slices):
        offsets[i + 1] = offsets[i] + sl.coords.shape[0]
    total_n = int(offsets[-1])

    coords_all = np.zeros((total_n, 2), dtype=np.float32)
    has_tc = any(s.total_counts is not None for s in series.slices)
    has_ng = any(s.n_genes is not None for s in series.slices)
    has_lbl = any(s.labels is not None for s in series.slices)

    tc_all = np.full(total_n, np.nan, dtype=np.float32) if has_tc else np.empty(0, dtype=np.float32)
    ng_all = np.full(total_n, -1, dtype=np.int32) if has_ng else np.empty(0, dtype=np.int32)
    lbl_all = np.full(total_n, -1, dtype=np.int32) if has_lbl else np.empty(0, dtype=np.int32)

    lm_offsets = np.zeros(S + 1, dtype=np.int64)
    lm_idx_list: List[np.ndarray] = []
    lm_pca_list: List[np.ndarray] = []
    lm_dim = 0
    for i, sl in enumerate(series.slices):
        a, b = int(offsets[i]), int(offsets[i + 1])
        if b > a:
            coords_all[a:b] = sl.coords.astype(np.float32)
            if has_tc and sl.total_counts is not None:
                tc_all[a:b] = sl.total_counts.astype(np.float32)
            if has_ng and sl.n_genes is not None:
                ng_all[a:b] = sl.n_genes.astype(np.int32)
            if has_lbl and sl.labels is not None:
                lbl_all[a:b] = sl.labels.astype(np.int32)
        if sl.landmark_idx is not None and sl.landmark_pca is not None and len(sl.landmark_idx) > 0:
            lm_idx_list.append(sl.landmark_idx.astype(np.int32))
            lm_pca_list.append(sl.landmark_pca.astype(np.float16))
            lm_dim = sl.landmark_pca.shape[1]
            lm_offsets[i + 1] = lm_offsets[i] + len(sl.landmark_idx)
        else:
            lm_offsets[i + 1] = lm_offsets[i]

    lm_idx_all = np.concatenate(lm_idx_list) if lm_idx_list else np.empty(0, dtype=np.int32)
    lm_pca_all = np.concatenate(lm_pca_list, axis=0) if lm_pca_list else np.empty((0, lm_dim), dtype=np.float16)

    meta = {
        "series_id": series.series_id,
        "group": series.group,
        "tech": series.tech,
        "expr_scale_mode": series.expr_scale_mode,
        "slice_names": [s.name for s in series.slices],
        "z_coords": [float(s.z) for s in series.slices],
        "chip_ids": [str(s.chip_id) for s in series.slices],
        "label_vocab": list(series.label_vocab),
        "hvg_names": list(series.hvg_names),
        "source_meta": series.source_meta,
    }
    hvg_pb = (
        series.hvg_pseudobulk.astype(np.float32)
        if series.hvg_pseudobulk is not None
        else np.empty((0, 0), dtype=np.float32)
    )

    np.savez_compressed(
        path,
        meta_json=np.array(json.dumps(meta, ensure_ascii=False)),
        offsets=offsets,
        coords_all=coords_all,
        tc_all=tc_all,
        ng_all=ng_all,
        lbl_all=lbl_all,
        hvg_pb=hvg_pb,
        lm_offsets=lm_offsets,
        lm_idx_all=lm_idx_all,
        lm_pca_all=lm_pca_all,
    )


def load_series_cache(path: str) -> SeriesData:
    """Load SeriesData from a compact .npz cache in <0.5s."""
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["meta_json"]))
        offsets = d["offsets"]
        coords_all = d["coords_all"]
        tc_all = d["tc_all"]
        ng_all = d["ng_all"]
        lbl_all = d["lbl_all"]
        hvg_pb = d["hvg_pb"]
        lm_offsets = d["lm_offsets"]
        lm_idx_all = d["lm_idx_all"]
        lm_pca_all = d["lm_pca_all"]

    S = len(meta["slice_names"])
    has_tc = tc_all.size > 0
    has_ng = ng_all.size > 0
    has_lbl = lbl_all.size > 0

    slices: List[SliceData] = []
    for i in range(S):
        a, b = int(offsets[i]), int(offsets[i + 1])
        la, lb = int(lm_offsets[i]), int(lm_offsets[i + 1])
        slices.append(
            SliceData(
                name=meta["slice_names"][i],
                z=float(meta["z_coords"][i]),
                coords=coords_all[a:b].copy(),
                total_counts=tc_all[a:b].copy() if has_tc else None,
                n_genes=ng_all[a:b].copy() if has_ng else None,
                labels=lbl_all[a:b].copy() if has_lbl else None,
                chip_id=meta["chip_ids"][i],
                landmark_idx=lm_idx_all[la:lb].copy() if lb > la else None,
                landmark_pca=lm_pca_all[la:lb].astype(np.float32) if lb > la else None,
            )
        )

    return SeriesData(
        series_id=meta["series_id"],
        group=meta["group"],
        tech=meta["tech"],
        expr_scale_mode=meta["expr_scale_mode"],
        slices=slices,
        label_vocab=meta.get("label_vocab", []),
        hvg_pseudobulk=hvg_pb if hvg_pb.size > 0 else None,
        hvg_names=meta.get("hvg_names", []),
        source_meta=meta.get("source_meta", {}),
    )


def profile_series(series: SeriesData, cfg: Optional[RefereeConfig] = None) -> SeriesProfile:
    """Layer 0 eight-dimensional physical capability probe."""
    cfg = cfg or RefereeConfig()
    S = series.n_slices
    coords_list = [s.coords for s in series.slices]

    # 1. Characteristic spacing h & lattice detection
    h_vals, cv_vals = [], []
    cell_counts = []
    q75_vals = []
    for s in series.slices:
        n = s.coords.shape[0]
        cell_counts.append(n)
        if n >= 30:
            h_i, cv_i = estimate_slice_spacing(s.coords, k_char=6, seed=cfg.random_seed)
            if np.isfinite(h_i):
                h_vals.append(h_i)
            if np.isfinite(cv_i):
                cv_vals.append(cv_i)
        if series.expr_scale_mode == "raw_counts" and s.total_counts is not None and n >= 5:
            tc_fin = s.total_counts[np.isfinite(s.total_counts)]
            if tc_fin.size >= 5:
                q75_vals.append(float(np.percentile(tc_fin, 75)))

    char_h = float(np.median(h_vals)) if h_vals else 1.0
    nn1_cv_med = float(np.median(cv_vals)) if cv_vals else 1.0
    is_lattice = bool(nn1_cv_med < cfg.lattice_nn1_cv_threshold)

    # 2. Effective label count (>=0.5% of total valid labeled cells and >=10 cells)
    label_counts: Dict[int, int] = {}
    total_labeled = 0
    for s in series.slices:
        if s.labels is None or s.labels.size == 0:
            continue
        valid_l = s.labels[s.labels >= 0]
        if valid_l.size == 0:
            continue
        uniq, cnts = np.unique(valid_l, return_counts=True)
        for u, c in zip(uniq, cnts):
            label_counts[int(u)] = label_counts.get(int(u), 0) + int(c)
            total_labeled += int(c)
    min_lbl_n = max(10, int(np.ceil(0.005 * total_labeled))) if total_labeled > 0 else 10
    n_labels_eff = int(sum(1 for c in label_counts.values() if c >= min_lbl_n))

    # 3. Raw alignment metrics
    med_iou, spread, _, _ = compute_alignment_metrics(
        coords_list,
        char_h=char_h,
        min_res=cfg.grid_min_res,
        max_res=cfg.grid_max_res,
    )
    is_aligned_raw = bool((med_iou >= cfg.align_iou_threshold) and (spread <= cfg.align_spread_threshold))

    # 4. z-spacing CV
    z = series.z_coords
    if len(z) >= 3:
        dz = np.diff(z)
        dz_pos = dz[dz > 1e-12]
        if len(dz_pos) >= 2:
            z_cv = float(np.std(dz_pos) / (np.mean(dz_pos) + 1e-12))
        else:
            z_cv = 0.0
    else:
        z_cv = 0.0

    # 5. Chip boundaries
    chips = [s.chip_id for s in series.slices]
    n_chips = len(set(chips))
    chip_boundaries = [i for i in range(S - 1) if chips[i] != chips[i + 1]]

    return SeriesProfile(
        series_id=series.series_id,
        n_slices=S,
        expr_scale_mode=series.expr_scale_mode,
        n_labels_eff=n_labels_eff,
        is_aligned_raw=is_aligned_raw,
        median_adj_iou_raw=float(med_iou),
        centroid_spread_raw=float(spread),
        is_lattice=is_lattice,
        nn1_cv_med=nn1_cv_med,
        z_spacing_cv=z_cv,
        n_chips=n_chips,
        chip_boundary_indices=chip_boundaries,
        median_cells=float(np.median(cell_counts)) if cell_counts else 0.0,
        median_q75_umi=float(np.median(q75_vals)) if q75_vals else 0.0,
        char_spacing_h=char_h,
    )
