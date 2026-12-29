"""Non-destructive AnnData and H5AD adapters for Spateo-Referee v2.1.

Converts an in-memory :class:`~anndata.AnnData` object or an ordered sequence
of H5AD files into :class:`SeriesData` without mutating the caller's object or
filtering any cells/spots.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import sparse

from .config import (
    RESIDUAL_NAMES,
    RefereeConfig,
    RefereeReport,
    SeriesProfile,
)
from .engine import RefereeEngine
from .head_stat import StatCalibrator
from .head_utility_ml import UtilityMLScorer
from .io_profile import (
    SeriesData,
    SliceData,
    compute_hvg_pseudobulk,
    detect_expr_scale_mode,
    select_raw_matrix,
)

_SLICE_KEY_CANDIDATES = (
    "slice_id",
    "slices",
    "slice",
    "sample_order",
    "section_id",
    "section",
    "library_id",
)
_Z_KEY_CANDIDATES = ("align_z", "z", "z_coord", "spatial_z")
_SPATIAL_KEY_CANDIDATES = (
    "raw_spatial",
    "aligned_spatial_3D",
    "3d_align_spatial",
    "spatial",
    "align_spatial",
    "spatial_3d",
    "tdr_spatial",
)
_CELLTYPE_KEY_CANDIDATES = (
    "celltype",
    "cell_type",
    "annotation",
    "anno",
    "Annotation_2_tissue",
    "lineage",
    "cluster",
)
_CHIP_KEY_CANDIDATES = ("chip", "chip_id", "slide", "batch", "sample")
_MISSING_LABEL_TOKENS = {"", "nan", "none", "null", "na", "n/a", "unknown", "unassigned"}


def _natural_sort_key(value: Any) -> Tuple[Any, ...]:
    parts = re.split(r"(\d+)", str(value))
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts)


def _first_obs_col(adata: Any, candidates: Sequence[str]) -> Optional[str]:
    obs_cols = set(adata.obs.columns)
    for col in candidates:
        if col in obs_cols:
            return col
    return None


def _row_sum_and_nnz(mat: Any) -> Tuple[np.ndarray, np.ndarray]:
    if sparse.issparse(mat):
        csr = mat.tocsr()
        totals = np.asarray(csr.sum(axis=1)).ravel().astype(np.float32)
        nnz = np.diff(csr.indptr).astype(np.int32)
        return totals, nnz
    arr = np.asarray(mat)
    totals = np.sum(arr, axis=1, dtype=np.float64).astype(np.float32)
    nnz = np.count_nonzero(arr, axis=1).astype(np.int32)
    return totals, nnz


def _choose_matrix_for_referee(adata: Any, layer: Optional[str]) -> Tuple[Any, str, str]:
    """Select expression matrix and scale mode without modifying adata."""
    representation = str(adata.uns.get("blind_input_contract", {}).get("expression_representation", ""))
    if "one-hot" in representation.lower() and (layer in (None, "auto", "X")):
        return None, "missing", "annotation_one_hot_skipped"

    if layer is not None and layer != "auto":
        if layer == "X":
            mat = adata.X
            src = "X"
        elif layer == "raw.X":
            if getattr(adata, "raw", None) is None or adata.raw.X is None:
                raise KeyError("Requested layer='raw.X' is unavailable on AnnData")
            mat = adata.raw.X
            src = "raw.X"
        elif layer in adata.layers:
            mat = adata.layers[layer]
            src = f"layers[{layer}]"
        else:
            raise KeyError(f"Requested layer={layer!r} not found in adata.layers")
        mode, _ = detect_expr_scale_mode(mat)
        return mat, mode, src

    mat, mode, src, _ = select_raw_matrix(adata)
    return mat, mode, src


def _infer_2d_and_z_from_coords(
    coords: np.ndarray,
    slice_labels: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Project 2D or 3D coordinates onto the slice plane using minimum intra-slice variance axis."""
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Spatial coordinates must have shape (N, >=2), got {arr.shape}")
    if arr.shape[1] == 2:
        return arr[:, :2].astype(np.float32), None

    # 3D coordinates: detect stacking axis automatically if slice labels exist
    if slice_labels is not None:
        uniq = pd.unique(slice_labels)
        if len(uniq) >= 2:
            axis_intra_std = []
            for ax in range(3):
                stds = []
                for u in uniq[: min(len(uniq), 30)]:
                    vals = arr[slice_labels == u, ax]
                    vals = vals[np.isfinite(vals)]
                    if vals.size >= 2:
                        stds.append(float(np.std(vals)))
                axis_intra_std.append(float(np.median(stds)) if stds else float("inf"))
            stack_ax = int(np.argmin(axis_intra_std))
            plane_axes = [ax for ax in range(3) if ax != stack_ax]
            return arr[:, plane_axes].astype(np.float32), arr[:, stack_ax].astype(np.float64)

    return arr[:, :2].astype(np.float32), arr[:, 2].astype(np.float64)


def _resolve_coordinates(
    adata: Any,
    spatial_key: Optional[str],
    x_key: Optional[str],
    y_key: Optional[str],
    slice_labels: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray], str]:
    if x_key and y_key:
        if x_key not in adata.obs or y_key not in adata.obs:
            raise KeyError(f"Requested coordinate columns {x_key!r}/{y_key!r} missing from adata.obs")
        xy = np.column_stack(
            [
                pd.to_numeric(adata.obs[x_key], errors="coerce").to_numpy(dtype=np.float32),
                pd.to_numeric(adata.obs[y_key], errors="coerce").to_numpy(dtype=np.float32),
            ]
        )
        return xy, None, f"obs:{x_key},{y_key}"

    if spatial_key and spatial_key != "auto":
        if spatial_key not in adata.obsm:
            raise KeyError(f"Requested spatial_key={spatial_key!r} missing from adata.obsm")
        xy, z_from_coords = _infer_2d_and_z_from_coords(adata.obsm[spatial_key], slice_labels)
        return xy, z_from_coords, f"obsm:{spatial_key}"

    for pair in (("align_x", "align_y"), ("spatial_X", "spatial_Y"), ("x", "y"), ("x_coord", "y_coord")):
        if pair[0] in adata.obs and pair[1] in adata.obs and "raw_spatial" not in adata.obsm:
            xy = np.column_stack(
                [
                    pd.to_numeric(adata.obs[pair[0]], errors="coerce").to_numpy(dtype=np.float32),
                    pd.to_numeric(adata.obs[pair[1]], errors="coerce").to_numpy(dtype=np.float32),
                ]
            )
            return xy, None, f"obs:{pair[0]},{pair[1]}"

    for key in _SPATIAL_KEY_CANDIDATES:
        if key in adata.obsm:
            arr = np.asarray(adata.obsm[key])
            if arr.ndim == 2 and arr.shape[1] >= 2:
                xy, z_from_coords = _infer_2d_and_z_from_coords(arr, slice_labels)
                return xy, z_from_coords, f"obsm:{key}"

    raise KeyError("Could not infer spatial coordinates. Pass spatial_key or x_key/y_key explicitly.")


def _resolve_slices_and_z(
    adata: Any,
    slice_key: Optional[str],
    spatial_key: Optional[str],
    order_key: Optional[str],
    default_name: str,
) -> Tuple[np.ndarray, Optional[np.ndarray], str]:
    key = slice_key
    if key is None or key == "auto":
        key = _first_obs_col(adata, _SLICE_KEY_CANDIDATES)

    z_vals: Optional[np.ndarray] = None
    if order_key:
        if order_key not in adata.obs:
            raise KeyError(f"Requested order_key={order_key!r} missing from adata.obs")
        z_vals = pd.to_numeric(adata.obs[order_key], errors="coerce").to_numpy(dtype=np.float64)
    else:
        z_col = _first_obs_col(adata, _Z_KEY_CANDIDATES)
        if z_col:
            z_vals = pd.to_numeric(adata.obs[z_col], errors="coerce").to_numpy(dtype=np.float64)

    if key:
        if key not in adata.obs:
            raise KeyError(f"Requested slice_key={key!r} missing from adata.obs")
        labels = np.asarray(adata.obs[key].astype(str))
        return labels, z_vals, f"obs:{key}"

    cand_keys: List[str] = []
    if spatial_key and spatial_key != "auto":
        cand_keys.append(spatial_key)
    cand_keys.extend(["spatial_3d", "spatial", "align_spatial", "tdr_spatial"])
    for ck in dict.fromkeys(cand_keys):
        if ck not in adata.obsm:
            continue
        arr = np.asarray(adata.obsm[ck])
        if arr.ndim == 2 and arr.shape[1] >= 3:
            z_col_arr = np.asarray(arr[:, 2], dtype=np.float64)
            uniq = np.unique(z_col_arr[np.isfinite(z_col_arr)])
            if 1 < uniq.size <= max(500, int(math.sqrt(max(adata.n_obs, 1))) * 4):
                mapping = {val: f"z{val:g}" for val in sorted(uniq)}
                labels = np.asarray([mapping.get(val, "zNA") for val in z_col_arr], dtype=str)
                return labels, (z_vals if z_vals is not None else z_col_arr), f"obsm:{ck}[:,2]"

    return np.repeat(default_name, adata.n_obs).astype(str), z_vals, "single_slice"


def adata_to_series_data(
    adata: Any,
    *,
    series_id: str = "in_memory_series",
    slice_key: Optional[str] = "auto",
    spatial_key: Optional[str] = "auto",
    x_key: Optional[str] = None,
    y_key: Optional[str] = None,
    order_key: Optional[str] = None,
    layer: Optional[str] = "auto",
    celltype_key: Optional[str] = "auto",
    chip_key: Optional[str] = "auto",
    group: str = "Unknown",
    tech: str = "spatial",
) -> SeriesData:
    """Convert an in-memory multi-slice AnnData into a Spateo-Referee :class:`SeriesData`.

    Strictly non-destructive: never filters observations or mutates ``adata``.
    """
    slice_labels, z_vals, slice_src = _resolve_slices_and_z(adata, slice_key, spatial_key, order_key, series_id)
    xy, z_from_coords, coord_src = _resolve_coordinates(adata, spatial_key, x_key, y_key, slice_labels)
    if z_vals is None and z_from_coords is not None:
        z_vals = z_from_coords

    mat, expr_mode, layer_src = _choose_matrix_for_referee(adata, layer)
    if mat is not None and expr_mode != "missing":
        totals_all, ngenes_all = _row_sum_and_nnz(mat)
    else:
        totals_all, ngenes_all = None, None

    # Resolve cell-type labels
    ct_col = celltype_key
    if ct_col is None or ct_col == "auto":
        ct_col = _first_obs_col(adata, _CELLTYPE_KEY_CANDIDATES)
    label_vocab: List[str] = []
    labels_int: Optional[np.ndarray] = None
    if ct_col and ct_col in adata.obs:
        raw_ct = adata.obs[ct_col].astype(str).to_numpy()
        valid_tokens = sorted({tok for tok in raw_ct if tok.strip().lower() not in _MISSING_LABEL_TOKENS})
        vocab_map = {tok: idx for idx, tok in enumerate(valid_tokens)}
        labels_int = np.array([vocab_map.get(tok, -1) for tok in raw_ct], dtype=np.int32)
        label_vocab = valid_tokens

    # Resolve chip/batch column
    ch_col = chip_key
    if ch_col is None or ch_col == "auto":
        ch_col = _first_obs_col(adata, _CHIP_KEY_CANDIDATES)
    chips_all = adata.obs[ch_col].astype(str).to_numpy() if (ch_col and ch_col in adata.obs) else None

    # Determine slice ordering: preserve ordered categorical if no explicit z/order_key
    uniq_slices = list(pd.unique(slice_labels))
    z_by_slice: Dict[str, float] = {}
    if z_vals is not None and np.isfinite(z_vals).any():
        for sid in uniq_slices:
            vals = z_vals[slice_labels == sid]
            vals = vals[np.isfinite(vals)]
            z_by_slice[sid] = float(np.median(vals)) if vals.size else float("inf")
        ordered_slices = sorted(uniq_slices, key=lambda s: (z_by_slice[s], _natural_sort_key(s)))
    elif (
        slice_src.startswith("obs:")
        and isinstance(adata.obs[slice_src.split(":", 1)[1]].dtype, pd.CategoricalDtype)
        and adata.obs[slice_src.split(":", 1)[1]].cat.ordered
    ):
        cats = [str(c) for c in adata.obs[slice_src.split(":", 1)[1]].cat.categories]
        present = set(uniq_slices)
        ordered_slices = [c for c in cats if c in present] + [s for s in uniq_slices if s not in set(cats)]
        z_by_slice = {s: float(idx) for idx, s in enumerate(ordered_slices)}
    else:
        ordered_slices = sorted(uniq_slices, key=_natural_sort_key)
        z_by_slice = {s: float(idx) for idx, s in enumerate(ordered_slices)}

    # Ensure strictly finite z values
    finite_zs = [v for v in z_by_slice.values() if np.isfinite(v)]
    fallback_z = max(finite_zs) + 1.0 if finite_zs else 0.0
    for idx, s in enumerate(ordered_slices):
        if not np.isfinite(z_by_slice.get(s, float("nan"))):
            z_by_slice[s] = fallback_z + float(idx)

    # Pseudobulk gene sums across slices
    codes = pd.Categorical(slice_labels, categories=ordered_slices, ordered=True).codes
    slice_gene_sums: List[np.ndarray] = []
    slice_counts: List[int] = []
    bulk_mat = None
    if mat is not None and expr_mode != "missing" and mat.shape[1] > 0:
        ind = sparse.csr_matrix(
            (np.ones(adata.n_obs, dtype=np.float32), (codes, np.arange(adata.n_obs))),
            shape=(len(ordered_slices), adata.n_obs),
        )
        bulk_mat = ind @ mat

    slices_out: List[SliceData] = []
    for pos, sid in enumerate(ordered_slices):
        idx = np.flatnonzero(codes == pos)
        c_xy = xy[idx].astype(np.float32)
        finite_xy = np.all(np.isfinite(c_xy), axis=1)
        if not np.all(finite_xy):
            idx = idx[finite_xy]
            c_xy = c_xy[finite_xy]

        tc_i = totals_all[idx].astype(np.float32) if (totals_all is not None and expr_mode == "raw_counts") else None
        ng_i = ngenes_all[idx].astype(np.int32) if ngenes_all is not None else None
        lbl_i = labels_int[idx].astype(np.int32) if labels_int is not None else None

        if chips_all is not None and idx.size > 0:
            vals, cnts = np.unique(chips_all[idx], return_counts=True)
            chip_id = str(vals[int(np.argmax(cnts))])
        else:
            chip_id = "chip0"

        slices_out.append(
            SliceData(
                name=str(sid),
                z=float(z_by_slice[sid]),
                coords=c_xy,
                total_counts=tc_i,
                n_genes=ng_i,
                labels=lbl_i,
                chip_id=chip_id,
            )
        )
        slice_counts.append(int(idx.size))
        if bulk_mat is not None:
            if sparse.issparse(bulk_mat):
                vec = np.asarray(bulk_mat.getrow(pos).toarray()).ravel().astype(np.float64)
            else:
                vec = np.asarray(bulk_mat[pos]).ravel().astype(np.float64)
            slice_gene_sums.append(vec)

    gene_names = list(adata.var_names.astype(str)) if getattr(adata, "var_names", None) is not None else None
    hvg_pb, hvg_names = compute_hvg_pseudobulk(slice_gene_sums, slice_counts, expr_mode, gene_names=gene_names)

    return SeriesData(
        series_id=series_id,
        group=group,
        tech=tech,
        expr_scale_mode=expr_mode,
        slices=slices_out,
        label_vocab=label_vocab,
        hvg_pseudobulk=hvg_pb,
        hvg_names=hvg_names,
        source_meta={
            "slice_source": slice_src,
            "coordinate_source": coord_src,
            "layer_source": layer_src,
            "celltype_key": ct_col,
            "chip_key": ch_col,
        },
    )


def h5ad_to_series_data(
    inputs: Union[str, Path, Sequence[Union[str, Path]]],
    *,
    series_id: Optional[str] = None,
    sort_inputs: bool = True,
    slice_key: Optional[str] = "auto",
    spatial_key: Optional[str] = "auto",
    x_key: Optional[str] = None,
    y_key: Optional[str] = None,
    order_key: Optional[str] = None,
    layer: Optional[str] = "auto",
    celltype_key: Optional[str] = "auto",
    chip_key: Optional[str] = "auto",
) -> SeriesData:
    """Load one multi-slice H5AD or a sequence of per-slice H5AD files into :class:`SeriesData`."""
    from anndata import read_h5ad

    raw_list = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
    paths = [Path(p).expanduser().resolve() for p in raw_list]
    if not paths:
        raise ValueError("At least one H5AD path is required")
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing H5AD input(s): {', '.join(missing)}")
    if sort_inputs and len(paths) > 1:
        paths = sorted(paths, key=lambda p: _natural_sort_key(p.name))

    sid_out = series_id or (paths[0].stem if len(paths) == 1 else paths[0].parent.name)
    if len(paths) == 1:
        adata = read_h5ad(paths[0])
        return adata_to_series_data(
            adata,
            series_id=sid_out,
            slice_key=slice_key,
            spatial_key=spatial_key,
            x_key=x_key,
            y_key=y_key,
            order_key=order_key,
            layer=layer,
            celltype_key=celltype_key,
            chip_key=chip_key,
        )

    # Multiple per-slice or multi-slice H5AD files: merge slice containers + intersect common genes
    per_file_series: List[Tuple[SeriesData, List[np.ndarray], List[str]]] = []
    all_vocab: set[str] = set()
    modes: List[str] = []
    common_genes: Optional[List[str]] = None

    for file_idx, path in enumerate(paths):
        ad_i = read_h5ad(path)
        s_i = adata_to_series_data(
            ad_i,
            series_id=path.stem,
            slice_key=slice_key,
            spatial_key=spatial_key,
            x_key=x_key,
            y_key=y_key,
            order_key=order_key,
            layer=layer,
            celltype_key=celltype_key,
            chip_key=chip_key,
        )
        # Disambiguate names if multiple slices inside one file
        if len(s_i.slices) > 1:
            for sl in s_i.slices:
                sl.name = f"{path.stem}::{sl.name}"
        elif len(s_i.slices) == 1:
            s_i.slices[0].name = path.stem
        # Preserve file order in z when individual files lack global z coordinates
        if s_i.source_meta.get("slice_source") == "single_slice" and len(s_i.slices) == 1:
            s_i.slices[0].z = float(file_idx)

        all_vocab.update(s_i.label_vocab)
        modes.append(s_i.expr_scale_mode)

        mat_i, mode_i, _ = _choose_matrix_for_referee(ad_i, layer)
        gene_names_i = list(ad_i.var_names.astype(str)) if (mat_i is not None and mode_i != "missing") else []
        gene_sums_i: List[np.ndarray] = []
        if mat_i is not None and mode_i != "missing" and mat_i.shape[1] > 0:
            if len(s_i.slices) == 1:
                v = np.asarray(mat_i.sum(axis=0)).ravel().astype(np.float64)
                gene_sums_i.append(v)
            else:
                slice_labels, _, _ = _resolve_slices_and_z(ad_i, slice_key, spatial_key, order_key, path.stem)
                for sl in s_i.slices:
                    raw_name = sl.name.split("::", 1)[-1]
                    mask = slice_labels == raw_name
                    v = (
                        np.asarray(mat_i[mask].sum(axis=0)).ravel().astype(np.float64)
                        if np.any(mask)
                        else np.zeros(mat_i.shape[1])
                    )
                    gene_sums_i.append(v)
            if common_genes is None:
                common_genes = list(gene_names_i)
            else:
                gset = set(gene_names_i)
                common_genes = [g for g in common_genes if g in gset]
        per_file_series.append((s_i, gene_sums_i, gene_names_i))

    # Unified expression scale mode across files
    if all(m == "raw_counts" for m in modes):
        expr_mode = "raw_counts"
    elif all(m == "missing" for m in modes):
        expr_mode = "missing"
    else:
        expr_mode = "log_norm"

    vocab_sorted = sorted(all_vocab)
    vocab_map = {tok: idx for idx, tok in enumerate(vocab_sorted)}

    merged_slices: List[SliceData] = []
    merged_gene_sums: List[np.ndarray] = []
    merged_counts: List[int] = []
    for s_i, gene_sums_i, gene_names_i in per_file_series:
        local_vocab = s_i.label_vocab
        g_idx = None
        if common_genes and gene_names_i:
            name_to_pos = {g: j for j, g in enumerate(gene_names_i)}
            g_idx = np.array([name_to_pos[g] for g in common_genes], dtype=np.int64)
        for k, sl in enumerate(s_i.slices):
            if sl.labels is not None and local_vocab:
                remapped = np.full_like(sl.labels, -1)
                for old_id, tok in enumerate(local_vocab):
                    remapped[sl.labels == old_id] = vocab_map[tok]
                sl.labels = remapped
            if expr_mode != "raw_counts":
                sl.total_counts = None
            merged_slices.append(sl)
            merged_counts.append(int(sl.coords.shape[0]))
            if g_idx is not None and k < len(gene_sums_i):
                merged_gene_sums.append(gene_sums_i[k][g_idx])

    hvg_pb, hvg_names = (
        compute_hvg_pseudobulk(merged_gene_sums, merged_counts, expr_mode, gene_names=common_genes)
        if (common_genes and len(merged_gene_sums) == len(merged_slices))
        else (None, [])
    )

    return SeriesData(
        series_id=sid_out,
        group="Unknown",
        tech="spatial",
        expr_scale_mode=expr_mode,
        slices=merged_slices,
        label_vocab=vocab_sorted,
        hvg_pseudobulk=hvg_pb,
        hvg_names=hvg_names,
        source_meta={"n_input_files": len(paths), "paths": [str(p) for p in paths]},
    )


def _verdict_to_recommendation(verdict: str) -> str:
    return {"Keep": "keep", "Flag": "review", "Exclude": "exclude"}.get(verdict, "review")


def _format_slice_reason(verdict_obj: Any) -> str:
    triggered = [
        f"{name}={verdict_obj.residual_vec[idx]:.2f}({verdict_obj.status_codes.get(name, '')})"
        for idx, name in enumerate(RESIDUAL_NAMES)
        if verdict_obj.status_codes.get(name) in ("FLAG", "EXCLUDE")
    ]
    parts: List[str] = []
    if triggered:
        parts.append("triggered: " + ", ".join(triggered))
    if verdict_obj.mask_frac > 0.0:
        parts.append(f"spatial_mask={verdict_obj.mask_frac * 100:.1f}%")
    if verdict_obj.reinsertion_advice is not None:
        adv = verdict_obj.reinsertion_advice
        slot_txt = f" -> slot {adv.suggested_slot}" if adv.suggested_slot is not None else ""
        parts.append(f"reinsertion={adv.classification}{slot_txt}")
    if verdict_obj.notes:
        parts.append("notes: " + ", ".join(verdict_obj.notes))
    if not parts:
        return "no corroborated 3D residual anomaly (Spateo-Referee v2.1)"
    return "; ".join(parts)


def report_to_dataframe(report: RefereeReport) -> pd.DataFrame:
    """Convert a :class:`RefereeReport` into a tidy per-slice pandas DataFrame."""
    rows: List[Dict[str, Any]] = []
    for sv in report.slice_verdicts:
        reins = sv.reinsertion_advice
        row: Dict[str, Any] = {
            "slice_index": int(sv.slice_idx),
            "slice_id": str(sv.slice_name),
            "verdict": str(sv.verdict),
            "recommendation": _verdict_to_recommendation(sv.verdict),
            "low_quality_flag": bool(sv.verdict == "Exclude"),
            "quality_anomaly_score": float(np.clip(sv.damage_score, 0.0, 1.0)),
            "damage_score": float(sv.damage_score),
            "primary_dimension": str(sv.primary_dimension),
            "mask_frac": float(sv.mask_frac),
            "n_masked_cells": int(len(sv.spatial_mask_indices)) if sv.spatial_mask_indices is not None else 0,
            "reinsertion_status": reins.classification if reins is not None else "",
            "suggested_slot": (
                int(reins.suggested_slot) if (reins is not None and reins.suggested_slot is not None) else -1
            ),
            "reinsertion_heal_ratio": float(reins.heal_ratio) if reins is not None else float("nan"),
            "reinsertion_energy_drop": float(reins.energy_drop_rel) if reins is not None else float("nan"),
            "effective_aligned": bool(report.effective_aligned),
            "chip_shift_detected": bool(report.chip_shift_detected),
            "notes": "; ".join(sv.notes),
            "reason": _format_slice_reason(sv),
        }
        for idx, name in enumerate(RESIDUAL_NAMES):
            row[name] = float(sv.residual_vec[idx])
            row[f"status_{name}"] = str(sv.status_codes.get(name, ""))
        rows.append(row)
    return pd.DataFrame(rows)


@dataclass
class RefereeSeriesResult:
    """Complete result bundle returned by :func:`run_slice_referee`."""

    metrics: pd.DataFrame
    report: RefereeReport
    profile: SeriesProfile
    provenance: Dict[str, Any]
    series: Optional[SeriesData] = None


def run_slice_referee(
    data: Union[Any, SeriesData, str, Path, Sequence[Union[str, Path]]],
    *,
    slice_key: Optional[str] = "auto",
    spatial_key: Optional[str] = "auto",
    x_key: Optional[str] = None,
    y_key: Optional[str] = None,
    order_key: Optional[str] = None,
    layer: Optional[str] = "auto",
    celltype_key: Optional[str] = "auto",
    chip_key: Optional[str] = "auto",
    sort_inputs: bool = True,
    series_id: Optional[str] = None,
    config: Optional[RefereeConfig] = None,
    calibrator: Optional[StatCalibrator] = None,
    ml_scorer: Optional[UtilityMLScorer] = None,
    inplace: bool = False,
) -> RefereeSeriesResult:
    """Run the main-line Spateo-Referee v2.1 3D serial-slice QC engine.

    Accepts an in-memory :class:`~anndata.AnnData`, a :class:`SeriesData`, a single
    multi-slice H5AD path, or a sequence of per-slice H5AD paths. Uses the bundled
    frozen v2.1 real-Spateo monotone logistic model (``decision_head="utility_ml"``)
    by default. Never removes observations or mutates coordinates.
    """
    adata_in = None
    if isinstance(data, SeriesData):
        series = data
    elif isinstance(data, (str, Path)) or (
        isinstance(data, Sequence)
        and not isinstance(data, (bytes, bytearray))
        and len(data) > 0
        and isinstance(data[0], (str, Path))
    ):
        series = h5ad_to_series_data(
            data,
            series_id=series_id,
            sort_inputs=sort_inputs,
            slice_key=slice_key,
            spatial_key=spatial_key,
            x_key=x_key,
            y_key=y_key,
            order_key=order_key,
            layer=layer,
            celltype_key=celltype_key,
            chip_key=chip_key,
        )
    else:
        adata_in = data
        series = adata_to_series_data(
            data,
            series_id=series_id or "in_memory_series",
            slice_key=slice_key,
            spatial_key=spatial_key,
            x_key=x_key,
            y_key=y_key,
            order_key=order_key,
            layer=layer,
            celltype_key=celltype_key,
            chip_key=chip_key,
        )

    engine = RefereeEngine(cfg=config or RefereeConfig(), calibrator=calibrator, ml_scorer=ml_scorer)
    report = engine.evaluate_series(series)
    df = report_to_dataframe(report)
    provenance = {
        "method": "Spateo-Referee v2.1 (unified 3D prediction residual field + real-Spateo monotone utility)",
        **report.provenance,
        "verdict_counts": report.verdict_counts(),
        "effective_aligned": report.effective_aligned,
        "chip_shift_detected": report.chip_shift_detected,
        "prealign": asdict(report.prealign_report),
    }

    if inplace and adata_in is not None:
        adata_in.uns["slice_quality_qc"] = {
            "provenance": json.loads(json.dumps(provenance, default=str)),
            "slice_calls": json.loads(
                df[
                    ["slice_id", "verdict", "recommendation", "quality_anomaly_score", "primary_dimension", "reason"]
                ].to_json(orient="records")
            ),
        }

    return RefereeSeriesResult(
        metrics=df,
        report=report,
        profile=report.profile,
        provenance=provenance,
        series=series,
    )


def _build_display_payload(
    result: RefereeSeriesResult,
    *,
    max_points_per_slice: int = 1200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build a bounded, JSON-serializable display payload for interactive HTML viewers."""
    rng = np.random.default_rng(seed)
    series = result.series
    verdicts = result.report.slice_verdicts
    records: List[Dict[str, Any]] = []
    point_samples: Dict[str, Dict[str, Any]] = {}

    for idx, sv in enumerate(verdicts):
        sl = series.slices[idx] if (series is not None and idx < len(series.slices)) else None
        n_cells = int(sl.coords.shape[0]) if sl is not None else 0
        q75_umi = (
            float(np.percentile(sl.total_counts, 75))
            if (sl is not None and sl.total_counts is not None and sl.total_counts.size > 0)
            else None
        )
        med_umi = (
            float(np.median(sl.total_counts))
            if (sl is not None and sl.total_counts is not None and sl.total_counts.size > 0)
            else None
        )
        z_val = float(sl.z) if sl is not None else float(idx)
        chip_id = str(sl.chip_id) if sl is not None else "chip0"

        reins = sv.reinsertion_advice
        rec: Dict[str, Any] = {
            "slice_idx": int(sv.slice_idx),
            "slice_id": str(sv.slice_name),
            "z": z_val,
            "chip_id": chip_id,
            "n_cells": n_cells,
            "q75_umi": q75_umi,
            "median_umi": med_umi,
            "verdict": str(sv.verdict),
            "recommendation": _verdict_to_recommendation(sv.verdict),
            "damage_score": float(sv.damage_score),
            "primary_dimension": str(sv.primary_dimension),
            "mask_frac": float(sv.mask_frac),
            "n_masked_cells": int(len(sv.spatial_mask_indices)) if sv.spatial_mask_indices else 0,
            "residuals": {name: float(sv.residual_vec[k]) for k, name in enumerate(RESIDUAL_NAMES)},
            "active_mask": {name: bool(sv.active_mask[k]) for k, name in enumerate(RESIDUAL_NAMES)},
            "status_codes": dict(sv.status_codes),
            "reinsertion": (
                {
                    "classification": reins.classification,
                    "suggested_slot": reins.suggested_slot,
                    "heal_ratio": float(reins.heal_ratio),
                    "energy_drop_rel": float(reins.energy_drop_rel),
                    "runner_up_gap": float(reins.runner_up_gap),
                }
                if reins is not None
                else None
            ),
            "notes": list(sv.notes),
            "reason": _format_slice_reason(sv),
        }
        records.append(rec)

        if sl is not None and n_cells > 0:
            coords = sl.coords.astype(np.float64)
            mask_set = set(sv.spatial_mask_indices or [])
            if n_cells > max_points_per_slice:
                # Always preserve a representative fraction of masked lesion cells when subsampling
                if mask_set:
                    masked_arr = np.array(sorted(mask_set), dtype=np.int64)
                    unmasked_arr = np.setdiff1d(np.arange(n_cells, dtype=np.int64), masked_arr, assume_unique=True)
                    n_m = min(len(masked_arr), max_points_per_slice // 2)
                    n_u = min(len(unmasked_arr), max_points_per_slice - n_m)
                    sel_m = rng.choice(masked_arr, size=n_m, replace=False) if n_m > 0 else np.empty(0, dtype=np.int64)
                    sel_u = (
                        rng.choice(unmasked_arr, size=n_u, replace=False) if n_u > 0 else np.empty(0, dtype=np.int64)
                    )
                    sel = np.sort(np.concatenate([sel_m, sel_u]))
                else:
                    sel = np.sort(rng.choice(n_cells, size=max_points_per_slice, replace=False))
            else:
                sel = np.arange(n_cells, dtype=np.int64)

            xs = [round(float(v), 3) for v in coords[sel, 0]]
            ys = [round(float(v), 3) for v in coords[sel, 1]]
            if sl.total_counts is not None:
                log_umi = [round(float(np.log1p(max(v, 0.0))), 3) for v in sl.total_counts[sel]]
            else:
                log_umi = None
            masked_flags = [1 if int(k) in mask_set else 0 for k in sel]
            point_samples[str(sv.slice_name)] = {
                "x": xs,
                "y": ys,
                "log_umi": log_umi,
                "masked": masked_flags,
                "n_total": n_cells,
                "n_sampled": int(len(sel)),
            }

    return {
        "schema_version": "referee_v21_display_1.0",
        "series_id": result.report.series_id,
        "provenance": result.provenance,
        "profile": asdict(result.profile),
        "prealign_report": asdict(result.report.prealign_report),
        "verdict_counts": result.report.verdict_counts(),
        "residual_names": list(RESIDUAL_NAMES),
        "records": records,
        "point_samples": point_samples,
    }


def write_referee_outputs(
    result: RefereeSeriesResult,
    output_dir: Union[str, Path],
    *,
    write_masks: bool = True,
    write_display_payload: bool = True,
    max_points_per_slice: int = 1200,
) -> Dict[str, str]:
    """Write Spateo-Referee v2.1 per-slice verdicts CSV, provenance JSON, masks, and display payload."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    verdicts_path = out / "referee_verdicts.csv"
    report_path = out / "referee_report.json"

    result.metrics.to_csv(verdicts_path, index=False)
    report_payload = {
        "series_id": result.report.series_id,
        "provenance": result.provenance,
        "profile": asdict(result.profile),
        "prealign_report": asdict(result.report.prealign_report),
        "verdict_counts": result.report.verdict_counts(),
        "keep_slices": result.metrics.loc[result.metrics["verdict"] == "Keep", "slice_id"].astype(str).tolist(),
        "flag_slices": result.metrics.loc[result.metrics["verdict"] == "Flag", "slice_id"].astype(str).tolist(),
        "exclude_slices": result.metrics.loc[result.metrics["verdict"] == "Exclude", "slice_id"].astype(str).tolist(),
    }
    report_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    outputs = {
        "verdicts": str(verdicts_path),
        "report": str(report_path),
    }
    if write_masks:
        masks_path = out / "referee_spatial_masks.json"
        masks_payload = {
            sv.slice_name: {
                "slice_idx": int(sv.slice_idx),
                "verdict": sv.verdict,
                "mask_frac": float(sv.mask_frac),
                "masked_cell_indices": sv.spatial_mask_indices or [],
            }
            for sv in result.report.slice_verdicts
            if sv.spatial_mask_indices
        }
        masks_path.write_text(json.dumps(masks_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        outputs["spatial_masks"] = str(masks_path)
    if write_display_payload:
        payload_path = out / "referee_display_payload.json"
        payload = _build_display_payload(result, max_points_per_slice=max_points_per_slice)
        payload_path.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
        outputs["display_payload"] = str(payload_path)
    return outputs
