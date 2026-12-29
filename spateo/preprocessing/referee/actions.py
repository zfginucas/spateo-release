"""Downstream handoff utilities bridging Spateo-Referee v2.1 verdicts to Spateo 3D alignment.

Provides :func:`apply_referee_actions`, which translates read-only ``Keep`` / ``Flag`` /
``Exclude`` verdicts, cell-level ``SpatialMask`` indices, and Stage 5 ``ReinsertionAdvice``
into alignment-ready AnnData objects / per-slice lists for ``st.align.morpho_align`` while
enforcing an explicit short/sparse-stack safety guardrail.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .anndata_adapter import RefereeSeriesResult, _resolve_slices_and_z


@dataclass
class AppliedActionsResult:
    """Structured output returned by :func:`apply_referee_actions`."""

    adata: Any
    slices: List[Any]
    kept_slices: List[str]
    excluded_slices: List[str]
    masked_slices: List[str]
    reordered_slices: List[str]
    short_sparse_protected_slices: List[str]
    applied_order: List[str]
    summary: Dict[str, Any] = field(default_factory=dict)


def _is_catastrophic_exclude(verdict_obj: Any) -> bool:
    """Return True only for hard physical collapses that must always be excluded."""
    if verdict_obj.status_codes.get("r_cap_glob") == "SKIP_EMPTY":
        return True
    for note in verdict_obj.notes:
        if any(tok in note for tok in ("EMPTY_SLICE", "E_FLOOR", "COARSE_EMPTY")):
            return True
    return False


def apply_referee_actions(
    adata: Any,
    result: RefereeSeriesResult,
    *,
    slice_key: Optional[str] = "auto",
    spatial_key: Optional[str] = "auto",
    order_key: Optional[str] = None,
    exclude_slices: Optional[Sequence[str]] = None,
    protect_short_sparse: bool = True,
    min_keep_slices: int = 8,
    max_exclude_frac: float = 0.25,
    mask_mode: str = "obs_flag",
    apply_reordering: bool = False,
    split_slices: bool = True,
    copy: bool = True,
) -> AppliedActionsResult:
    """Apply Spateo-Referee v2.1 actions to prepare slices for downstream Spateo 3D alignment.

    Parameters
    ----------
    adata
        Multi-slice :class:`~anndata.AnnData` evaluated by :func:`run_slice_referee`.
    result
        :class:`RefereeSeriesResult` returned by :func:`run_slice_referee`.
    slice_key, spatial_key, order_key
        Keys used to map observations in ``adata`` back to ``result`` slice names.
    exclude_slices
        Optional explicit override list of slice IDs to exclude (e.g., after human review
        in the interactive HTML viewer). When ``None``, uses Referee v2.1 ``Exclude`` verdicts.
    protect_short_sparse
        When ``True`` (default), prevents excessive slice deletion on short or unaligned/sparse
        stacks (empirically motivated by sparse stacks such as ``zf__zf18`` where dropping >25%
        of slices widens physical z-gaps and degrades ``morpho_align``). Non-catastrophic
        ``Exclude`` slices exceeding the budget are safely downgraded to ``Flag`` / mask mode.
    min_keep_slices
        Minimum number of slices to preserve when ``protect_short_sparse=True`` (capped at the
        total number of non-catastrophic slices).
    max_exclude_frac
        Maximum fraction of slices excluded on short/unaligned stacks when
        ``protect_short_sparse=True``.
    mask_mode
        How to handle cell-level ``SpatialMask`` lesions on retained ``Flag`` slices:
        ``"obs_flag"`` (default, non-destructive: records boolean ``adata.obs['referee_masked']``),
        ``"drop"`` (removes masked lesion cells), or ``"none"`` (no mask action).
    apply_reordering
        When ``True``, moves ``LIKELY_MISORDERED`` slices with a valid ``suggested_slot`` to
        their recommended z-slot in ``applied_order`` and ``slices``. Defaults to ``False``
        (conservative; records suggestions in ``summary`` without silently reordering).
    split_slices
        When ``True`` (default), populates ``slices`` with an ordered ``List[AnnData]`` ready
        to pass directly to ``spateo.align.morpho_align(models=applied.slices, ...)``.
    copy
        When ``True`` (default), never mutates the caller's ``adata``.

    Returns
    -------
    AppliedActionsResult
        Filtered/annotated AnnData, alignment-ready per-slice list, and audit summary.
    """
    if mask_mode not in {"obs_flag", "drop", "none"}:
        raise ValueError(f"mask_mode must be 'obs_flag', 'drop', or 'none'; got {mask_mode!r}")

    report = result.report
    verdicts = report.slice_verdicts
    verdict_by_name = {sv.slice_name: sv for sv in verdicts}
    orig_order = [sv.slice_name for sv in verdicts]
    n_total = len(orig_order)

    # 1. Resolve candidate exclusions
    if exclude_slices is not None:
        excl_set = {str(s) for s in exclude_slices}
        protected_list: List[str] = []
    else:
        raw_excl = [sv for sv in verdicts if sv.verdict == "Exclude"]
        excl_set = {sv.slice_name for sv in raw_excl}
        protected_list = []

        # Short / sparse / unaligned safety guard (prevents z-gap blowup on sparse stacks)
        is_short_or_sparse = (n_total <= 16) or (not report.effective_aligned)
        if protect_short_sparse and is_short_or_sparse and excl_set:
            hard_excl = {sv.slice_name for sv in raw_excl if _is_catastrophic_exclude(sv)}
            soft_excl = [sv for sv in raw_excl if sv.slice_name not in hard_excl]

            max_by_frac = max(0, int(np.floor(max_exclude_frac * n_total)))
            max_by_keep = max(0, n_total - min(min_keep_slices, n_total))
            allowed_total = max(len(hard_excl), min(max_by_frac, max_by_keep))

            if len(excl_set) > allowed_total:
                # Keep highest-damage exclusions up to budget; downgrade milder ones to Flag+Mask
                soft_sorted = sorted(soft_excl, key=lambda sv: sv.damage_score, reverse=True)
                soft_budget = max(0, allowed_total - len(hard_excl))
                keep_excl = hard_excl | {sv.slice_name for sv in soft_sorted[:soft_budget]}
                protected_list = [sv.slice_name for sv in soft_sorted[soft_budget:]]
                excl_set = keep_excl

    # 2. Compute retained order and optional Stage 5 ReinsertionAdvisor reordering
    retained_order = [sid for sid in orig_order if sid not in excl_set]
    reordered_slices: List[str] = []
    reordering_suggestions: List[Dict[str, Any]] = []

    for sv in verdicts:
        if sv.slice_name in excl_set or sv.reinsertion_advice is None:
            continue
        adv = sv.reinsertion_advice
        if adv.classification == "LIKELY_MISORDERED" and adv.suggested_slot is not None:
            reordering_suggestions.append(
                {
                    "slice_id": sv.slice_name,
                    "original_idx": int(sv.slice_idx),
                    "suggested_slot": int(adv.suggested_slot),
                    "heal_ratio": float(adv.heal_ratio),
                    "energy_drop_rel": float(adv.energy_drop_rel),
                }
            )

    applied_order = list(retained_order)
    if apply_reordering and reordering_suggestions:
        for item in reordering_suggestions:
            sid = item["slice_id"]
            if sid not in applied_order:
                continue
            applied_order.remove(sid)
            target_idx = int(np.clip(item["suggested_slot"], 0, len(applied_order)))
            applied_order.insert(target_idx, sid)
            reordered_slices.append(sid)

    # 3. Map observations in adata to slice names without mutating input
    slice_labels, _, _ = _resolve_slices_and_z(adata, slice_key, spatial_key, order_key, report.series_id)
    work = adata.copy() if copy else adata

    n_obs = work.n_obs
    obs_verdict = np.array(
        [
            (
                "Flag(Protected)"
                if sid in protected_list
                else (verdict_by_name[sid].verdict if sid in verdict_by_name else "Keep")
            )
            for sid in slice_labels
        ],
        dtype=object,
    )
    obs_masked = np.zeros(n_obs, dtype=bool)
    masked_slices: List[str] = []

    # Map per-slice local cell indices from SpatialMask back onto global obs indices
    for sid in applied_order:
        sv = verdict_by_name.get(sid)
        if sv is None or not sv.spatial_mask_indices:
            continue
        local_positions = np.flatnonzero(slice_labels == sid)
        if local_positions.size == 0:
            continue
        valid_local = [idx for idx in sv.spatial_mask_indices if 0 <= idx < local_positions.size]
        if valid_local:
            obs_masked[local_positions[valid_local]] = True
            masked_slices.append(sid)

    keep_obs = np.isin(slice_labels, applied_order)
    if mask_mode == "drop":
        keep_obs &= ~obs_masked

    if mask_mode in {"obs_flag", "drop"}:
        work.obs["referee_verdict"] = pd.Categorical(obs_verdict)
        work.obs["referee_masked"] = obs_masked

    filtered = work[keep_obs].copy()
    filtered_labels = slice_labels[keep_obs]

    # Build ordered List[AnnData] directly ready for st.align.morpho_align(models=slices)
    slices_list: List[Any] = []
    if split_slices:
        for sid in applied_order:
            sub_mask = filtered_labels == sid
            if np.any(sub_mask):
                slices_list.append(filtered[sub_mask].copy())

    excluded_ordered = [sid for sid in orig_order if sid in excl_set]
    summary = {
        "series_id": report.series_id,
        "n_slices_input": n_total,
        "n_slices_kept": len(applied_order),
        "n_slices_excluded": len(excluded_ordered),
        "n_cells_input": int(n_obs),
        "n_cells_output": int(filtered.n_obs),
        "n_cells_masked": int(np.sum(obs_masked & np.isin(slice_labels, applied_order))),
        "mask_mode": mask_mode,
        "protect_short_sparse": bool(protect_short_sparse),
        "short_sparse_protected_slices": protected_list,
        "apply_reordering": bool(apply_reordering),
        "reordered_slices": reordered_slices,
        "reordering_suggestions": reordering_suggestions,
        "excluded_slices": excluded_ordered,
        "applied_order": applied_order,
        "referee_provenance": report.provenance,
    }
    filtered.uns["spateo_referee_actions"] = json.loads(json.dumps(summary, default=str))

    return AppliedActionsResult(
        adata=filtered,
        slices=slices_list,
        kept_slices=list(applied_order),
        excluded_slices=excluded_ordered,
        masked_slices=masked_slices,
        reordered_slices=reordered_slices,
        short_sparse_protected_slices=protected_list,
        applied_order=applied_order,
        summary=summary,
    )
