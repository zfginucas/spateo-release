"""Stage 5: Post-QC O(S) leave-one-out ReinsertionAdvisor for C-Flag slices.

Distinguishes a high-quality misordered slice (LIKELY_MISORDERED, with suggested_slot j*)
from a foreign/contaminated slice (LIKELY_CONTAMINATED). Never mutates input order.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from .config import RefereeConfig, ReinsertionAdvice
from .residual_field import PrecomputedSlicePrimitives, _cos_distance, _js_distance


def build_bio_distance_matrix(prim: PrecomputedSlicePrimitives) -> Optional[np.ndarray]:
    """Compute symmetric (S, S) combined JS + HVG cosine biological distance matrix."""
    has_c1 = prim.label_props is not None
    has_c2 = prim.hvg_pb_norm is not None
    if (not has_c1) and (not has_c2):
        return None
    S = len(prim.n_cells)
    D = np.zeros((S, S), dtype=np.float64)
    for a in range(S):
        for b in range(a + 1, S):
            parts = []
            if has_c1:
                parts.append(_js_distance(prim.label_props[a], prim.label_props[b]))
            if has_c2:
                parts.append(_cos_distance(prim.hvg_pb_norm[a], prim.hvg_pb_norm[b]))
            d = float(np.mean(parts)) if parts else 0.0
            D[a, b] = d
            D[b, a] = d
    return D


def _path_energy(D: np.ndarray, order: List[int]) -> float:
    if len(order) < 2:
        return 0.0
    return float(sum(D[order[k], order[k + 1]] for k in range(len(order) - 1)))


def advise_reinsertion(
    slice_idx: int,
    pool_cont: List[int],
    D: Optional[np.ndarray],
    cfg: RefereeConfig,
) -> Optional[ReinsertionAdvice]:
    """Run O(S) leave-one-out reinsertion energy optimization for a C-Flag slice."""
    if D is None or len(pool_cont) < 4:
        return None

    # Build ordered sequence containing pool_cont (plus slice_idx in its original position)
    seq = sorted(set(pool_cont) | {slice_idx})
    if len(seq) < 4:
        return None
    pos = seq.index(slice_idx)
    e_orig = _path_energy(D, seq)

    # 1. Local healing ratio when slice_idx is removed
    if 0 < pos < len(seq) - 1:
        left_i, right_i = seq[pos - 1], seq[pos + 1]
        d_removed = D[slice_idx, left_i] + D[slice_idx, right_i]
        d_healed = D[left_i, right_i]
        heal_ratio = float(d_healed / (0.5 * d_removed + 1e-6))
    else:
        heal_ratio = 1.0

    # 2. Evaluate all O(S) reinsertion slots keeping the other S-1 slices in order
    base = [x for x in seq if x != slice_idx]
    slot_energies = []
    for ins_pos in range(len(base) + 1):
        cand = base[:ins_pos] + [slice_idx] + base[ins_pos:]
        if cand == seq:
            continue
        e_cand = _path_energy(D, cand)
        # Map insertion slot back to original series index anchor
        if ins_pos == 0:
            slot_anchor = base[0]
        elif ins_pos >= len(base):
            slot_anchor = base[-1]
        else:
            slot_anchor = base[ins_pos]
        slot_energies.append((e_cand, ins_pos, slot_anchor))

    if not slot_energies:
        return None
    slot_energies.sort(key=lambda t: t[0])
    best_e, best_ins_pos, best_anchor = slot_energies[0]
    second_e = slot_energies[1][0] if len(slot_energies) > 1 else best_e
    energy_drop_rel = float((e_orig - best_e) / (e_orig + 1e-6))

    # Compute local cost at the best insertion slot vs typical adjacent step
    adj_steps = [D[base[k], base[k + 1]] for k in range(len(base) - 1)]
    med_step = float(np.median(adj_steps)) if adj_steps else 0.0
    if best_ins_pos == 0:
        local_best_cost = D[slice_idx, base[0]]
    elif best_ins_pos >= len(base):
        local_best_cost = D[slice_idx, base[-1]]
    else:
        local_best_cost = 0.5 * (D[slice_idx, base[best_ins_pos - 1]] + D[slice_idx, base[best_ins_pos]])

    runner_up_gap = float((second_e - best_e) / (e_orig - best_e + 1e-6)) if e_orig > best_e else 0.0

    # Classify
    heals_well = heal_ratio <= cfg.reinsert_heal_ratio_max
    fits_new_slot = (energy_drop_rel >= cfg.reinsert_min_energy_drop) and (local_best_cost <= max(2.2 * med_step, 0.12))

    if fits_new_slot and (heals_well or pos in (0, len(seq) - 1)):
        classification = "LIKELY_MISORDERED"
        suggested_slot: Optional[int] = int(best_anchor)
    elif heals_well and local_best_cost > max(3.0 * med_step, 0.18):
        classification = "LIKELY_CONTAMINATED"
        suggested_slot = None
    else:
        classification = "AMBIGUOUS"
        suggested_slot = int(best_anchor) if energy_drop_rel > 0.08 else None

    return ReinsertionAdvice(
        slice_idx=slice_idx,
        classification=classification,
        suggested_slot=suggested_slot,
        heal_ratio=heal_ratio,
        energy_drop_rel=energy_drop_rel,
        runner_up_gap=runner_up_gap,
    )
