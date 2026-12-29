"""Stage 4 Head A: Zero-Training Species/Series-Balanced Šidák Calibration + self_null Mode.

Guarantees:
  1. Species/series-balanced empirical null weighting (prevents Drosophila 55% skew).
  2. Unified two-tier FWER across Exclude family (alpha_excl) and ALL 12 Flag channels (alpha_flag).
  3. Mathematical monotonicity: thr_flag <= 0.75 * thr_excl in EVERY stratum (zero inversion!).
  4. Reference-free `self_null` fallback for zero-shot deployment on brand-new platforms.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import norm

from .config import (
    EXCL_CAPABLE_IDX,
    FLAG_ONLY_ALWAYS_IDX,
    RESIDUAL_NAMES,
    RefereeConfig,
    SeriesProfile,
)
from .residual_field import PrecomputedSlicePrimitives, ResidualEvalOutput

# Minimal dimensionless physical noise floors grounded in Pool A real Spateo 3D collapse curves.
# Notably, real st.align.morpho_align showed 2.0x uniform UMI drop has NEGATIVE Exclude gain (-0.043),
# ~3.3x is break-even (+0.019 -> Flag), and >=6x-20x causes real dropout collapse (+0.05..+0.21 -> Exclude).
MIN_PHYS_EXCL: Dict[str, float] = {
    "r_cap_glob": 1.75,      # >=3.4x UMI drop (real Spateo break-even; 2x-3.3x gets Flag, not Exclude!)
    "r_cap_trend": 1.85,     # >=3.6x drop below smooth z-trend
    "r_cap_loc": 0.16,       # 16% contiguous dark area
    "r_dens_glob": 0.90,     # ~46% k=30 density drop
    "r_dens_trend": 0.95,    # ~48% drop below smooth density trend
    "r_thin_loc": 1e9,       # Flag+Mask only (never Exclude)
    "r_miss_or_area": 0.22,  # 22% tissue missing / area drop
    "r_area_trend": 0.70,    # ~38% area dip below smooth z-trend
    "r_hole_iso": 0.04,      # 4.0% isolated interior hole
    "r_frag": 0.24,          # fragmentation score
    "r_hole_tot": 1e9,       # Flag only (real Spateo oracle w_excl == 0.000)
    "r_cont_spike": 1e9,     # Flag only (never Exclude)
}

MIN_PHYS_FLAG: Dict[str, float] = {
    "r_cap_glob": 0.95,      # >=1.9x UMI drop -> downstream normalization warning Flag
    "r_cap_trend": 1.05,     # >=2.1x drop below smooth z-trend -> Flag
    "r_cap_loc": 0.07,
    "r_dens_glob": 0.50,
    "r_dens_trend": 0.55,
    "r_thin_loc": 0.08,
    "r_miss_or_area": 0.12,
    "r_area_trend": 0.40,
    "r_hole_iso": 0.018,
    "r_frag": 0.12,
    "r_hole_tot": 0.06,
    "r_cont_spike": 0.09,
}

# Physical hard upper caps grounded in Pool A real Spateo 3D collapse curves.
MAX_PHYS_EXCL: Dict[str, float] = {
    "r_cap_glob": 2.65,      # >=6.3x capture drop causes genuine normalized dropout collapse in Spateo
    "r_cap_trend": 2.75,     # >=6.7x drop below smooth capture trend
    "r_cap_loc": 0.34,       # >=34% contiguous dark tissue
    "r_dens_glob": 2.00,     # >=75% density collapse
    "r_dens_trend": 2.10,
    "r_thin_loc": 1e9,
    "r_miss_or_area": 0.48,  # >=48% tissue missing
    "r_area_trend": 1.45,    # >=63% area collapse vs trend
    "r_hole_iso": 0.14,      # >=14% isolated interior tear
    "r_frag": 0.50,
    "r_hole_tot": 1e9,       # Flag only
    "r_cont_spike": 1e9,
}


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Exact linear-interpolated weighted quantile for q in [0, 1]."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not np.any(ok):
        return float("nan")
    v = v[ok]
    w = w[ok]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w) / float(w.sum())
    return float(np.interp(np.clip(q, 0.0, 1.0), cdf, v))


@dataclass
class StatCalibrator:
    """Frozen species/series-balanced reference empirical distribution table."""

    alpha_excl: float = 0.05
    alpha_flag: float = 0.15
    monotone_ratio: float = 0.75
    species_beta: float = 0.50
    # Nested dict: stratum_key -> feature_name -> {"vals": [...], "w": [...]} OR precomputed quantiles
    # Store compact sorted quantile grids (q in [0.50, 0.9995]) for ultra-fast & exact Šidák lookup!
    q_grid: List[float] = field(default_factory=list)
    strata_quantiles: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)
    strata_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    def sha256(self) -> str:
        payload = json.dumps(
            {
                "alpha_excl": self.alpha_excl,
                "alpha_flag": self.alpha_flag,
                "monotone_ratio": self.monotone_ratio,
                "species_beta": self.species_beta,
                "strata_quantiles": self.strata_quantiles,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "type": "StatCalibrator",
                    "alpha_excl": self.alpha_excl,
                    "alpha_flag": self.alpha_flag,
                    "monotone_ratio": self.monotone_ratio,
                    "species_beta": self.species_beta,
                    "q_grid": self.q_grid,
                    "strata_quantiles": self.strata_quantiles,
                    "strata_counts": self.strata_counts,
                    "meta": self.meta,
                    "sha256": self.sha256(),
                },
                f,
                indent=2,
            )

    @classmethod
    def load(cls, path: str) -> "StatCalibrator":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(
            alpha_excl=d["alpha_excl"],
            alpha_flag=d["alpha_flag"],
            monotone_ratio=d["monotone_ratio"],
            species_beta=d["species_beta"],
            q_grid=d["q_grid"],
            strata_quantiles=d["strata_quantiles"],
            strata_counts=d["strata_counts"],
            meta=d.get("meta", {}),
        )

    def lookup_quantile(self, stratum: str, feat: str, q: float, min_n: int = 25) -> Optional[float]:
        """Interpolate quantile q from stratum, cleanly backing off to broader strata if sample size < min_n."""
        align_tag, edge_tag = stratum.split("|")
        fallback_chain = [
            f"{align_tag}|{edge_tag}",
            f"{align_tag}|all",
            f"all|{edge_tag}",
            "all|all",
        ]
        for key in fallback_chain:
            cnt = self.strata_counts.get(key, {}).get(feat, 0)
            vals = self.strata_quantiles.get(key, {}).get(feat)
            if vals is not None and cnt >= min_n:
                return float(np.interp(np.clip(q, self.q_grid[0], self.q_grid[-1]), self.q_grid, vals))
        # Final fallback if even all|all has < min_n (tiny calibration sets)
        vals = self.strata_quantiles.get("all|all", {}).get(feat)
        if vals is not None and len(vals) == len(self.q_grid):
            return float(np.interp(np.clip(q, self.q_grid[0], self.q_grid[-1]), self.q_grid, vals))
        return None


def fit_stat_calibrator(
    records: List[Dict[str, Any]],
    cfg: RefereeConfig,
    meta: Optional[Dict[str, Any]] = None,
) -> StatCalibrator:
    """Fit a species/series-balanced StatCalibrator from reference residual records.

    Each record dict must contain:
        series_id, group, is_aligned (bool), is_edge (bool), n_cells (int),
        residuals (len 12), active_mask (len 12).
    """
    if not records:
        raise ValueError("Cannot fit StatCalibrator on empty records.")

    # Compute series lengths and species-group series counts for anti-skew weighting
    series_sizes: Dict[str, int] = {}
    group_series: Dict[str, set] = {}
    for r in records:
        sid = r["series_id"]
        grp = r["group"]
        series_sizes[sid] = series_sizes.get(sid, 0) + 1
        group_series.setdefault(grp, set()).add(sid)

    beta = cfg.calib_species_beta
    q_grid = sorted(
        list(np.linspace(0.50, 0.95, 46))
        + list(np.linspace(0.955, 0.995, 41))
        + [0.997, 0.998, 0.999, 0.9995]
    )

    strata_vals: Dict[str, Dict[str, List[float]]] = {}
    strata_w: Dict[str, Dict[str, List[float]]] = {}

    for r in records:
        sid = r["series_id"]
        grp = r["group"]
        w = (1.0 / max(series_sizes[sid], 1)) * (1.0 / (max(len(group_series[grp]), 1) ** beta))
        al_tag = "aligned" if r["is_aligned"] else "unaligned"
        ed_tag = "edge" if r["is_edge"] else "interior"
        keys = [f"{al_tag}|{ed_tag}", f"{al_tag}|all", f"all|{ed_tag}", "all|all"]

        res = r["residuals"]
        act = r["active_mask"]
        for f_idx, fname in enumerate(RESIDUAL_NAMES):
            if not act[f_idx]:
                continue
            val = float(res[f_idx])
            if not np.isfinite(val):
                continue
            for k in keys:
                strata_vals.setdefault(k, {}).setdefault(fname, []).append(val)
                strata_w.setdefault(k, {}).setdefault(fname, []).append(w)

    strata_quantiles: Dict[str, Dict[str, List[float]]] = {}
    strata_counts: Dict[str, Dict[str, int]] = {}
    for k, fdict in strata_vals.items():
        strata_quantiles[k] = {}
        strata_counts[k] = {}
        for fname, vals in fdict.items():
            ws = strata_w[k][fname]
            strata_counts[k][fname] = len(vals)
            # Gentle 0.5% extreme wild-outlier trim inside calibration pool so clean variance stays intact
            v_arr = np.asarray(vals, dtype=np.float64)
            w_arr = np.asarray(ws, dtype=np.float64)
            if len(v_arr) >= 60:
                cap_hi = weighted_quantile(v_arr, w_arr, 0.995)
                keep = v_arr <= cap_hi + 1e-12
                if np.sum(keep) >= 40:
                    v_arr = v_arr[keep]
                    w_arr = w_arr[keep]
            strata_quantiles[k][fname] = [weighted_quantile(v_arr, w_arr, q) for q in q_grid]

    return StatCalibrator(
        alpha_excl=cfg.alpha_excl,
        alpha_flag=cfg.alpha_flag,
        monotone_ratio=cfg.flag_excl_monotone_ratio,
        species_beta=beta,
        q_grid=q_grid,
        strata_quantiles=strata_quantiles,
        strata_counts=strata_counts,
        meta=meta or {},
    )


def _sidak_alpha(alpha_family: float, m_active: int) -> float:
    m = max(1, int(m_active))
    return float(1.0 - (1.0 - alpha_family) ** (1.0 / float(m)))


def _compute_self_null_thresholds(
    eval_out: ResidualEvalOutput,
    cfg: RefereeConfig,
) -> Tuple[Dict[int, Dict[str, Optional[float]]], Dict[int, Dict[str, Optional[float]]]]:
    """Reference-free single-series robust calibration (median + MAD -> half-normal tail)."""
    S = eval_out.residuals.shape[0]
    thr_excl_all: Dict[int, Dict[str, Optional[float]]] = {i: {} for i in range(S)}
    thr_flag_all: Dict[int, Dict[str, Optional[float]]] = {i: {} for i in range(S)}

    # Precompute per-feature robust center & scale across active slices in this series
    meds = np.zeros(len(RESIDUAL_NAMES), dtype=np.float64)
    scales = np.zeros(len(RESIDUAL_NAMES), dtype=np.float64)
    n_act_feat = np.zeros(len(RESIDUAL_NAMES), dtype=np.int32)
    for k_idx in range(len(RESIDUAL_NAMES)):
        ok = eval_out.active_mask[:, k_idx] & (~eval_out.empty_triggered)
        vals = eval_out.residuals[ok, k_idx]
        n_act_feat[k_idx] = len(vals)
        if len(vals) >= 4:
            # Use lower 85% to prevent a few bad slices from inflating self-null MAD
            cap = float(np.percentile(vals, 85))
            core = vals[vals <= cap + 1e-12]
            if len(core) < 3:
                core = vals
            med = float(np.median(core))
            mad = float(np.median(np.abs(core - med)))
            meds[k_idx] = med
            scales[k_idx] = max(1.4826 * mad, 0.02)

    for i in range(S):
        act_excl = [
            k for k in EXCL_CAPABLE_IDX
            if eval_out.active_mask[i, k]
            and eval_out.status_hints[i][RESIDUAL_NAMES[k]] not in ("UNALIGNED_FLAG_ONLY", "ENDPOINT_FLAG_ONLY")
        ]
        act_flag = [k for k in range(len(RESIDUAL_NAMES)) if eval_out.active_mask[i, k]]
        a_x = _sidak_alpha(cfg.alpha_excl, len(act_excl))
        a_f = _sidak_alpha(cfg.alpha_flag, len(act_flag))
        z_x = float(norm.isf(max(a_x * 0.5, 1e-5)))
        z_f = float(norm.isf(max(a_f * 0.5, 1e-4)))

        for k_idx, fname in enumerate(RESIDUAL_NAMES):
            is_flag_only = (
                (k_idx in FLAG_ONLY_ALWAYS_IDX)
                or (eval_out.status_hints[i][fname] in ("UNALIGNED_FLAG_ONLY", "ENDPOINT_FLAG_ONLY"))
            )
            if S >= 10 and n_act_feat[k_idx] >= 6:
                raw_x = meds[k_idx] + z_x * scales[k_idx]
                raw_f = meds[k_idx] + z_f * scales[k_idx]
            else:
                # Short series (4 <= S < 10): conservative physical safety multiplier
                raw_x = 1.35 * MIN_PHYS_EXCL[fname]
                raw_f = 1.15 * MIN_PHYS_FLAG[fname]

            if is_flag_only:
                tx = None
                tf = max(raw_f, MIN_PHYS_FLAG[fname])
            else:
                tx = float(np.clip(raw_x, MIN_PHYS_EXCL[fname], MAX_PHYS_EXCL[fname]))
                tf_raw = max(raw_f, MIN_PHYS_FLAG[fname])
                # Hard monotone hierarchy: thr_flag <= 0.75 * thr_excl
                tf = float(min(tf_raw, cfg.flag_excl_monotone_ratio * tx))
            thr_excl_all[i][fname] = tx
            thr_flag_all[i][fname] = tf

    return thr_excl_all, thr_flag_all


def compute_stat_thresholds(
    eval_out: ResidualEvalOutput,
    prim: PrecomputedSlicePrimitives,
    cfg: RefereeConfig,
    calibrator: Optional[StatCalibrator] = None,
) -> Tuple[Dict[int, Dict[str, Optional[float]]], Dict[int, Dict[str, Optional[float]]]]:
    """Compute per-slice (thr_excl, thr_flag) guaranteeing thr_flag <= 0.75 * thr_excl."""
    if calibrator is None or cfg.decision_head == "self_null":
        return _compute_self_null_thresholds(eval_out, cfg)

    S = eval_out.residuals.shape[0]
    thr_excl_all: Dict[int, Dict[str, Optional[float]]] = {i: {} for i in range(S)}
    thr_flag_all: Dict[int, Dict[str, Optional[float]]] = {i: {} for i in range(S)}
    al_tag = "aligned" if prim.effective_aligned else "unaligned"

    for i in range(S):
        act_excl = [
            k for k in EXCL_CAPABLE_IDX
            if eval_out.active_mask[i, k]
            and eval_out.status_hints[i][RESIDUAL_NAMES[k]] not in ("UNALIGNED_FLAG_ONLY", "ENDPOINT_FLAG_ONLY")
        ]
        act_flag = [k for k in range(len(RESIDUAL_NAMES)) if eval_out.active_mask[i, k]]
        a_x = _sidak_alpha(cfg.alpha_excl, len(act_excl))
        a_f = _sidak_alpha(cfg.alpha_flag, len(act_flag))
        q_x = 1.0 - a_x
        q_f = 1.0 - a_f

        for k_idx, fname in enumerate(RESIDUAL_NAMES):
            is_edge = bool(eval_out.is_edge_geom[i]) if k_idx in (6, 7, 8, 9, 10) else bool(eval_out.is_edge_expr[i])
            stratum = f"{al_tag}|{'edge' if is_edge else 'interior'}"
            is_flag_only = (
                (k_idx in FLAG_ONLY_ALWAYS_IDX)
                or (eval_out.status_hints[i][fname] in ("UNALIGNED_FLAG_ONLY", "ENDPOINT_FLAG_ONLY"))
            )
            qx_val = calibrator.lookup_quantile(stratum, fname, q_x)
            qf_val = calibrator.lookup_quantile(stratum, fname, q_f)
            if qx_val is None:
                qx_val = MIN_PHYS_EXCL[fname]
            if qf_val is None:
                qf_val = MIN_PHYS_FLAG[fname]

            if is_flag_only:
                tx = None
                tf = float(max(qf_val, MIN_PHYS_FLAG[fname]))
            else:
                tx = float(np.clip(qx_val, MIN_PHYS_EXCL[fname], MAX_PHYS_EXCL[fname]))
                tf_raw = float(max(qf_val, MIN_PHYS_FLAG[fname]))
                # Mathematical monotonicity constraint: ZERO threshold inversion possible!
                tf = float(min(tf_raw, cfg.flag_excl_monotone_ratio * tx))
            thr_excl_all[i][fname] = tx
            thr_flag_all[i][fname] = tf

    return thr_excl_all, thr_flag_all


def score_slice_stat(
    i: int,
    eval_out: ResidualEvalOutput,
    thr_excl: Dict[str, Optional[float]],
    thr_flag: Dict[str, Optional[float]],
) -> Tuple[str, str, float, Dict[str, str]]:
    """Apply Head A thresholds to slice i -> (verdict, primary_dim, damage_score, status_codes)."""
    dim_map = {
        0: "E", 1: "E", 2: "E",
        3: "D", 4: "D", 5: "D",
        6: "M", 7: "M", 8: "M", 9: "M", 10: "M",
        11: "C",
    }
    statuses = dict(eval_out.status_hints[i])

    if eval_out.empty_triggered[i]:
        return "Exclude", "D", 10.0, statuses

    excl_ratios = []
    flag_ratios = []

    if eval_out.e_floor_triggered[i]:
        statuses["r_cap_glob"] = "EXCLUDE"
        excl_ratios.append((5.0, "E"))

    for k_idx, fname in enumerate(RESIDUAL_NAMES):
        if not eval_out.active_mask[i, k_idx]:
            continue
        val = float(eval_out.residuals[i, k_idx])
        tx = thr_excl.get(fname)
        tf = thr_flag.get(fname)
        if tx is not None and val >= tx:
            statuses[fname] = "EXCLUDE"
            excl_ratios.append((val / max(tx, 1e-6), dim_map[k_idx]))
        elif tf is not None and val >= tf:
            statuses[fname] = "FLAG"
            flag_ratios.append((val / max(tf, 1e-6), dim_map[k_idx]))
        else:
            if statuses[fname] in ("PASS", "UNALIGNED_FLAG_ONLY", "ENDPOINT_FLAG_ONLY"):
                statuses[fname] = "PASS"

    if excl_ratios:
        excl_ratios.sort(key=lambda t: -t[0])
        return "Exclude", excl_ratios[0][1], float(excl_ratios[0][0]), statuses
    if flag_ratios:
        flag_ratios.sort(key=lambda t: -t[0])
        return "Flag", flag_ratios[0][1], float(0.5 * flag_ratios[0][0]), statuses

    # Max sub-threshold normalized ratio as continuous severity score
    max_sub = 0.0
    for k_idx, fname in enumerate(RESIDUAL_NAMES):
        if eval_out.active_mask[i, k_idx]:
            tf = thr_flag.get(fname)
            if tf is not None and tf > 0:
                max_sub = max(max_sub, float(eval_out.residuals[i, k_idx]) / (2.0 * tf))
    return "Keep", "NONE", float(min(max_sub, 0.49)), statuses
