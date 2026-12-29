"""Configuration and typed report schemas for Spateo-Referee (Route 2 + Route 3)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_MODELS_DIR = Path(__file__).resolve().parent / "models"
BUNDLED_MODELS: Dict[str, str] = {
    "utility_ml": "head_b1_v21_spateo_logistic.json",
    "stat_calib": "head_a_v21_calibrator.json",
}


def get_bundled_model_path(head: str = "utility_ml") -> str:
    """Return the absolute path to a bundled frozen Spateo-Referee v2.1 model file."""
    if head not in BUNDLED_MODELS:
        raise ValueError(f"No bundled model for decision_head={head!r}. Expected one of {sorted(BUNDLED_MODELS)}.")
    path = _MODELS_DIR / BUNDLED_MODELS[head]
    if not path.exists():
        raise FileNotFoundError(f"Bundled Spateo-Referee v2.1 model missing: {path}")
    return str(path)


RESIDUAL_NAMES: Tuple[str, ...] = (
    "r_cap_glob",      # 0: cell-type adjusted global capture attenuation (local window)
    "r_cap_trend",     # 1: global capture dip below smooth z-trend
    "r_cap_loc",       # 2: localized low-capture connected area fraction (post ±5 shield)
    "r_dens_glob",     # 3: k=30 kernel density / count attenuation (local window)
    "r_dens_trend",    # 4: global density dip below smooth z-trend
    "r_thin_loc",      # 5: localized thinning connected area fraction (Flag+Mask only)
    "r_miss_or_area",  # 6: aligned intersection missing ratio / unaligned area drop
    "r_area_trend",    # 7: global area dip below smooth z-trend
    "r_hole_iso",      # 8: isolated interior hole ratio inside flanking solid intersection
    "r_frag",          # 9: connected-component fragmentation increase
    "r_hole_tot",      # 10: total interior hole area ratio increase
    "r_cont_spike",    # 11: locality-ratio-gated continuity spike max(d_js, d_cos)
)

# Indices that are eligible to trigger Exclude (r_thin_loc [5], r_hole_tot [10], and r_cont_spike [11]
# are Flag-only: real Spateo 3D oracle confirmed w_excl[r_hole_tot] == 0.000!).
EXCL_CAPABLE_IDX: Tuple[int, ...] = (0, 1, 2, 3, 4, 6, 7, 8, 9)
FLAG_ONLY_ALWAYS_IDX: Tuple[int, ...] = (5, 10, 11)


@dataclass(frozen=True)
class RefereeConfig:
    """Immutable configuration for Spateo-Referee v2.1 (Route 2 + Route 3)."""

    decision_head: str = "utility_ml"  # "utility_ml" (v2.1 default) | "stat_calib" | "self_null"
    calibrator_or_model_path: Optional[str] = None

    # Stage 0 / Geometry
    align_iou_threshold: float = 0.70
    align_spread_threshold: float = 2.0
    lattice_nn1_cv_threshold: float = 0.12
    grid_min_res: int = 48
    grid_max_res: int = 256
    density_k: int = 30
    density_subsample_max: int = 25000
    random_seed: int = 42

    # Stage 1 Coarse QC & Absolute Physical Floors
    empty_min_cells: int = 5
    small_slice_max_cells: int = 99
    e_floor_abs_q75: float = 50.0
    e_floor_rel_series_med: float = 0.20
    coarse_area_frac_floor: float = 0.20
    coarse_frag_drop_floor: float = 0.60
    coarse_cont_lr_floor: float = 5.0

    # Stage 2 Pure Rigid Pre-Alignment O(2)
    enable_rigid_prealign: bool = True
    prealign_max_landmarks: int = 1200
    prealign_use_fgw: bool = True
    prealign_allow_reflection: bool = True

    # Stage 3 Residual Fields & Consecutive-Bad-Slice Defense
    neighbor_window_radius: int = 3
    max_expr_passes: int = 6
    min_pool_frac: float = 0.40
    min_pool_abs: int = 3
    persist_shield_radius: int = 5
    persist_shield_min_frac: float = 0.50
    persist_shield_min_slices: int = 3
    continuity_lr_threshold: float = 3.0
    endpoint_severe_area_drop: float = 0.80
    trend_bandwidth_frac: float = 0.40
    trend_min_window: int = 11
    chip_step_min_frac: float = 0.30

    # Stage 4 Calibration & Decision
    alpha_excl: float = 0.05
    alpha_flag: float = 0.15
    flag_excl_monotone_ratio: float = 0.75
    calib_species_beta: float = 1.0  # 0.0=series_equal, 0.5=inv_sqrt_group, 1.0=group_equal (v2.1 default)

    # Stage 5 Post-QC Reinsertion Advisor
    enable_reinsertion_advisor: bool = True
    reinsert_heal_ratio_max: float = 0.55
    reinsert_min_energy_drop: float = 0.15

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass
class SeriesProfile:
    """Layer 0 eight-dimensional physical capability profile."""

    series_id: str
    n_slices: int
    expr_scale_mode: str  # "raw_counts" | "log_norm" | "missing"
    n_labels_eff: int
    is_aligned_raw: bool
    median_adj_iou_raw: float
    centroid_spread_raw: float
    is_lattice: bool
    nn1_cv_med: float
    z_spacing_cv: float
    n_chips: int
    chip_boundary_indices: List[int] = field(default_factory=list)
    median_cells: float = 0.0
    median_q75_umi: float = 0.0
    char_spacing_h: float = 1.0


@dataclass
class PrealignReport:
    """Result summary for Stage 2 pure rigid O(2) pre-alignment."""

    attempted: bool
    accepted: bool
    reason: str
    median_adj_iou_before: float
    median_adj_iou_after: float
    max_orthogonality_err: float = 0.0
    rotations_deg: List[float] = field(default_factory=list)
    reflections: List[bool] = field(default_factory=list)
    recovered_isolated_slices: List[int] = field(default_factory=list)
    advisory: str = ""


@dataclass
class ReinsertionAdvice:
    """Post-QC diagnostic card for C-Flag slices."""

    slice_idx: int
    classification: str  # "LIKELY_MISORDERED" | "LIKELY_CONTAMINATED" | "AMBIGUOUS"
    suggested_slot: Optional[int]
    heal_ratio: float
    energy_drop_rel: float
    runner_up_gap: float


@dataclass
class SliceVerdict:
    """Per-slice structured verdict, 12-dim residual vector, mask, and evidence."""

    slice_idx: int
    slice_name: str
    verdict: str  # "Keep" | "Flag" | "Exclude"
    primary_dimension: str  # "E" | "D" | "M" | "C" | "NONE"
    residual_vec: List[float]        # length 12, aligned with RESIDUAL_NAMES
    active_mask: List[bool]          # length 12
    status_codes: Dict[str, str]     # RESIDUAL_NAMES -> PASS/FLAG/EXCLUDE/INFO/SKIP_*/ENDPOINT_EXEMPT
    thr_flag: Dict[str, Optional[float]]
    thr_excl: Dict[str, Optional[float]]
    damage_score: float = 0.0        # unified continuous severity / predicted utility damage
    mask_frac: float = 0.0           # fraction of cells masked (Flag+Mask)
    spatial_mask_indices: Optional[List[int]] = None  # indices of masked cells if any
    reinsertion_advice: Optional[ReinsertionAdvice] = None
    notes: List[str] = field(default_factory=list)


@dataclass
class RefereeReport:
    """Immutable top-level output contract for RefereeEngine.evaluate_series()."""

    series_id: str
    profile: SeriesProfile
    effective_aligned: bool
    coarse_isolated_indices: List[int]
    prealign_report: PrealignReport
    pool_geom_final: List[int]
    pool_expr_final: List[int]
    pool_cont_final: List[int]
    expr_passes_used: int
    chip_shift_detected: bool
    slice_verdicts: List[SliceVerdict]
    provenance: Dict[str, Any] = field(default_factory=dict)

    def verdict_counts(self) -> Dict[str, int]:
        out = {"Keep": 0, "Flag": 0, "Exclude": 0}
        for v in self.slice_verdicts:
            out[v.verdict] = out.get(v.verdict, 0) + 1
        return out
