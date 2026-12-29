"""Unified RefereeEngine orchestrating Stages 0 through 5 with dual-pool iterative peeling."""

from __future__ import annotations

import os
import subprocess
import time
from typing import Any, Dict, List, Optional

import numpy as np

from . import __version__
from .coarse_qc import run_coarse_qc
from .config import (
    RESIDUAL_NAMES,
    RefereeConfig,
    RefereeReport,
    SliceVerdict,
    get_bundled_model_path,
)
from .head_stat import StatCalibrator, compute_stat_thresholds, score_slice_stat
from .head_utility_ml import UtilityMLScorer, score_series_utility_ml
from .io_profile import SeriesData, profile_series
from .reinsertion import advise_reinsertion, build_bio_distance_matrix
from .residual_field import (
    ResidualEvalOutput,
    evaluate_residuals,
    precompute_primitives,
)
from .rigid_prealign import run_rigid_prealign


def _git_provenance() -> Dict[str, Any]:
    """Read current Git SHA & clean state if inside a Git repo."""
    cur = os.path.dirname(os.path.abspath(__file__))
    repo_root = cur
    for _ in range(6):
        if os.path.exists(os.path.join(cur, ".git")):
            repo_root = cur
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    try:
        sha = subprocess.check_output(
            ["git", "-C", repo_root, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", repo_root, "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
        return {"git_sha": sha, "git_dirty": dirty}
    except Exception:
        return {"git_sha": "unknown", "git_dirty": None}


class RefereeEngine:
    """Spateo-Referee Route 2 + Route 3 unified 3D serial QC engine."""

    def __init__(
        self,
        cfg: Optional[RefereeConfig] = None,
        calibrator: Optional[StatCalibrator] = None,
        ml_scorer: Optional[UtilityMLScorer] = None,
    ) -> None:
        self.cfg = cfg or RefereeConfig()
        self.calibrator = calibrator
        self.ml_scorer = ml_scorer

        if self.cfg.decision_head == "stat_calib" and self.calibrator is None:
            p = self.cfg.calibrator_or_model_path or get_bundled_model_path("stat_calib")
            self.calibrator = StatCalibrator.load(p)
        elif self.cfg.decision_head == "utility_ml" and self.ml_scorer is None:
            p = self.cfg.calibrator_or_model_path or get_bundled_model_path("utility_ml")
            self.ml_scorer = UtilityMLScorer.load(p)

    def evaluate_series(self, series: SeriesData) -> RefereeReport:
        """Execute full Stage 0 -> 1 -> 2 -> 3 (Dual-Pool) -> 4 -> 5 QC pipeline."""
        t0 = time.time()
        cfg = self.cfg
        S = series.n_slices

        # Stage 0: Modality capability probe
        profile = profile_series(series, cfg)

        # Stage 1: Coordinate-invariant coarse pre-screen BEFORE alignment
        coarse = run_coarse_qc(series, profile, cfg)

        # Stage 2: Built-in pure rigid O(2) pre-alignment on surviving slices
        coords_used, prealign_rep = run_rigid_prealign(series, profile, coarse.surviving_indices, cfg)
        effective_aligned = bool(profile.is_aligned_raw or prealign_rep.accepted)

        # Stage 3 Precompute per-slice primitives once
        prim = precompute_primitives(series, coords_used, profile, effective_aligned, cfg)
        nonempty = [i for i in range(S) if prim.n_cells[i] >= cfg.empty_min_cells]
        min_pool = min(len(nonempty), max(cfg.min_pool_abs, int(np.ceil(cfg.min_pool_frac * max(S, 1)))))

        # ------------------------------------------------------------------
        # Stage 3A: Geometry Reference Pool (pool_geom) — Pass 1 -> Pass 2 atomic freeze!
        # NEVER excludes E-only dark slices so geometry neighbors stay intact.
        # ------------------------------------------------------------------
        pool_geom = list(nonempty)
        pool_expr_init = list(nonempty)
        eval_geom_frozen: Optional[ResidualEvalOutput] = None

        for g_pass in range(2):
            eval_g = evaluate_residuals(
                series,
                prim,
                profile,
                pool_geom=pool_geom,
                pool_expr=pool_expr_init,
                pool_cont=pool_geom,
                cfg=cfg,
                freeze_geom_from=None,
            )
            thr_x_g, thr_f_g = compute_stat_thresholds(eval_g, prim, cfg, calibrator=self.calibrator)
            geom_excl = set()
            for i in pool_geom:
                # Only severe density or morphology Exclude removes from pool_geom
                for k_idx in (3, 4, 6, 7, 8, 9, 10):
                    if not eval_g.active_mask[i, k_idx]:
                        continue
                    fname = RESIDUAL_NAMES[k_idx]
                    tx = thr_x_g[i].get(fname)
                    if tx is not None and eval_g.residuals[i, k_idx] >= tx:
                        geom_excl.add(i)
                        break
            eval_geom_frozen = eval_g
            if g_pass == 0 and geom_excl:
                cand_pool = [i for i in pool_geom if i not in geom_excl]
                if len(cand_pool) >= min_pool:
                    pool_geom = cand_pool
                else:
                    break
            else:
                break

        assert eval_geom_frozen is not None

        # ------------------------------------------------------------------
        # Stage 3B: Expression/Density Reference Pool (pool_expr) — up to 6 monotonic passes
        # Peels consecutive bad blocks outside-in + global Huber-LOESS trend dips.
        # ------------------------------------------------------------------
        pool_expr = list(nonempty)
        eval_final = eval_geom_frozen
        expr_passes_used = 0

        for e_pass in range(1, cfg.max_expr_passes + 1):
            expr_passes_used = e_pass
            pool_cont_cur = sorted(set(pool_expr) & set(pool_geom))
            eval_e = evaluate_residuals(
                series,
                prim,
                profile,
                pool_geom=pool_geom,
                pool_expr=pool_expr,
                pool_cont=pool_cont_cur,
                cfg=cfg,
                freeze_geom_from=eval_geom_frozen,
            )
            thr_x_e, thr_f_e = compute_stat_thresholds(eval_e, prim, cfg, calibrator=self.calibrator)
            expr_excl = set()
            for i in pool_expr:
                if eval_e.e_floor_triggered[i]:
                    expr_excl.add(i)
                    continue
                for k_idx in (0, 1, 2, 3, 4):
                    if not eval_e.active_mask[i, k_idx]:
                        continue
                    fname = RESIDUAL_NAMES[k_idx]
                    tx = thr_x_e[i].get(fname)
                    if tx is not None and eval_e.residuals[i, k_idx] >= tx:
                        expr_excl.add(i)
                        break

            eval_final = eval_e
            if not expr_excl:
                break
            cand_pool = [i for i in pool_expr if i not in expr_excl]
            if len(cand_pool) < min_pool or len(cand_pool) == len(pool_expr):
                break
            pool_expr = cand_pool

        # Final continuity evaluation strictly on pool_cont = pool_expr ∩ pool_geom
        pool_cont_final = sorted(set(pool_expr) & set(pool_geom))
        eval_final = evaluate_residuals(
            series,
            prim,
            profile,
            pool_geom=pool_geom,
            pool_expr=pool_expr,
            pool_cont=pool_cont_final,
            cfg=cfg,
            freeze_geom_from=eval_geom_frozen,
        )

        # ------------------------------------------------------------------
        # Stage 4: Decision Head (Head A stat_calib / self_null OR Head B utility_ml)
        # ------------------------------------------------------------------
        thr_x_fin, thr_f_fin = compute_stat_thresholds(eval_final, prim, cfg, calibrator=self.calibrator)

        if cfg.decision_head == "utility_ml" and self.ml_scorer is not None:
            scored = score_series_utility_ml(eval_final, prim, self.ml_scorer, thr_x_fin, thr_f_fin)
        else:
            scored = [score_slice_stat(i, eval_final, thr_x_fin[i], thr_f_fin[i]) for i in range(S)]

        # ------------------------------------------------------------------
        # Stage 5: SpatialMask synthesis & Post-QC ReinsertionAdvisor (for C-Flags)
        # ------------------------------------------------------------------
        need_reinsert = cfg.enable_reinsertion_advisor and any(
            (v == "Flag") and (st.get("r_cont_spike") == "FLAG") for v, _, _, st in scored
        )
        bio_D = build_bio_distance_matrix(prim) if need_reinsert else None

        slice_verdicts: List[SliceVerdict] = []
        for i in range(S):
            verdict, prim_dim, dmg, statuses = scored[i]
            n_c = int(prim.n_cells[i])

            # Merge cell-level spatial masks ONLY for triggered localized channels (E2/D2/M2)
            comb_mask = np.zeros(n_c, dtype=bool)
            if statuses.get("r_cap_loc") in ("FLAG", "EXCLUDE") and eval_final.mask_cap_cells[i] is not None:
                comb_mask |= eval_final.mask_cap_cells[i]
            if statuses.get("r_thin_loc") in ("FLAG", "EXCLUDE") and eval_final.mask_thin_cells[i] is not None:
                comb_mask |= eval_final.mask_thin_cells[i]
            if statuses.get("r_hole_iso") in ("FLAG", "EXCLUDE") and eval_final.mask_hole_cells[i] is not None:
                comb_mask |= eval_final.mask_hole_cells[i]

            mask_idx = np.where(comb_mask)[0].tolist() if np.any(comb_mask) else None
            mask_frac = float(len(mask_idx) / max(n_c, 1)) if mask_idx is not None else 0.0

            reins = None
            if need_reinsert and verdict == "Flag" and statuses.get("r_cont_spike") == "FLAG":
                reins = advise_reinsertion(i, pool_cont_final, bio_D, cfg)

            notes_i = list(eval_final.notes[i])
            if i in coarse.reasons:
                notes_i.extend(coarse.reasons[i])
            if eval_final.chip_shift_detected:
                notes_i.append("CROSS_CHIP_BATCH_SHIFT")
            if i in prealign_rep.recovered_isolated_slices:
                deg = prealign_rep.rotations_deg[i] if i < len(prealign_rep.rotations_deg) else 0.0
                notes_i.append(f"RIGID_ISOLATED_SLICE_RECOVERED(deg={deg:.1f})")

            slice_verdicts.append(
                SliceVerdict(
                    slice_idx=i,
                    slice_name=series.slices[i].name,
                    verdict=verdict,
                    primary_dimension=prim_dim,
                    residual_vec=[float(x) for x in eval_final.residuals[i]],
                    active_mask=[bool(x) for x in eval_final.active_mask[i]],
                    status_codes=statuses,
                    thr_flag=thr_f_fin[i],
                    thr_excl=thr_x_fin[i],
                    damage_score=float(dmg),
                    mask_frac=mask_frac,
                    spatial_mask_indices=mask_idx,
                    reinsertion_advice=reins,
                    notes=notes_i,
                )
            )

        prov = {
            "package_version": __version__,
            **_git_provenance(),
            "decision_head": cfg.decision_head,
            "config_sha256": cfg.sha256(),
            "calibrator_sha256": self.calibrator.sha256() if self.calibrator is not None else None,
            "ml_scorer_sha256": self.ml_scorer.sha256() if self.ml_scorer is not None else None,
            "input_sha256": series.content_sha256(),
            "runtime_sec": round(time.time() - t0, 4),
        }

        return RefereeReport(
            series_id=series.series_id,
            profile=profile,
            effective_aligned=effective_aligned,
            coarse_isolated_indices=coarse.isolated_indices,
            prealign_report=prealign_rep,
            pool_geom_final=pool_geom,
            pool_expr_final=pool_expr,
            pool_cont_final=pool_cont_final,
            expr_passes_used=expr_passes_used,
            chip_shift_detected=eval_final.chip_shift_detected,
            slice_verdicts=slice_verdicts,
            provenance=prov,
        )
