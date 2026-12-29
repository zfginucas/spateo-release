"""Stage 4 Head B (Route 3 Challenger): Downstream 3D Reconstruction Utility Monotone ML Scorer.

Design guards (NO black-box deep learning!):
  1. Consumes ONLY the 12 dimensionless physical residual scalars r_i (+ 3 dimensionless context flags).
     Never sees raw pixels, raw coordinates, or gene names -> zero synthetic texture shortcuts.
  2. Strict non-negative monotonicity constraints (monotone_constraints = +1 on every defect scalar):
     physically impossible for a worse defect to receive a lower predicted damage score!
  3. Two transparent low-capacity candidates evaluated via Pool A Leave-One-Species-Out CV:
       - `monotone_logistic`: bounded L-BFGS non-negative linear/log1p model (16 explicit weights!)
       - `monotone_hgb`: shallow HistGradientBoostingClassifier (max_depth<=3, monotonic_cst=+1)
  4. Hard safety rails preserved: empty (<5) and E_floor always Exclude; C-only spikes capped at Flag.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier

from .config import RESIDUAL_NAMES
from .residual_field import PrecomputedSlicePrimitives, ResidualEvalOutput


def build_feature_matrix(
    residuals: np.ndarray,
    active_mask: np.ndarray,
    is_aligned: np.ndarray,
    is_edge: np.ndarray,
    is_small: np.ndarray,
    status_hints: Optional[List[Dict[str, str]]] = None,
    feature_transform: str = "raw_clip",
) -> np.ndarray:
    """Build (N, 15) dimensionless feature matrix + 3 binary context flags.

    v2.1 upgrades:
      1. `feature_transform="raw_clip"` avoids double-logging features that are already in
         log2 units (r_cap_glob, r_cap_trend, r_dens_glob, r_dens_trend, r_area_trend),
         preserving a crisp 4.3:1 dynamic range between 20x UMI collapse and 2x dimming!
         (Old v2.0 models using "log1p" remain 100% supported.)
      2. Physically exact intra-pair active-channel fallback (100% strictly monotone!) for
         short stacks (`SKIP_SHORT_SERIES`), never imputing `ENDPOINT_EXEMPT`.
    """
    r_clean = np.where(active_mask & np.isfinite(residuals), np.maximum(residuals, 0.0), 0.0).copy()
    n = r_clean.shape[0]
    for i in range(n):
        h_i = status_hints[i] if (status_hints is not None and i < len(status_hints)) else {}
        if (not active_mask[i, 1]) and active_mask[i, 0] and h_i.get("r_cap_trend") != "ENDPOINT_EXEMPT":
            r_clean[i, 1] = r_clean[i, 0]
        if (not active_mask[i, 4]) and active_mask[i, 3] and h_i.get("r_dens_trend") != "ENDPOINT_EXEMPT":
            r_clean[i, 4] = r_clean[i, 3]
        if (
            (not active_mask[i, 7])
            and active_mask[i, 6]
            and h_i.get("r_area_trend") != "ENDPOINT_EXEMPT"
            and h_i.get("r_miss_or_area") != "ENDPOINT_FLAG_ONLY"
        ):
            d = float(np.clip(r_clean[i, 6], 0.0, 0.95))
            r_clean[i, 7] = float(-np.log2(max(1.0 - d, 0.05)))

    if feature_transform == "log1p":
        r_feat = np.log1p(r_clean)
    else:
        # Native dimensionless scale clipped at 6.0 (strictly monotone, no double-log compression)
        r_feat = np.clip(r_clean, 0.0, 6.0)

    ctx = np.column_stack(
        [
            is_aligned.astype(np.float64),
            is_edge.astype(np.float64),
            is_small.astype(np.float64),
        ]
    )
    return np.hstack([r_feat, ctx])


def _fit_monotone_logistic(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
    l2_reg: float = 1.0,
    nonneg_indices: Tuple[int, ...] = tuple(range(12)),
) -> Tuple[np.ndarray, float]:
    """Fit L2-regularized logistic regression with strict w_j >= 0 monotonicity on nonneg_indices."""
    n, d = X.shape
    w_s = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    w_s = w_s / max(float(w_s.mean()), 1e-12)
    y_f = np.asarray(y, dtype=np.float64)

    def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        z = np.clip(X @ w + b, -30.0, 30.0)
        p = expit(z)
        # Weighted binary cross-entropy + L2
        eps = 1e-9
        bce = -np.mean(w_s * (y_f * np.log(p + eps) + (1.0 - y_f) * np.log(1.0 - p + eps)))
        reg = 0.5 * l2_reg * float(np.sum(w * w)) / max(n, 1)
        diff = w_s * (p - y_f) / max(n, 1)
        grad_w = X.T @ diff + (l2_reg / max(n, 1)) * w
        grad_b = float(np.sum(diff))
        return float(bce + reg), np.concatenate([grad_w, [grad_b]])

    bounds = [(0.0, None) if j in nonneg_indices else (-0.75, 0.75) for j in range(d)] + [(None, None)]
    x0 = np.zeros(d + 1, dtype=np.float64)
    x0[d] = -2.0
    res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
    w_opt = res.x[:d]
    # Enforce exact non-negativity against numerical -1e-16
    for j in nonneg_indices:
        if w_opt[j] < 0.0:
            w_opt[j] = 0.0
    return w_opt, float(res.x[d])


@dataclass
class UtilityMLScorer:
    """Frozen Route 3 monotone tabular ML decision head (Exclude & Flag utility probabilities)."""

    model_type: str = "monotone_logistic"  # "monotone_logistic" | "monotone_hgb"
    feature_transform: str = "raw_clip"  # "raw_clip" (v2.1) | "log1p" (v2.0 legacy)
    thr_excl_prob: float = 0.50
    thr_flag_prob: float = 0.30
    # For monotone_logistic
    w_excl: Optional[List[float]] = None
    b_excl: float = -3.0
    w_flag: Optional[List[float]] = None
    b_flag: float = -2.0
    # For monotone_hgb (pickled sklearn estimators)
    hgb_excl: Any = None
    hgb_flag: Any = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def predict_probs(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (p_excl, p_flag) guaranteed p_flag >= p_excl and monotone in X[:, 0..11]."""
        # Mask out Flag-only channels (col 5 thinning, col 10 r_hole_tot, col 11 C-spike) when scoring Exclude
        X_excl = X.copy()
        X_excl[:, 5] = 0.0
        X_excl[:, 10] = 0.0
        X_excl[:, 11] = 0.0

        if self.model_type == "monotone_logistic":
            assert self.w_excl is not None and self.w_flag is not None
            we = np.asarray(self.w_excl, dtype=np.float64)
            wf = np.asarray(self.w_flag, dtype=np.float64)
            p_excl = expit(np.clip(X_excl @ we + self.b_excl, -30.0, 30.0))
            p_flag = expit(np.clip(X @ wf + self.b_flag, -30.0, 30.0))
        elif self.model_type == "monotone_hgb":
            p_excl = self.hgb_excl.predict_proba(X_excl)[:, 1]
            p_flag = self.hgb_flag.predict_proba(X)[:, 1]
        else:
            raise ValueError(f"Unknown model_type={self.model_type}")

        # Guarantee flag probability >= excl probability everywhere
        p_flag = np.maximum(p_flag, p_excl)
        return p_excl, p_flag

    def verify_monotonicity(self, n_probes: int = 200, seed: int = 42) -> bool:
        """Hard unit-check: increasing any single residual scalar MUST NOT decrease p_excl or p_flag."""
        rng = np.random.default_rng(seed)
        X0 = np.zeros((n_probes, 15), dtype=np.float64)
        X0[:, :12] = rng.uniform(0.0, 1.5, size=(n_probes, 12))
        X0[:, 12:15] = rng.integers(0, 2, size=(n_probes, 3))
        pe0, pf0 = self.predict_probs(X0)
        for j in range(12):
            X1 = X0.copy()
            X1[:, j] += rng.uniform(0.05, 0.8, size=n_probes)
            pe1, pf1 = self.predict_probs(X1)
            if np.any(pe1 < pe0 - 1e-9) or np.any(pf1 < pf0 - 1e-9):
                return False
        return True

    def sha256(self) -> str:
        raw = pickle.dumps(
            (
                self.model_type,
                self.thr_excl_prob,
                self.thr_flag_prob,
                self.w_excl,
                self.b_excl,
                self.w_flag,
                self.b_flag,
            )
        )
        return hashlib.sha256(raw).hexdigest()

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if self.model_type == "monotone_logistic" and path.endswith(".json"):
            with open(path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "type": "UtilityMLScorer",
                        "model_type": self.model_type,
                        "feature_transform": self.feature_transform,
                        "thr_excl_prob": self.thr_excl_prob,
                        "thr_flag_prob": self.thr_flag_prob,
                        "feature_names": list(RESIDUAL_NAMES) + ["is_aligned", "is_edge", "is_small"],
                        "w_excl": self.w_excl,
                        "b_excl": self.b_excl,
                        "w_flag": self.w_flag,
                        "b_flag": self.b_flag,
                        "meta": self.meta,
                        "sha256": self.sha256(),
                    },
                    f,
                    indent=2,
                )
        else:
            with open(path, "wb") as f:
                pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "UtilityMLScorer":
        if path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
            return cls(
                model_type=d["model_type"],
                feature_transform=d.get("feature_transform", "log1p"),
                thr_excl_prob=d["thr_excl_prob"],
                thr_flag_prob=d["thr_flag_prob"],
                w_excl=d["w_excl"],
                b_excl=d["b_excl"],
                w_flag=d["w_flag"],
                b_flag=d["b_flag"],
                meta=d.get("meta", {}),
            )
        with open(path, "rb") as f:
            return pickle.load(f)


def _class_balanced_weights(y: np.ndarray, base_w: Optional[np.ndarray]) -> np.ndarray:
    """Combine species weights with inverse class-frequency balance so prior stays neutral 0.50."""
    y_i = np.asarray(y, dtype=int)
    w = np.ones(len(y_i), dtype=np.float64) if base_w is None else np.asarray(base_w, dtype=np.float64).copy()
    w_pos = float(w[y_i == 1].sum())
    w_neg = float(w[y_i == 0].sum())
    if w_pos > 0 and w_neg > 0:
        w[y_i == 1] *= 0.5 / w_pos
        w[y_i == 0] *= 0.5 / w_neg
    return w / max(float(w.mean()), 1e-12)


def _calibrate_prob_threshold(
    probs: np.ndarray,
    y_true: np.ndarray,
    clean_mask: Optional[np.ndarray],
    min_clean_spec: float,
    default_thr: float,
) -> float:
    """Choose decision probability threshold maximizing F1 subject to clean-slice specificity >= min_clean_spec."""
    # Enforce hard clean-slice specificity floor first!
    lo_thr = 0.05
    if clean_mask is not None and np.any(clean_mask):
        clean_p = probs[clean_mask]
        # Quantile guaranteeing at least min_clean_spec of clean slices stay below threshold
        lo_thr = max(lo_thr, float(np.quantile(clean_p, min_clean_spec)) + 1e-4)

    grid = sorted(set(np.linspace(lo_thr, 0.95, 50).tolist() + [lo_thr, default_thr]))
    best_thr = max(lo_thr, default_thr)
    best_f1 = -1.0
    yt = np.asarray(y_true, dtype=int)
    for th in grid:
        if th < lo_thr - 1e-9:
            continue
        yp = (probs >= th).astype(int)
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        f1 = float(2 * tp / max(2 * tp + fp + fn, 1))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(th)
    return float(np.clip(best_thr, lo_thr, 0.96))


def fit_utility_ml_scorer(
    X: np.ndarray,
    y_excl: np.ndarray,
    y_flag: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
    clean_mask: Optional[np.ndarray] = None,
    model_type: str = "monotone_logistic",
    thr_excl_prob: float = 0.50,
    thr_flag_prob: float = 0.35,
    min_clean_spec_excl: float = 0.96,
    min_clean_spec_flag: float = 0.90,
    l2_reg: float = 2.0,
    seed: int = 42,
    meta: Optional[Dict[str, Any]] = None,
) -> UtilityMLScorer:
    """Fit a strictly monotone, class-balanced, clean-specificity-calibrated Route 3 utility scorer."""
    X_excl = X.copy()
    X_excl[:, 5] = 0.0
    X_excl[:, 10] = 0.0
    X_excl[:, 11] = 0.0
    y_flag_any = np.maximum(y_flag.astype(int), y_excl.astype(int))

    w_excl = _class_balanced_weights(y_excl, sample_weight)
    w_flag = _class_balanced_weights(y_flag_any, sample_weight)

    if model_type == "monotone_logistic":
        we, be = _fit_monotone_logistic(X_excl, y_excl, sample_weight=w_excl, l2_reg=l2_reg)
        we[5] = 0.0
        we[10] = 0.0
        we[11] = 0.0
        wf, bf = _fit_monotone_logistic(X, y_flag_any, sample_weight=w_flag, l2_reg=l2_reg)
        scorer = UtilityMLScorer(
            model_type="monotone_logistic",
            feature_transform="raw_clip",
            thr_excl_prob=thr_excl_prob,
            thr_flag_prob=thr_flag_prob,
            w_excl=we.tolist(),
            b_excl=be,
            w_flag=wf.tolist(),
            b_flag=bf,
            meta=meta or {},
        )
    elif model_type == "monotone_hgb":
        mono_cst = [1] * 12 + [0, 0, 0]
        hgb_e = HistGradientBoostingClassifier(
            max_depth=3,
            max_iter=60,
            learning_rate=0.08,
            min_samples_leaf=20,
            l2_regularization=5.0,
            monotonic_cst=mono_cst,
            random_state=seed,
        )
        hgb_f = HistGradientBoostingClassifier(
            max_depth=3,
            max_iter=60,
            learning_rate=0.08,
            min_samples_leaf=20,
            l2_regularization=5.0,
            monotonic_cst=mono_cst,
            random_state=seed + 1,
        )
        hgb_e.fit(X_excl, y_excl.astype(int), sample_weight=w_excl)
        hgb_f.fit(X, y_flag_any, sample_weight=w_flag)
        scorer = UtilityMLScorer(
            model_type="monotone_hgb",
            thr_excl_prob=thr_excl_prob,
            thr_flag_prob=thr_flag_prob,
            hgb_excl=hgb_e,
            hgb_flag=hgb_f,
            meta=meta or {},
        )
    else:
        raise ValueError(f"Unknown model_type={model_type}")

    # Calibrate probability thresholds strictly inside training set to honor clean-slice specificity floor!
    if clean_mask is not None and np.any(clean_mask):
        pe_tr, pf_tr = scorer.predict_probs(X)
        scorer.thr_excl_prob = _calibrate_prob_threshold(pe_tr, y_excl, clean_mask, min_clean_spec_excl, thr_excl_prob)
        scorer.thr_flag_prob = _calibrate_prob_threshold(
            pf_tr, y_flag_any, clean_mask, min_clean_spec_flag, thr_flag_prob
        )
        scorer.thr_flag_prob = min(scorer.thr_flag_prob, scorer.thr_excl_prob)

    assert scorer.verify_monotonicity(), "Monotonicity constraint check failed!"
    return scorer


def score_series_utility_ml(
    eval_out: ResidualEvalOutput,
    prim: PrecomputedSlicePrimitives,
    scorer: UtilityMLScorer,
    thr_excl_ref: Dict[int, Dict[str, Optional[float]]],
    thr_flag_ref: Dict[int, Dict[str, Optional[float]]],
) -> List[Tuple[str, str, float, Dict[str, str]]]:
    """Score all slices in a series with Head B while preserving physical safety rails."""
    S = eval_out.residuals.shape[0]
    is_al = np.full(S, prim.effective_aligned, dtype=bool)
    is_ed = eval_out.is_edge_geom | eval_out.is_edge_expr
    is_sm = prim.n_cells < 100
    X = build_feature_matrix(
        eval_out.residuals,
        eval_out.active_mask,
        is_al,
        is_ed,
        is_sm,
        status_hints=eval_out.status_hints,
        feature_transform=getattr(scorer, "feature_transform", "log1p"),
    )
    p_excl, p_flag = scorer.predict_probs(X)

    dim_map = {
        0: "E",
        1: "E",
        2: "E",
        3: "D",
        4: "D",
        5: "D",
        6: "M",
        7: "M",
        8: "M",
        9: "M",
        10: "M",
        11: "C",
    }

    results = []
    for i in range(S):
        statuses = dict(eval_out.status_hints[i])
        if eval_out.empty_triggered[i]:
            results.append(("Exclude", "D", 1.0, statuses))
            continue

        # Annotate per-channel status against reference thresholds for full human explainability
        top_dim = "NONE"
        top_ratio = 0.0
        for k_idx, fname in enumerate(RESIDUAL_NAMES):
            if not eval_out.active_mask[i, k_idx]:
                continue
            val = float(eval_out.residuals[i, k_idx])
            tx = thr_excl_ref[i].get(fname)
            tf = thr_flag_ref[i].get(fname)
            ratio = val / max(tf if tf is not None else 0.1, 1e-6)
            if ratio > top_ratio:
                top_ratio = ratio
                top_dim = dim_map[k_idx]
            if tx is not None and val >= tx:
                statuses[fname] = "EXCLUDE"
            elif tf is not None and val >= tf:
                statuses[fname] = "FLAG"
            elif statuses[fname] in ("PASS", "UNALIGNED_FLAG_ONLY", "ENDPOINT_FLAG_ONLY"):
                statuses[fname] = "PASS"

        if eval_out.e_floor_triggered[i]:
            statuses["r_cap_glob"] = "EXCLUDE"
            results.append(("Exclude", "E", 1.0, statuses))
            continue

        if p_excl[i] >= scorer.thr_excl_prob:
            results.append(("Exclude", top_dim if top_dim != "C" else "M", float(p_excl[i]), statuses))
        elif p_flag[i] >= scorer.thr_flag_prob or statuses.get("r_cont_spike") == "FLAG":
            results.append(("Flag", top_dim if top_dim != "NONE" else "C", float(p_flag[i]), statuses))
        else:
            results.append(("Keep", "NONE", float(p_flag[i]), statuses))
    return results
