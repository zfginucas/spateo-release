"""Comprehensive physical invariant, frozen-model, and AnnData integration tests for Spateo-Referee v2.1."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def _load_slice_quality_and_referee():
    """Import normally when full Spateo deps exist, or standalone in minimal scientific envs."""
    try:
        from spateo.preprocessing import referee as _ref_mod
        from spateo.preprocessing import slice_quality as _sq_mod

        return _sq_mod, _ref_mod
    except ImportError:
        sq_path = Path(__file__).resolve().parents[2] / "spateo" / "preprocessing" / "slice_quality.py"
        spec = importlib.util.spec_from_file_location("_spateo_slice_quality_standalone", sq_path)
        assert spec is not None and spec.loader is not None
        sq_mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = sq_mod
        spec.loader.exec_module(sq_mod)
        return sq_mod, sq_mod._referee


_sq, _ref = _load_slice_quality_and_referee()
RESIDUAL_NAMES = _ref.RESIDUAL_NAMES
RefereeConfig = _ref.RefereeConfig
RefereeEngine = _ref.RefereeEngine
SeriesData = _ref.SeriesData
SliceData = _ref.SliceData
StatCalibrator = _ref.StatCalibrator
UtilityMLScorer = _ref.UtilityMLScorer
adata_to_series_data = _ref.adata_to_series_data
apply_referee_actions = _ref.apply_referee_actions
fit_utility_ml_scorer = _ref.fit_utility_ml_scorer
get_bundled_model_path = _ref.get_bundled_model_path
run_slice_referee = _ref.run_slice_referee
write_referee_outputs = _ref.write_referee_outputs
build_local_grid = _ref.geometry.build_local_grid
compute_k_density = _ref.geometry.compute_k_density
estimate_slice_spacing = _ref.geometry.estimate_slice_spacing
rasterize_slice = _ref.geometry.rasterize_slice
build_feature_matrix = _ref.head_utility_ml.build_feature_matrix
compute_smooth_trend_dip = _ref.trend_peeling.compute_smooth_trend_dip
SliceQCConfig = _sq.SliceQCConfig
calculate_slice_quality = _sq.calculate_slice_quality
scan_h5ad_series = _sq.scan_h5ad_series


def make_synthetic_organ(
    n_slices: int = 20,
    n_cells: int = 1500,
    seed: int = 42,
    expr_scale_mode: str = "raw_counts",
    n_labels: int = 4,
    with_persistent_lumen: bool = False,
) -> SeriesData:
    """Create a smooth, clean 3D elliptical organ stack with gradual z-evolution."""
    rng = np.random.default_rng(seed)
    slices = []
    hvg_list = []

    g_base_a = rng.uniform(0.5, 4.0, size=50)
    g_base_b = rng.uniform(0.5, 4.0, size=50)

    for i in range(n_slices):
        t = i / max(n_slices - 1, 1)
        rx = 45.0 + 10.0 * np.sin(np.pi * t)
        ry = 35.0 + 8.0 * np.sin(np.pi * t)

        pts = []
        while sum(len(p) for p in pts) < n_cells:
            cand = rng.uniform([-rx, -ry], [rx, ry], size=(n_cells * 2, 2))
            inside = (cand[:, 0] / rx) ** 2 + (cand[:, 1] / ry) ** 2 <= 1.0
            if with_persistent_lumen:
                outside_lumen = ((cand[:, 0] - 5.0) / 10.0) ** 2 + ((cand[:, 1] + 3.0) / 8.0) ** 2 >= 1.0
                inside &= outside_lumen
            pts.append(cand[inside])
        xy = np.vstack(pts)[:n_cells].astype(np.float32)

        if n_labels >= 2:
            ang = np.arctan2(xy[:, 1], xy[:, 0]) + 0.3 * t
            bins = np.linspace(-np.pi - 0.5, np.pi + 0.5, n_labels + 1)
            lbl = np.clip(np.digitize(ang, bins) - 1, 0, n_labels - 1).astype(np.int32)
        elif n_labels == 1:
            lbl = np.zeros(n_cells, dtype=np.int32)
        else:
            lbl = None

        if expr_scale_mode == "raw_counts":
            base_umi = (400.0 + 100.0 * lbl) if lbl is not None else np.full(n_cells, 400.0)
            tc = rng.lognormal(mean=np.log(base_umi), sigma=0.25).astype(np.float32)
            ng = np.clip((tc / 5.0).astype(np.int32), 10, 5000)
        elif expr_scale_mode == "log_norm":
            tc = None
            ng = np.full(n_cells, 200, dtype=np.int32)
        else:
            tc = None
            ng = None

        pb = (1.0 - t) * g_base_a + t * g_base_b + rng.normal(0, 0.03, size=50)
        hvg_list.append(np.maximum(pb, 0.0))

        slices.append(
            SliceData(
                name=f"s{i:02d}",
                z=float(i * 10.0),
                coords=xy,
                total_counts=tc,
                n_genes=ng,
                labels=lbl,
                chip_id="chip0",
            )
        )

    vocab = [f"type_{k}" for k in range(max(n_labels, 0))] if n_labels >= 1 else []
    hvg_pb = np.vstack(hvg_list).astype(np.float32) if expr_scale_mode != "missing" else None
    return SeriesData(
        series_id="syn_organ",
        group="Synthetic",
        tech="stereo_cellbin",
        expr_scale_mode=expr_scale_mode,
        slices=slices,
        label_vocab=vocab,
        hvg_pseudobulk=hvg_pb,
    )


def make_synthetic_adata(n_slices: int = 12, n_cells: int = 300, seed: int = 11) -> ad.AnnData:
    """Create a realistic multi-slice AnnData object for integration testing."""
    rng = np.random.default_rng(seed)
    mats = []
    coords = []
    slice_ids = []
    celltypes = []
    z_vals = []
    n_genes = 60
    for i in range(n_slices):
        t = i / max(n_slices - 1, 1)
        rx = 40.0 + 6.0 * np.sin(np.pi * t)
        ry = 30.0 + 5.0 * np.sin(np.pi * t)
        theta = rng.uniform(0, 2 * np.pi, n_cells)
        rad = np.sqrt(rng.uniform(0, 1, n_cells))
        xy = np.column_stack([rx * rad * np.cos(theta), ry * rad * np.sin(theta)]).astype(np.float32)
        coords.append(xy)
        mat = sparse.csr_matrix(rng.poisson(8.0 + 0.3 * i, size=(n_cells, n_genes)).astype(np.int32))
        mats.append(mat)
        slice_ids.extend([f"S{i:02d}"] * n_cells)
        ct = np.where(xy[:, 0] >= 0, "region_A", "region_B")
        celltypes.extend(ct.tolist())
        z_vals.extend([float(i * 10.0)] * n_cells)
    X = sparse.vstack(mats).tocsr()
    adata = ad.AnnData(
        X=X.copy(),
        obs=pd.DataFrame(
            {
                "slice_id": pd.Categorical(slice_ids, categories=[f"S{i:02d}" for i in range(n_slices)], ordered=True),
                "celltype": celltypes,
                "z": z_vals,
            },
            index=[f"cell_{k}" for k in range(X.shape[0])],
        ),
        var=pd.DataFrame(index=[f"gene_{g}" for g in range(n_genes)]),
    )
    adata.layers["counts"] = X
    adata.obsm["spatial"] = np.vstack(coords)
    return adata


def test_bundled_v21_models_load_and_obey_monotonicity() -> None:
    """Default bundled v2.1 Head B1 and Head A models must load cleanly and pass monotonicity."""
    b1_path = get_bundled_model_path("utility_ml")
    a_path = get_bundled_model_path("stat_calib")
    b1 = UtilityMLScorer.load(b1_path)
    a = StatCalibrator.load(a_path)
    assert b1.model_type == "monotone_logistic"
    assert b1.feature_transform == "raw_clip"
    assert b1.verify_monotonicity() is True
    assert abs(b1.thr_excl_prob - 0.5508) < 1e-3
    assert abs(b1.thr_flag_prob - 0.4379) < 1e-3
    assert b1.w_excl is not None
    # Flag-only channels (r_thin_loc[5], r_hole_tot[10], r_cont_spike[11]) locked to 0 for Exclude
    assert b1.w_excl[5] == 0.0
    assert b1.w_excl[10] == 0.0
    assert b1.w_excl[11] == 0.0
    assert a.alpha_excl == 0.05


def test_default_engine_uses_bundled_v21_utility_ml() -> None:
    """Default RefereeConfig() must activate bundled v2.1 real-Spateo monotone logistic model."""
    cfg = RefereeConfig()
    assert cfg.decision_head == "utility_ml"
    engine = RefereeEngine(cfg)
    assert engine.ml_scorer is not None
    series = make_synthetic_organ(n_slices=16, n_cells=1200, seed=5)
    report = engine.evaluate_series(series)
    assert report.provenance["decision_head"] == "utility_ml"
    assert report.provenance["ml_scorer_sha256"] is not None
    assert report.verdict_counts()["Exclude"] == 0


def test_clean_organ_and_persistent_lumen_zero_false_alarms() -> None:
    """A clean 3D organ WITH a persistent anatomical lumen must have 0 Exclude verdicts."""
    series = make_synthetic_organ(n_slices=20, n_cells=1600, with_persistent_lumen=True)
    for head in ("utility_ml", "stat_calib", "self_null"):
        rep = RefereeEngine(RefereeConfig(decision_head=head)).evaluate_series(series)
        assert rep.effective_aligned is True
        assert rep.verdict_counts()["Exclude"] == 0, f"Unexpected Exclude under head={head}"
        assert rep.slice_verdicts[0].status_codes["r_miss_or_area"] == "ENDPOINT_EXEMPT"
        assert rep.slice_verdicts[-1].status_codes["r_hole_iso"] == "ENDPOINT_EXEMPT"


def test_isometry_invariance_and_rigid_o2_recovery() -> None:
    """Random large rotations + translations + mirror flips must be recovered strictly orthogonally."""
    series = make_synthetic_organ(n_slices=14, n_cells=1200, seed=7)
    rng = np.random.default_rng(123)
    rot_slices = []
    for i, sl in enumerate(series.slices):
        th = rng.uniform(0.4, 2.8)
        c, s = np.cos(th), np.sin(th)
        refl = -1.0 if (i % 3 == 1) else 1.0
        R = np.array([[c, -s], [s, c]]) @ np.array([[1.0, 0.0], [0.0, refl]])
        t = rng.uniform(-500.0, 500.0, size=2)
        new_xy = (sl.coords.astype(np.float64) @ R.T + t).astype(np.float32)
        rot_slices.append(SliceData(**{**sl.__dict__, "coords": new_xy}))
    unaligned_series = SeriesData(**{**series.__dict__, "series_id": "syn_rot", "slices": rot_slices})

    cfg_no = RefereeConfig(decision_head="self_null", enable_rigid_prealign=False)
    rep_clean = RefereeEngine(cfg_no).evaluate_series(series)
    rep_un = RefereeEngine(cfg_no).evaluate_series(unaligned_series)
    assert rep_un.profile.is_aligned_raw is False
    assert rep_un.effective_aligned is False
    for i in range(1, 13):
        assert abs(rep_clean.slice_verdicts[i].residual_vec[0] - rep_un.slice_verdicts[i].residual_vec[0]) < 1e-5
        assert abs(rep_clean.slice_verdicts[i].residual_vec[3] - rep_un.slice_verdicts[i].residual_vec[3]) < 1e-5
        assert abs(rep_clean.slice_verdicts[i].residual_vec[11] - rep_un.slice_verdicts[i].residual_vec[11]) < 1e-5

    cfg_on = RefereeConfig(decision_head="self_null", enable_rigid_prealign=True, prealign_use_fgw=False)
    rep_rec = RefereeEngine(cfg_on).evaluate_series(unaligned_series)
    assert rep_rec.prealign_report.attempted is True
    assert rep_rec.prealign_report.accepted is True
    assert rep_rec.prealign_report.median_adj_iou_after >= 0.75
    assert rep_rec.prealign_report.max_orthogonality_err < 1e-6


def test_consecutive_3_bad_slice_blocks_detected() -> None:
    """Consecutive 3-slice capture collapse AND 3-slice area collapse must ALL be caught."""
    series = make_synthetic_organ(n_slices=24, n_cells=1500, seed=19)
    for idx in (10, 11, 12):
        series.slices[idx].total_counts = (series.slices[idx].total_counts * 0.15).astype(np.float32)

    cfg = RefereeConfig(decision_head="self_null")
    rep = RefereeEngine(cfg).evaluate_series(series)
    for idx in (10, 11, 12):
        assert rep.slice_verdicts[idx].verdict == "Exclude"
    assert rep.slice_verdicts[9].verdict != "Exclude"
    assert rep.slice_verdicts[13].verdict != "Exclude"

    series_m = make_synthetic_organ(n_slices=24, n_cells=1500, seed=21)
    for idx in (8, 9, 10):
        sl = series_m.slices[idx]
        keep = sl.coords[:, 0] < -5.0
        sl.coords = sl.coords[keep]
        sl.total_counts = sl.total_counts[keep]
        sl.n_genes = sl.n_genes[keep]
        sl.labels = sl.labels[keep]
    rep_m = RefereeEngine(RefereeConfig(decision_head="utility_ml")).evaluate_series(series_m)
    caught_m = sum(1 for idx in (8, 9, 10) if rep_m.slice_verdicts[idx].verdict == "Exclude")
    assert caught_m == 3


def test_single_slice_hole_and_local_mask_and_reinsertion() -> None:
    """Verify isolated tear triggers SpatialMask, and swapped good slice triggers ReinsertionAdvisor."""
    series = make_synthetic_organ(n_slices=18, n_cells=2000, seed=31)
    sl = series.slices[10]
    in_hole = ((sl.coords[:, 0] - 5.0) ** 2 + (sl.coords[:, 1] - 2.0) ** 2) < (14.0**2)
    keep = ~in_hole
    sl.coords = sl.coords[keep]
    sl.total_counts = sl.total_counts[keep]
    sl.n_genes = sl.n_genes[keep]
    sl.labels = sl.labels[keep]
    rep = RefereeEngine(RefereeConfig(decision_head="self_null")).evaluate_series(series)
    assert rep.slice_verdicts[10].verdict in ("Flag", "Exclude")
    assert rep.slice_verdicts[10].residual_vec[8] > 0.05
    assert rep.slice_verdicts[10].mask_frac > 0.0

    series_sw = make_synthetic_organ(n_slices=20, n_cells=1200, seed=33)
    for i in range(20):
        t = i / 19.0
        v = np.zeros(50, dtype=np.float32)
        v[:25] = 4.0 * (1.0 - t)
        v[25:] = 4.0 * t
        series_sw.hvg_pseudobulk[i] = v
    s2 = series_sw.slices.pop(2)
    pb2 = series_sw.hvg_pseudobulk[2].copy()
    series_sw.slices.insert(14, s2)
    pb_list = list(series_sw.hvg_pseudobulk)
    pb_list.pop(2)
    pb_list.insert(14, pb2)
    series_sw.hvg_pseudobulk = np.vstack(pb_list)
    for i, s in enumerate(series_sw.slices):
        s.z = float(i * 10.0)

    rep_sw = RefereeEngine(RefereeConfig(decision_head="utility_ml")).evaluate_series(series_sw)
    v14 = rep_sw.slice_verdicts[14]
    assert v14.verdict == "Flag"
    assert v14.reinsertion_advice is not None
    assert v14.reinsertion_advice.classification == "LIKELY_MISORDERED"
    assert v14.reinsertion_advice.suggested_slot is not None
    assert abs(v14.reinsertion_advice.suggested_slot - 2) <= 2


def test_six_edge_modalities_zero_crash_explicit_status() -> None:
    """Cover empty (<5), single_label, no_label, log_norm, missing (0 genes), short (S=4)."""
    cfg = RefereeConfig(decision_head="utility_ml")

    s_emp = make_synthetic_organ(n_slices=10, n_cells=800)
    s_emp.slices[4].coords = s_emp.slices[4].coords[:2]
    s_emp.slices[4].total_counts = s_emp.slices[4].total_counts[:2]
    s_emp.slices[4].labels = s_emp.slices[4].labels[:2]
    r_emp = RefereeEngine(cfg).evaluate_series(s_emp)
    assert r_emp.slice_verdicts[4].verdict == "Exclude"
    assert r_emp.slice_verdicts[4].status_codes["r_cap_glob"] == "SKIP_EMPTY"

    s_1l = make_synthetic_organ(n_slices=10, n_cells=800, n_labels=1)
    r_1l = RefereeEngine(cfg).evaluate_series(s_1l)
    assert r_1l.profile.n_labels_eff == 1
    assert any("C1_SKIP_SINGLE_LABEL" in n for n in r_1l.slice_verdicts[5].notes)

    s_0l = make_synthetic_organ(n_slices=10, n_cells=800, n_labels=0)
    r_0l = RefereeEngine(cfg).evaluate_series(s_0l)
    assert r_0l.profile.n_labels_eff == 0

    s_ln = make_synthetic_organ(n_slices=10, n_cells=800, expr_scale_mode="log_norm")
    r_ln = RefereeEngine(cfg).evaluate_series(s_ln)
    assert r_ln.slice_verdicts[5].status_codes["r_cap_glob"] == "SKIP_LOG_NORM"

    s_no = make_synthetic_organ(n_slices=10, n_cells=800, expr_scale_mode="missing")
    r_no = RefereeEngine(cfg).evaluate_series(s_no)
    assert r_no.slice_verdicts[5].status_codes["r_cap_glob"] == "SKIP_NO_EXPR"

    s_sh = make_synthetic_organ(n_slices=4, n_cells=800)
    r_sh = RefereeEngine(cfg).evaluate_series(s_sh)
    assert len(r_sh.slice_verdicts) == 4
    assert r_sh.slice_verdicts[1].status_codes["r_cap_trend"] == "SKIP_SHORT_SERIES"

    # Singleton and pair safety
    for n_sl in (1, 2):
        s_tiny = make_synthetic_organ(n_slices=n_sl, n_cells=400)
        r_tiny = RefereeEngine(cfg).evaluate_series(s_tiny)
        assert len(r_tiny.slice_verdicts) == n_sl


def test_v21_natural_organ_pole_taper_and_isolated_rigid_rescue() -> None:
    """Verify Siegel-LOESS natural pole protection and isolated O(2) rigid rotation rescue."""
    S = 33
    z = np.arange(S, dtype=np.float64) * 10.0
    y_clean = np.array(
        [
            9.8,
            10.7,
            11.5,
            12.2,
            12.7,
            13.0,
            13.2,
            13.3,
            13.4,
            13.5,
            13.5,
            13.6,
            13.6,
            13.6,
            13.6,
            13.6,
            13.5,
            13.5,
            13.4,
            13.3,
            13.2,
            13.1,
            13.0,
            12.9,
            12.8,
            12.6,
            12.4,
            12.1,
            11.7,
            11.2,
            10.6,
            9.9,
            9.1,
        ],
        dtype=np.float64,
    )
    pool = np.ones(S, dtype=bool)
    chips = ["C0"] * S
    dip_clean, _, _ = compute_smooth_trend_dip(
        z, y_clean, pool, chips, bandwidth_frac=0.40, min_window=11, allow_pole_taper=True
    )
    assert float(np.max(dip_clean)) < 0.65

    y_bad2 = y_clean.copy()
    y_bad2[1] -= 2.5
    dip_bad2, _, _ = compute_smooth_trend_dip(
        z, y_bad2, pool, chips, bandwidth_frac=0.40, min_window=11, allow_pole_taper=True
    )
    assert dip_bad2[1] > 1.5

    ser = make_synthetic_organ(n_slices=12, n_cells=1200, seed=123)
    for s in ser.slices:
        s.coords[:, 0] *= 2.2
    ser_rot = copy.deepcopy(ser)
    c6 = ser_rot.slices[6].coords
    mu = np.median(c6, axis=0)
    R90 = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float32)
    ser_rot.slices[6].coords = (c6 - mu) @ R90.T + mu

    rep_rot = RefereeEngine(RefereeConfig(decision_head="utility_ml", enable_rigid_prealign=True)).evaluate_series(
        ser_rot
    )
    assert 6 in rep_rot.prealign_report.recovered_isolated_slices
    assert rep_rot.prealign_report.max_orthogonality_err < 1e-5
    assert rep_rot.slice_verdicts[6].verdict != "Exclude"


def test_head_b_monotone_ml_and_short_series_imputation() -> None:
    """Verify MonotoneLogistic / HGB training invariant and short-series active-pair imputation."""
    rng = np.random.default_rng(99)
    N = 300
    R = rng.exponential(0.25, size=(N, 12))
    act = np.ones((N, 12), dtype=bool)
    al = rng.integers(0, 2, size=N).astype(bool)
    ed = rng.integers(0, 2, size=N).astype(bool)
    sm = np.zeros(N, dtype=bool)
    X = build_feature_matrix(R, act, al, ed, sm)
    score = 2.0 * R[:, 0] + 3.0 * R[:, 6] + 5.0 * R[:, 8] + 1.5 * R[:, 3]
    for mtype in ("monotone_logistic", "monotone_hgb"):
        sc = fit_utility_ml_scorer(X, (score > 1.8).astype(int), (score > 1.0).astype(int), model_type=mtype)
        assert sc.verify_monotonicity() is True

    R_ep = np.zeros((1, 12), dtype=np.float64)
    R_ep[0, 6] = 0.82
    act_ep = np.zeros((1, 12), dtype=bool)
    act_ep[0, 6] = True
    X_ep = build_feature_matrix(
        R_ep,
        act_ep,
        np.array([True]),
        np.array([True]),
        np.array([False]),
        status_hints=[{"r_area_trend": "ENDPOINT_EXEMPT", "r_miss_or_area": "ENDPOINT_FLAG_ONLY"}],
    )
    assert X_ep[0, 7] == 0.0


def test_anndata_and_mainline_slice_quality_integration() -> None:
    """Verify run_slice_referee and default calculate_slice_quality run v2.1 cleanly & non-destructively."""
    adata = make_synthetic_adata(n_slices=12, n_cells=300, seed=17)
    # Inject a severe 60% right-half tear on slice S06
    sl_mask = adata.obs["slice_id"].astype(str).to_numpy() == "S06"
    xy = np.asarray(adata.obsm["spatial"])
    drop = sl_mask & (xy[:, 0] > -5.0)
    adata_bad = adata[~drop].copy()
    orig_xy = adata_bad.obsm["spatial"].copy()
    orig_obs = adata_bad.obs_names.copy()

    # 1. Direct main-line run_slice_referee
    res = run_slice_referee(adata_bad, slice_key="slice_id", spatial_key="spatial", layer="counts")
    assert len(res.metrics) == 12
    row_s06 = res.metrics.set_index("slice_id").loc["S06"]
    assert row_s06["verdict"] == "Exclude"
    assert row_s06["recommendation"] == "exclude"
    np.testing.assert_array_equal(adata_bad.obsm["spatial"], orig_xy)
    assert adata_bad.obs_names.equals(orig_obs)
    assert "slice_quality_qc" not in adata_bad.uns

    # 2. calculate_slice_quality defaults to engine="referee_v21"
    metrics = calculate_slice_quality(adata_bad, slice_key="slice_id", spatial_key="spatial", layer="counts")
    assert "referee_verdict" in metrics.columns
    assert "referee_r_miss_or_area" in metrics.columns
    assert metrics.set_index("slice_id").loc["S06", "recommendation"] == "exclude"
    assert metrics.set_index("slice_id").loc["S06", "referee_verdict"] == "Exclude"

    # 3. Output writer & multi-H5AD scan
    with tempfile.TemporaryDirectory() as tmp:
        out_files = write_referee_outputs(res, Path(tmp) / "referee_out")
        assert Path(out_files["verdicts"]).exists()
        assert Path(out_files["report"]).exists()
        report_json = json.loads(Path(out_files["report"]).read_text(encoding="utf-8"))
        assert "S06" in report_json["exclude_slices"]

        h5_path = Path(tmp) / "stack.h5ad"
        adata_bad.write_h5ad(h5_path)
        scanned = scan_h5ad_series([h5_path], slice_key="slice_id", spatial_key="spatial", layer="counts")
        assert scanned.referee_report is not None
        assert scanned.provenance["engine"] == "referee_v21"
        assert scanned.metrics.set_index("slice_id").loc["S06", "referee_verdict"] == "Exclude"


def test_large_slice_speed_budget() -> None:
    """Single 200k-cell slice rasterization + k=30 density stays well under 2.0s."""
    rng = np.random.default_rng(7)
    coords = rng.uniform(0.0, 10000.0, size=(200000, 2)).astype(np.float32)
    tc = rng.lognormal(6.0, 0.5, size=200000).astype(np.float32)
    t0 = time.time()
    h, _ = estimate_slice_spacing(coords)
    g = build_local_grid(coords, h)
    _ = rasterize_slice(coords, g, total_counts=tc)
    _ = compute_k_density(coords, k=30, max_query=25000)
    assert (time.time() - t0) < 2.0


def test_apply_referee_actions_short_sparse_guard_and_handoff() -> None:
    """Verify apply_referee_actions filters Exclude, guards short/sparse stacks, and emits morpho_align slices."""
    adata = make_synthetic_adata(n_slices=10, n_cells=280, seed=23)
    sl_arr = adata.obs["slice_id"].astype(str).to_numpy()
    xy = np.asarray(adata.obsm["spatial"])
    # Corrupt 4 out of 10 slices (>25%): S02/S03/S04/S05 lose right 60% -> soft excludes on a short S=10 stack
    drop = np.isin(sl_arr, ["S02", "S03", "S04", "S05"]) & (xy[:, 0] > -4.0)
    adata_short_bad = adata[~drop].copy()
    orig_n = adata_short_bad.n_obs

    res = run_slice_referee(adata_short_bad, slice_key="slice_id", spatial_key="spatial", layer="counts")
    assert res.report.verdict_counts()["Exclude"] >= 3

    # With protect_short_sparse=True (default): at most floor(0.25 * 10) = 2 soft excludes allowed -> >= 8 slices kept!
    applied = apply_referee_actions(
        adata_short_bad,
        res,
        slice_key="slice_id",
        protect_short_sparse=True,
        min_keep_slices=8,
        max_exclude_frac=0.25,
        mask_mode="obs_flag",
        split_slices=True,
    )
    assert adata_short_bad.n_obs == orig_n  # strictly non-destructive to caller's adata
    assert len(applied.kept_slices) >= 8
    assert len(applied.slices) == len(applied.kept_slices)
    assert len(applied.short_sparse_protected_slices) >= 1
    assert "referee_masked" in applied.adata.obs
    assert "spateo_referee_actions" in applied.adata.uns

    # With protect_short_sparse=False: all Exclude verdicts are removed
    applied_unprotected = apply_referee_actions(
        adata_short_bad,
        res,
        slice_key="slice_id",
        protect_short_sparse=False,
        split_slices=True,
    )
    assert len(applied_unprotected.excluded_slices) == res.report.verdict_counts()["Exclude"]
    assert len(applied_unprotected.short_sparse_protected_slices) == 0


def test_cli_and_interactive_html_viewer_end_to_end() -> None:
    """Verify display payload, companion HTML viewer skill, and CLI entrypoint end-to-end."""
    adata = make_synthetic_adata(n_slices=10, n_cells=220, seed=29)
    sl_arr = adata.obs["slice_id"].astype(str).to_numpy()
    xy = np.asarray(adata.obsm["spatial"])
    drop = (sl_arr == "S05") & (xy[:, 0] > -4.0)
    adata_bad = adata[~drop].copy()

    viewer_script = (
        Path(__file__).resolve().parents[2] / "skills" / "spateo-referee-qc" / "scripts" / "build_referee_viewer.py"
    )
    assert viewer_script.exists()
    spec = importlib.util.spec_from_file_location("_test_referee_viewer_mod", viewer_script)
    assert spec is not None and spec.loader is not None
    viewer_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(viewer_mod)

    with tempfile.TemporaryDirectory() as tmp:
        h5_path = Path(tmp) / "demo_stack.h5ad"
        out_dir = Path(tmp) / "qc_out"
        adata_bad.write_h5ad(h5_path)

        res = run_slice_referee(h5_path, slice_key="slice_id", spatial_key="spatial", layer="counts")
        files = write_referee_outputs(res, out_dir, write_masks=True, write_display_payload=True)
        assert Path(files["display_payload"]).exists()

        html_out = viewer_mod.build_viewer_from_dir(out_dir, out_dir / "report.html", title="Demo Heart QC")
        html_text = html_out.read_text(encoding="utf-8")
        assert "Demo Heart QC" in html_text
        assert "referee-payload" in html_text
        assert "S05" in html_text
        assert "r_miss_or_area" in html_text

        # Also test CLI main() directly with --html and --apply-actions
        cli_path = Path(__file__).resolve().parents[2] / "spateo" / "preprocessing" / "referee" / "__main__.py"
        cli_spec = importlib.util.spec_from_file_location(f"{_ref.__name__}.__main__", cli_path)
        assert cli_spec is not None and cli_spec.loader is not None
        cli_mod = importlib.util.module_from_spec(cli_spec)
        cli_spec.loader.exec_module(cli_mod)
        cli_out = Path(tmp) / "cli_out"
        rc = cli_mod.main([str(h5_path), "-o", str(cli_out), "--head", "utility_ml", "--html", "--apply-actions"])
        assert rc == 0
        assert (cli_out / "referee_verdicts.csv").exists()
        assert (cli_out / "referee_display_payload.json").exists()
        assert (cli_out / "spateo_referee_report.html").exists()
        assert (cli_out / "referee_cleaned.h5ad").exists()
