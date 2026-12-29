"""Main-line pre-alignment serial-slice quality control (Spateo-Referee v2.1).

This module exposes the unified **Spateo-Referee v2.1** engine (implemented in
``spateo.preprocessing.referee``) as Spateo's main-line serial-slice quality control
interface while preserving full backward compatibility with the historical
``bilateral-v3`` implementation archived in ``spateo.preprocessing._legacy_slice_quality``.

Primary Spateo-Referee v2.1 APIs
--------------------------------
``run_slice_referee``
    Run the 6-stage Spateo-Referee v2.1 pipeline (modality probe, coarse screen, pure
    rigid O(2) pre-alignment, dual-pool 3D prediction residual fields + Siegel 50% trend,
    real-Spateo monotone logistic decision head, and Stage 5 reinsertion advisor) directly
    on an in-memory ``AnnData``, ``SeriesData``, or H5AD path(s).

``apply_referee_actions``
    Translate read-only Referee v2.1 verdicts, cell-level ``SpatialMask`` indices, and
    optional Stage 5 reordering advice into alignment-ready AnnData / per-slice lists for
    ``spateo.align.morpho_align``, with built-in short/sparse-stack safety protection.

``write_referee_outputs``
    Persist ``referee_verdicts.csv``, ``referee_report.json``, cell-level
    ``referee_spatial_masks.json``, and bounded ``referee_display_payload.json`` for the
    companion ``skills/spateo-referee-qc`` interactive HTML viewer.

Backward-Compatible Entry Points
--------------------------------
``calculate_slice_quality``, ``scan_h5ad_series``, and ``scan_h5ad_collection`` run
**Spateo-Referee v2.1** by default (``SliceQCConfig.engine == "referee_v21"``) while
retaining all historical per-slice descriptive columns and optional ``bilateral-v3``
evidence columns. Set ``SliceQCConfig(engine="legacy_v3")`` to replay the archived
historical scorer verbatim.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import pandas as pd
from anndata import AnnData


def _load_sibling_subpackage(name: str, is_package: bool) -> Any:
    """Load a sibling module/package without forcing full ``spateo`` top-level imports."""
    if __package__:
        if name == "referee":
            from . import referee as _mod

            return _mod
        if name == "_legacy_slice_quality":
            from . import _legacy_slice_quality as _mod

            return _mod
    pkg_key = f"_spateo_preprocessing_{name}_standalone"
    existing = sys.modules.get(pkg_key)
    if existing is not None:
        return existing
    here = Path(__file__).resolve().parent
    if is_package:
        target = here / name / "__init__.py"
        spec = importlib.util.spec_from_file_location(
            pkg_key,
            target,
            submodule_search_locations=[str(here / name)],
        )
    else:
        target = here / f"{name}.py"
        spec = importlib.util.spec_from_file_location(pkg_key, target)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load sibling {name!r} from {target}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_key] = module
    spec.loader.exec_module(module)
    return module


_referee = _load_sibling_subpackage("referee", is_package=True)
_legacy = _load_sibling_subpackage("_legacy_slice_quality", is_package=False)

# ---------------------------------------------------------------------------
# Main-line Spateo-Referee v2.1 public exports
# ---------------------------------------------------------------------------
BUNDLED_MODELS = _referee.BUNDLED_MODELS
RESIDUAL_NAMES = _referee.RESIDUAL_NAMES
AppliedActionsResult = _referee.AppliedActionsResult
PrealignReport = _referee.PrealignReport
RefereeConfig = _referee.RefereeConfig
RefereeEngine = _referee.RefereeEngine
RefereeReport = _referee.RefereeReport
RefereeSeriesResult = _referee.RefereeSeriesResult
ReinsertionAdvice = _referee.ReinsertionAdvice
SeriesData = _referee.SeriesData
SeriesProfile = _referee.SeriesProfile
SliceData = _referee.SliceData
SliceVerdict = _referee.SliceVerdict
StatCalibrator = _referee.StatCalibrator
UtilityMLScorer = _referee.UtilityMLScorer
adata_to_series_data = _referee.adata_to_series_data
apply_referee_actions = _referee.apply_referee_actions
get_bundled_model_path = _referee.get_bundled_model_path
h5ad_to_series_data = _referee.h5ad_to_series_data
report_to_dataframe = _referee.report_to_dataframe
run_slice_referee = _referee.run_slice_referee
write_referee_outputs = _referee.write_referee_outputs

# ---------------------------------------------------------------------------
# Historical legacy bilateral-v3 exports (archived in _legacy_slice_quality.py)
# ---------------------------------------------------------------------------
EPS = _legacy.EPS
SCHEMA_VERSION = "2.1"
HighConfidencePolicy = _legacy.HighConfidencePolicy
ReviewEvidenceTier = _legacy.ReviewEvidenceTier
add_multiscale_exclusion_evidence = _legacy.add_multiscale_exclusion_evidence
apply_high_confidence_policy = _legacy.apply_high_confidence_policy
audit_review_evidence = _legacy.audit_review_evidence
evaluate_paired_simulation = _legacy.evaluate_paired_simulation
evaluate_slice_calls = _legacy.evaluate_slice_calls
simulate_slice_quality_artifacts = _legacy.simulate_slice_quality_artifacts
write_high_confidence_outputs = _legacy.write_high_confidence_outputs
write_slice_quality_collection_outputs = _legacy.write_slice_quality_collection_outputs
write_slice_quality_outputs = _legacy.write_slice_quality_outputs

# Legacy internal helpers retained for backward-compatible unit/regression tests
_jsonable = _legacy._jsonable
_metric_anomaly = _legacy._metric_anomaly
_natural_key = _legacy._natural_key
_score_metrics = _legacy._score_metrics


@dataclass
class SliceQCConfig(_legacy.SliceQCConfig):
    """Configuration for serial-slice quality assessment (Spateo-Referee v2.1 default).

    Set ``engine="legacy_v3"`` to replay the archived local-window bilateral-v3 scorer.
    """

    engine: str = "referee_v21"
    referee_head: str = "utility_ml"
    referee_config: Optional[RefereeConfig] = None
    report_title: str = "Pre-alignment spatial slice quality control (Spateo-Referee v2.1)"


@dataclass
class SliceSeriesResult:
    """Calculated metrics, calls, display samples, Referee v2.1 report, and provenance."""

    metrics: pd.DataFrame
    point_samples: dict[str, dict[str, list[Any]]]
    provenance: dict[str, Any]
    profiles: Optional[Any] = None
    profile_genes: tuple[str, ...] = ()
    referee_report: Optional[RefereeReport] = None


def scan_h5ad_series(
    inputs: Sequence[Union[str, Path]],
    *,
    config: Optional[SliceQCConfig] = None,
    sort_inputs: bool = True,
    slice_key: Optional[str] = "auto",
    spatial_key: Optional[str] = "auto",
    x_key: Optional[str] = None,
    y_key: Optional[str] = None,
    order_key: Optional[str] = None,
    layer: Optional[str] = "auto",
    celltype_key: Optional[str] = "auto",
    profile_gene_names: Optional[Sequence[str]] = None,
) -> SliceSeriesResult:
    """Scan one multi-slice H5AD or a series of H5AD files using Spateo-Referee v2.1.

    By default (``config.engine == "referee_v21"``), computes main-line Spateo-Referee v2.1
    verdicts, 12-dimensional physical residuals, cell-level ``SpatialMask`` indices, and
    Stage 5 reinsertion advice while preserving historical descriptive columns for backward
    compatibility with existing downstream tables and viewer payloads.
    """
    cfg = config or SliceQCConfig()
    engine_mode = str(getattr(cfg, "engine", "referee_v21")).lower()
    if engine_mode not in {"referee_v21", "legacy_v3"}:
        raise ValueError(f"Unsupported SliceQCConfig.engine={cfg.engine!r}; expected 'referee_v21' or 'legacy_v3'")

    paths = [Path(value).expanduser().resolve() for value in inputs]
    if not paths:
        raise ValueError("At least one H5AD input is required")
    if sort_inputs and len(paths) > 1:
        paths = sorted(paths, key=lambda path: _natural_key(path.name))

    legacy_res = _legacy.scan_h5ad_series(
        paths,
        config=cfg,
        sort_inputs=False,
        slice_key=slice_key,
        spatial_key=spatial_key,
        x_key=x_key,
        y_key=y_key,
        order_key=order_key,
        layer=layer,
        celltype_key=celltype_key,
        profile_gene_names=profile_gene_names,
    )

    if engine_mode == "legacy_v3":
        prov = dict(legacy_res.provenance)
        prov["engine"] = "legacy_v3"
        return SliceSeriesResult(
            metrics=legacy_res.metrics,
            point_samples=legacy_res.point_samples,
            provenance=prov,
            profiles=legacy_res.profiles,
            profile_genes=legacy_res.profile_genes,
            referee_report=None,
        )

    ref_cfg = cfg.referee_config or RefereeConfig(decision_head=cfg.referee_head)
    ref_series = h5ad_to_series_data(
        paths,
        sort_inputs=False,
        slice_key=slice_key,
        spatial_key=spatial_key,
        x_key=x_key,
        y_key=y_key,
        order_key=order_key,
        layer=layer,
        celltype_key=celltype_key,
    )
    scored = legacy_res.metrics.copy()
    by_name = {sl.name: idx for idx, sl in enumerate(ref_series.slices)}
    order_ids = scored["slice_id"].astype(str).tolist()
    if len(by_name) == len(order_ids) and all(sid in by_name for sid in order_ids):
        perm = [by_name[sid] for sid in order_ids]
        ref_series.slices = [ref_series.slices[k] for k in perm]
        if ref_series.hvg_pseudobulk is not None:
            ref_series.hvg_pseudobulk = ref_series.hvg_pseudobulk[perm]

    ref_engine = RefereeEngine(cfg=ref_cfg)
    referee_report = ref_engine.evaluate_series(ref_series)
    ref_df = report_to_dataframe(referee_report).set_index("slice_id")
    aligned_ref = ref_df.reindex(scored["slice_id"].astype(str))

    ref_cols: dict[str, Any] = {
        "legacy_recommendation": scored["recommendation"].to_numpy(),
        "legacy_quality_anomaly_score": scored["quality_anomaly_score"].to_numpy(),
        "legacy_reason": scored["reason"].to_numpy(),
        "referee_verdict": aligned_ref["verdict"].to_numpy(),
        "referee_damage_score": aligned_ref["damage_score"].to_numpy(dtype=float),
        "referee_primary_dimension": aligned_ref["primary_dimension"].to_numpy(),
        "referee_mask_frac": aligned_ref["mask_frac"].to_numpy(dtype=float),
        "referee_n_masked_cells": aligned_ref["n_masked_cells"].to_numpy(dtype=int),
        "referee_reinsertion_status": aligned_ref["reinsertion_status"].to_numpy(),
        "referee_suggested_slot": aligned_ref["suggested_slot"].to_numpy(dtype=int),
        "referee_notes": aligned_ref["notes"].to_numpy(),
    }
    for rname in RESIDUAL_NAMES:
        ref_cols[f"referee_{rname}"] = aligned_ref[rname].to_numpy(dtype=float)

    scored = pd.concat([scored, pd.DataFrame(ref_cols, index=scored.index)], axis=1)
    scored["recommendation"] = aligned_ref["recommendation"].to_numpy()
    scored["quality_anomaly_score"] = aligned_ref["quality_anomaly_score"].to_numpy(dtype=float)
    scored["low_quality_flag"] = scored["recommendation"].eq("exclude")
    scored["reason"] = aligned_ref["reason"].to_numpy()

    provenance = dict(legacy_res.provenance)
    provenance["schema_version"] = SCHEMA_VERSION
    provenance["method"] = "Spateo-Referee v2.1 (unified 3D prediction residual field + real-Spateo monotone utility)"
    provenance["engine"] = "referee_v21"
    provenance["recommendation_policy"] = {
        "keep": "Keep: no corroborated 3D residual anomaly (retain unmodified for Spateo 3D reconstruction)",
        "review": "Flag: localized lesion (SpatialMask), biological continuity spike (Stage 5 ReinsertionAdvisor), or moderate attenuation",
        "exclude": "Exclude: severe collapse or corroborated multi-dimensional defect predicted to harm downstream Spateo 3D reconstruction",
        "automatic_deletion": False,
    }
    provenance["referee"] = _jsonable(
        {
            **referee_report.provenance,
            "verdict_counts": referee_report.verdict_counts(),
            "effective_aligned": referee_report.effective_aligned,
            "chip_shift_detected": referee_report.chip_shift_detected,
            "prealign": asdict(referee_report.prealign_report),
        }
    )

    return SliceSeriesResult(
        metrics=scored,
        point_samples=legacy_res.point_samples,
        provenance=provenance,
        profiles=legacy_res.profiles,
        profile_genes=legacy_res.profile_genes,
        referee_report=referee_report,
    )


def calculate_slice_quality(
    adata: AnnData,
    *,
    slice_key: Optional[str] = "auto",
    spatial_key: Optional[str] = "auto",
    x_key: Optional[str] = None,
    y_key: Optional[str] = None,
    order_key: Optional[str] = None,
    layer: Optional[str] = "auto",
    celltype_key: Optional[str] = "auto",
    profile_gene_names: Optional[Sequence[str]] = None,
    config: Optional[SliceQCConfig] = None,
    inplace: bool = False,
) -> pd.DataFrame:
    """Calculate pre-alignment slice quality for an in-memory AnnData object.

    Runs **Spateo-Referee v2.1** by default (``SliceQCConfig.engine == "referee_v21"``).
    For pure zero-overhead in-memory execution without legacy descriptive tables, call
    :func:`run_slice_referee` directly. Never mutates observations or coordinates.
    """
    import tempfile

    cfg = config or SliceQCConfig()
    with tempfile.TemporaryDirectory(prefix="spateo_slice_qc_") as tmp:
        path = Path(tmp) / "input.h5ad"
        adata.copy().write_h5ad(path)
        result = scan_h5ad_series(
            [path],
            config=cfg,
            slice_key=slice_key,
            spatial_key=spatial_key,
            x_key=x_key,
            y_key=y_key,
            order_key=order_key,
            layer=layer,
            celltype_key=celltype_key,
            profile_gene_names=profile_gene_names,
        )
    if inplace:
        adata.uns["slice_quality_qc"] = {
            "provenance": _jsonable(result.provenance),
            "slice_calls": _jsonable(
                result.metrics[["slice_id", "quality_anomaly_score", "recommendation", "reason"]].to_dict("records")
            ),
        }
    return result.metrics


def scan_h5ad_collection(
    datasets: Mapping[str, Union[str, Path, Sequence[Union[str, Path]]]],
    *,
    config: Optional[SliceQCConfig] = None,
    dataset_options: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> dict[str, SliceSeriesResult]:
    """Scan multiple independent serial-slice datasets without crossing dataset boundaries."""
    if not isinstance(datasets, Mapping) or not datasets:
        raise ValueError("datasets must be a non-empty mapping of dataset_id to H5AD path(s)")
    options_by_dataset = {str(key).strip(): dict(value) for key, value in (dataset_options or {}).items()}
    dataset_ids = {str(key).strip() for key in datasets}
    unknown = set(options_by_dataset).difference(dataset_ids)
    if unknown:
        raise KeyError(f"dataset_options contains unknown dataset ids: {sorted(unknown)}")
    allowed = {
        "slice_key",
        "spatial_key",
        "x_key",
        "y_key",
        "order_key",
        "layer",
        "celltype_key",
        "profile_gene_names",
        "sort_inputs",
        "config",
    }
    results: dict[str, SliceSeriesResult] = {}
    for raw_dataset_id, raw_paths in datasets.items():
        dataset_id = str(raw_dataset_id).strip()
        if not dataset_id:
            raise ValueError("dataset ids must be non-empty strings")
        if dataset_id in results:
            raise ValueError(f"duplicate dataset id after string normalization: {dataset_id!r}")
        paths = [raw_paths] if isinstance(raw_paths, (str, Path)) else list(raw_paths)
        if not paths:
            raise ValueError(f"dataset {dataset_id!r} has no H5AD inputs")
        opts = dict(options_by_dataset.get(dataset_id, {}))
        unexpected = set(opts).difference(allowed)
        if unexpected:
            raise TypeError(f"unsupported options for dataset {dataset_id!r}: {sorted(unexpected)}")
        dataset_cfg = opts.pop("config", config)
        results[dataset_id] = scan_h5ad_series(paths, config=dataset_cfg or SliceQCConfig(), **opts)
    return results


__all__ = [
    "BUNDLED_MODELS",
    "RESIDUAL_NAMES",
    "SCHEMA_VERSION",
    "AppliedActionsResult",
    "HighConfidencePolicy",
    "PrealignReport",
    "RefereeConfig",
    "RefereeEngine",
    "RefereeReport",
    "RefereeSeriesResult",
    "ReinsertionAdvice",
    "ReviewEvidenceTier",
    "SeriesData",
    "SeriesProfile",
    "SliceData",
    "SliceQCConfig",
    "SliceSeriesResult",
    "SliceVerdict",
    "StatCalibrator",
    "UtilityMLScorer",
    "adata_to_series_data",
    "add_multiscale_exclusion_evidence",
    "apply_high_confidence_policy",
    "apply_referee_actions",
    "audit_review_evidence",
    "calculate_slice_quality",
    "evaluate_paired_simulation",
    "evaluate_slice_calls",
    "get_bundled_model_path",
    "h5ad_to_series_data",
    "report_to_dataframe",
    "run_slice_referee",
    "scan_h5ad_collection",
    "scan_h5ad_series",
    "simulate_slice_quality_artifacts",
    "write_high_confidence_outputs",
    "write_referee_outputs",
    "write_slice_quality_collection_outputs",
    "write_slice_quality_outputs",
]
