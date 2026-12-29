"""Spateo-Referee v2.1: Unified Multi-Scale 3D Prediction Residual Field & Real-Spateo Utility QC."""

__version__ = "2.1.0"

from .actions import AppliedActionsResult, apply_referee_actions
from .anndata_adapter import (
    RefereeSeriesResult,
    adata_to_series_data,
    h5ad_to_series_data,
    report_to_dataframe,
    run_slice_referee,
    write_referee_outputs,
)
from .config import (
    BUNDLED_MODELS,
    RESIDUAL_NAMES,
    PrealignReport,
    RefereeConfig,
    RefereeReport,
    ReinsertionAdvice,
    SeriesProfile,
    SliceVerdict,
    get_bundled_model_path,
)
from .engine import RefereeEngine
from .head_stat import StatCalibrator, fit_stat_calibrator
from .head_utility_ml import UtilityMLScorer, fit_utility_ml_scorer
from .io_profile import (
    SeriesData,
    SliceData,
    load_series_cache,
    profile_series,
    save_series_cache,
)

__all__ = [
    "__version__",
    "BUNDLED_MODELS",
    "RESIDUAL_NAMES",
    "get_bundled_model_path",
    "RefereeConfig",
    "RefereeEngine",
    "RefereeReport",
    "RefereeSeriesResult",
    "AppliedActionsResult",
    "apply_referee_actions",
    "SeriesProfile",
    "PrealignReport",
    "SliceVerdict",
    "ReinsertionAdvice",
    "SeriesData",
    "SliceData",
    "profile_series",
    "save_series_cache",
    "load_series_cache",
    "StatCalibrator",
    "fit_stat_calibrator",
    "UtilityMLScorer",
    "fit_utility_ml_scorer",
    "adata_to_series_data",
    "h5ad_to_series_data",
    "report_to_dataframe",
    "run_slice_referee",
    "write_referee_outputs",
]
