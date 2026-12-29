"""One-line CLI entry point for Spateo-Referee v2.1.

Example:
    python -m spateo.preprocessing.referee stack.h5ad -o qc_out --html
    python -m spateo.preprocessing.referee s01.h5ad s02.h5ad s03.h5ad -o qc_out --head utility_ml
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from .actions import apply_referee_actions
from .anndata_adapter import run_slice_referee, write_referee_outputs
from .config import RefereeConfig


def _find_viewer_script() -> Optional[Path]:
    """Locate the companion interactive HTML viewer builder inside skills/ if present."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "skills" / "spateo-referee-qc" / "scripts" / "build_referee_viewer.py"
        if cand.exists():
            return cand
    return None


def _build_html_report(output_dir: Path, title: Optional[str]) -> Optional[Path]:
    script = _find_viewer_script()
    if script is None:
        return None
    spec = importlib.util.spec_from_file_location("_spateo_referee_viewer_cli", script)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out_html = output_dir / "spateo_referee_report.html"
    mod.build_viewer_from_dir(output_dir, out_html, title=title)
    return out_html


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m spateo.preprocessing.referee",
        description="Run Spateo-Referee v2.1 pre-alignment 3D serial-slice quality control.",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One multi-slice .h5ad file or multiple per-slice .h5ad files.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        required=True,
        help="Directory to write referee_verdicts.csv, referee_report.json, masks, and payload.",
    )
    parser.add_argument(
        "--head",
        choices=("utility_ml", "stat_calib", "self_null"),
        default="utility_ml",
        help="Decision head (default: utility_ml bundled v2.1 real-Spateo monotone logistic).",
    )
    parser.add_argument("--slice-key", default="auto", help="obs column containing slice IDs (default: auto).")
    parser.add_argument("--spatial-key", default="auto", help="obsm key for spatial coordinates (default: auto).")
    parser.add_argument("--order-key", default=None, help="Optional obs column for numeric z-ordering.")
    parser.add_argument("--layer", default="auto", help="Expression layer or 'X' (default: auto).")
    parser.add_argument("--celltype-key", default="auto", help="obs column for cell-type annotations (default: auto).")
    parser.add_argument("--chip-key", default="auto", help="obs column for chip/batch IDs (default: auto).")
    parser.add_argument(
        "--no-sort-inputs",
        action="store_true",
        help="Preserve exact CLI file order instead of natural filename sorting.",
    )
    parser.add_argument("--series-id", default=None, help="Optional display name for the series.")
    parser.add_argument("--title", default=None, help="Optional HTML report title.")
    parser.add_argument(
        "--html",
        action="store_true",
        help="Also generate an offline interactive HTML report (requires companion skill script).",
    )
    parser.add_argument(
        "--apply-actions",
        action="store_true",
        help="For single multi-slice H5AD input, also write referee_cleaned.h5ad with safe actions applied.",
    )
    parser.add_argument(
        "--mask-mode",
        choices=("obs_flag", "drop", "none"),
        default="obs_flag",
        help="Mask action when --apply-actions is set (default: obs_flag).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = RefereeConfig(decision_head=args.head)
    inputs: List[str] = list(args.inputs)
    data_arg = inputs[0] if len(inputs) == 1 else inputs

    res = run_slice_referee(
        data_arg,
        slice_key=args.slice_key,
        spatial_key=args.spatial_key,
        order_key=args.order_key,
        layer=args.layer,
        celltype_key=args.celltype_key,
        chip_key=args.chip_key,
        sort_inputs=not args.no_sort_inputs,
        series_id=args.series_id,
        config=cfg,
    )
    out_dir = Path(args.output_dir).expanduser().resolve()
    outputs = write_referee_outputs(res, out_dir, write_masks=True, write_display_payload=True)

    if args.html:
        html_path = _build_html_report(out_dir, title=args.title)
        if html_path is not None:
            outputs["html_report"] = str(html_path)
        else:
            print(
                "Warning: companion viewer script skills/spateo-referee-qc/scripts/build_referee_viewer.py not found.",
                file=sys.stderr,
            )

    if args.apply_actions:
        if len(inputs) != 1:
            print("Warning: --apply-actions currently supports single multi-slice H5AD input.", file=sys.stderr)
        else:
            from anndata import read_h5ad

            adata = read_h5ad(inputs[0])
            applied = apply_referee_actions(
                adata,
                res,
                slice_key=args.slice_key,
                spatial_key=args.spatial_key,
                order_key=args.order_key,
                mask_mode=args.mask_mode,
                split_slices=False,
            )
            cleaned_path = out_dir / "referee_cleaned.h5ad"
            applied.adata.write_h5ad(cleaned_path)
            outputs["cleaned_h5ad"] = str(cleaned_path)
            outputs["actions_summary"] = applied.summary

    summary = {
        "series_id": res.report.series_id,
        "decision_head": args.head,
        "n_slices": len(res.metrics),
        "verdict_counts": res.report.verdict_counts(),
        "effective_aligned": res.report.effective_aligned,
        "outputs": outputs,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
