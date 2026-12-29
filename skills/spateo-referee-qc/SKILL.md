---
name: spateo-referee-qc
description: Run Spateo-Referee v2.1 pre-alignment 3D serial-slice quality control and build a single-file interactive offline HTML report (overview, z-trend statistics, and per-slice focus with 12-dim physical residuals, SpatialMask overlay, and Stage 5 reinsertion advice). Use whenever auditing a 3D spatial transcriptomics slice stack before Spateo morpho_align or visualizing Spateo-Referee QC outputs.
---

# Spateo-Referee 3D Slice QC & Interactive Viewer

This skill owns the interactive presentation and workflow orchestration around the
main-line `spateo.preprocessing.referee` (Spateo-Referee v2.1) scientific runtime.
Scientific verdicts are computed strictly in Python by `RefereeEngine` and are never
recomputed in JavaScript.

## Workflow

### Option A: One-command CLI (QC + Interactive HTML Report)

Run directly from a multi-slice `.h5ad` or an ordered list of per-slice `.h5ad` files:

```bash
python -m spateo.preprocessing.referee stack.h5ad \
  -o qc_outputs \
  --head utility_ml \
  --html
```

Outputs written to `qc_outputs/`:
- `referee_verdicts.csv` — per-slice verdicts (`Keep` / `Flag` / `Exclude`), scores, 12-dim residuals, notes
- `referee_report.json` — series profile, Stage 2 O(2) pre-alignment summary, provenance SHA-256
- `referee_spatial_masks.json` — cell-level `SpatialMask` indices for localized lesions
- `referee_display_payload.json` — bounded point samples (≤ 1,200 points/slice) for offline viewing
- `spateo_referee_report.html` — self-contained interactive HTML report

### Option B: Build HTML from an existing QC output directory

```bash
python skills/spateo-referee-qc/scripts/build_referee_viewer.py \
  --input-dir qc_outputs \
  --output qc_outputs/spateo_referee_report.html \
  --title "Mouse E11.5 Heart · Spateo-Referee v2.1"
```

Or run end-to-end directly from H5AD inputs via the viewer script:

```bash
python skills/spateo-referee-qc/scripts/build_referee_viewer.py \
  --h5ad stack.h5ad \
  --output-dir qc_outputs
```

## Report Structure (5 Interactive Tabs)

1. **Overview (总览)**: verdict KPI cards (`Keep` / `Flag` / `Exclude` / `Masked` / `Misordered`),
   Stage 2 rigid O(2) pre-alignment & cross-chip status, short/sparse stack safety advisory,
   and quick action cards linking directly to flagged/excluded slices.
2. **Statistics (统计学趋势)**: interactive SVG z-axis trends for unified damage score (with
   `τ_flag = 0.438` and `τ_excl = 0.551` reference lines), cell count `N`, capture brightness `Q75`,
   and 12-dimensional residual trigger frequency bars. Clicking any slice point jumps to its focus view.
3. **Slice Focus (单张切片聚焦)**: synchronized 3- or 5-slice neighbor Canvas panels (UMI capture,
   red `SpatialMask` lesion overlay, shared or individual coordinate extent), full 12-dim physical
   residual breakdown (`M` / `D` / `E` / `C` domains with explicit `PASS` / `FLAG` / `EXCLUDE` / `SKIP_*`
   status codes), and Stage 5 `ReinsertionAdvice` diagnostics.
4. **All Slices (全切片清单)**: filterable (`Keep` / `Flag` / `Exclude`) and searchable table.
5. **Pipeline & Handoff (流程与下游衔接)**: concise Stage 0–5 summary and copy-ready
   `apply_referee_actions` → `st.align.morpho_align` Python handoff snippet.

## Safe Downstream Handoff to `spateo.align.morpho_align`

After inspecting the interactive HTML report, apply verdicts non-destructively (with automatic
short/sparse stack protection):

```python
import spateo as st

res = st.pp.run_slice_referee(adata, slice_key="slice_id", spatial_key="spatial")
applied = st.pp.apply_referee_actions(
    adata,
    res,
    slice_key="slice_id",
    protect_short_sparse=True,  # safeguards short/sparse stacks (e.g., S <= 16)
    mask_mode="obs_flag",       # records obs['referee_masked'] without deleting cells
    apply_reordering=False,     # set True only after verifying C-Flag suggested_slot
    split_slices=True,
)
# Pass applied.slices directly to Spateo 3D alignment:
# aligned_slices, pis = st.align.morpho_align(models=applied.slices, ...)
```
