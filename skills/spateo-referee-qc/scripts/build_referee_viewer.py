"""Build a single-file offline interactive HTML report from Spateo-Referee v2.1 outputs.

Supports two modes:
  1. Render from an existing ``write_referee_outputs`` directory containing
     ``referee_display_payload.json`` (zero scientific recomputation).
  2. Run ``run_slice_referee`` directly on one or more ``.h5ad`` files and render the report.

Example:
    python skills/spateo-referee-qc/scripts/build_referee_viewer.py \
        --input-dir qc_out --output qc_out/spateo_referee_report.html
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

_HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__PAGE_TITLE__</title>
<style>
:root{
  --bg:#f5f7fb;--surface:#ffffff;--ink:#162032;--muted:#5c6b82;--line:#dbe2ec;
  --navy:#132a47;--blue:#2563eb;--cyan:#0891b2;--green:#15803d;--amber:#d97706;
  --red:#dc2626;--plot:#081220;--soft-green:#eefbf3;--soft-amber:#fffbeb;--soft-red:#fef2f2;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",Arial,sans-serif}
header{background:linear-gradient(125deg,#102542,#1f5182);color:#fff;padding:22px clamp(16px,4vw,48px)}
header h1{margin:0 0 6px;font-size:24px;font-weight:700}
header p{margin:0;color:#d6e5f5;font-size:13px}
.wrap{width:min(1480px,100%);margin:auto;padding:16px clamp(12px,3vw,32px) 40px}
.tabs{display:flex;gap:4px;overflow-x:auto;border-bottom:1px solid var(--line);margin-bottom:16px}
.tab{border:0;background:transparent;color:var(--muted);padding:10px 16px;font:inherit;cursor:pointer;white-space:nowrap;border-bottom:3px solid transparent;font-weight:500}
.tab[aria-selected="true"]{color:var(--blue);border-bottom-color:var(--blue);font-weight:700}
.panel{display:none}.panel.active{display:block}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-bottom:16px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:13px 15px}
.card .k{font-size:12px;color:var(--muted);margin-bottom:3px}
.card b{font-size:22px;display:block;line-height:1.2}
.card.keep b{color:var(--green)}.card.flag b{color:var(--amber)}.card.excl b{color:var(--red)}
.section{background:var(--surface);border:1px solid var(--line);border-radius:11px;padding:16px;margin-bottom:14px}
h2{font-size:17px;margin:0 0 10px}h3{font-size:14px;margin:0 0 8px}
.muted{color:var(--muted);font-size:13px}
.badge{display:inline-block;border-radius:999px;padding:2px 9px;font-size:11px;font-weight:700;color:#fff;letter-spacing:.02em}
.b-Keep,.b-PASS{background:var(--green)}.b-Flag,.b-FLAG{background:var(--amber)}.b-Exclude,.b-EXCLUDE{background:var(--red)}
.b-SKIP,.b-INFO,.b-ENDPOINT_EXEMPT{background:#64748b}
.alert{border-radius:9px;padding:11px 14px;margin-bottom:14px;font-size:13px;border-left:4px solid var(--amber);background:var(--soft-amber);color:#7c2d12}
.alert.ok{border-left-color:var(--green);background:var(--soft-green);color:#14532d}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}
.action-item{display:flex;justify-content:space-between;align-items:flex-start;gap:10px;border-top:1px solid var(--line);padding:10px 4px;cursor:pointer}
.action-item:first-child{border-top:0}
.action-item:hover{background:#f4f8ff}
.toolbar{display:flex;align-items:flex-end;gap:10px;flex-wrap:wrap;margin-bottom:12px}
.field{display:grid;gap:4px;font-size:12px;color:var(--muted)}
select,input,button.btn{font:inherit;border:1px solid #c6d1e0;border-radius:7px;padding:6px 10px;background:#fff;color:var(--ink)}
button.btn{cursor:pointer;font-weight:600}
button.btn:hover{background:#eef4ff;border-color:#94b0de}
.plots{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:12px}
.plot-box{border:1px solid var(--line);border-radius:9px;padding:12px;background:#fcfdff}
.plot-box svg{width:100%;height:215px;display:block}
.window{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px}
.slice-card{min-width:0}
.slice-card canvas{width:100%;aspect-ratio:1.35/1;display:block;background:var(--plot);border-radius:8px;border:2px solid transparent}
.slice-card.focal canvas{border-color:#38bdf8;box-shadow:0 0 0 2px rgba(56,189,248,.25)}
.slice-cap{text-align:center;font-size:12px;color:var(--muted);margin-top:5px}
.slice-cap.focal{color:var(--ink);font-weight:700}
.legend{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-top:10px;font-size:12px;color:var(--muted)}
.ramp{width:180px;height:9px;border-radius:999px;background:linear-gradient(90deg,#1d3573,#0ea5c6,#facc15,#f97316)}
.dot-key i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px;vertical-align:-1px}
.reason-box{border-radius:9px;padding:11px 14px;margin-bottom:12px;border-left:4px solid var(--green);background:var(--soft-green)}
.reason-box.Flag{border-left-color:var(--amber);background:var(--soft-amber)}
.reason-box.Exclude{border-left-color:var(--red);background:var(--soft-red)}
.res-grid{display:grid;gap:7px}
.res-row{display:grid;grid-template-columns:155px 42px 1fr 56px 128px;gap:8px;align-items:center;font-size:12px}
.res-track{height:10px;background:#e6ecf4;border-radius:999px;overflow:hidden}
.res-track i{display:block;height:100%;background:var(--blue);border-radius:999px}
.res-track i.FLAG{background:var(--amber)}.res-track i.EXCLUDE{background:var(--red)}.res-track i.SKIP{background:#cbd5e1}
.freq-row{display:grid;grid-template-columns:165px 1fr 58px;gap:10px;align-items:center;padding:4px 0;font-size:12px}
.table-wrap{overflow:auto;max-height:620px}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{background:#eef3f9;position:sticky;top:0;z-index:1}
td.num{text-align:right;font-variant-numeric:tabular-nums}
tbody tr{cursor:pointer}tbody tr:hover{background:#f1f6fe}
pre{background:#0f172a;color:#e2e8f0;padding:13px;border-radius:9px;overflow:auto;font-size:12px;line-height:1.5}
@media(max-width:780px){
  .res-row{grid-template-columns:125px 32px 1fr 48px 92px}
  .plots{grid-template-columns:1fr}
}
</style>
</head>
<body>
<header>
  <h1 id="hdrTitle">Spateo-Referee v2.1 · 3D Serial-Slice Quality Report</h1>
  <p id="hdrSub">Offline interactive quality control report · non-destructive scientific verdicts · no JavaScript rescoring</p>
</header>
<main class="wrap">
  <nav class="tabs" role="tablist">
    <button class="tab" data-tab="overview" aria-selected="true">Overview 总览</button>
    <button class="tab" data-tab="stats" aria-selected="false">Statistics 统计趋势</button>
    <button class="tab" data-tab="focus" aria-selected="false">Slice Focus 单片聚焦</button>
    <button class="tab" data-tab="table" aria-selected="false">All Slices 全切片清单</button>
    <button class="tab" data-tab="guide" aria-selected="false">Pipeline &amp; Handoff 流程说明</button>
  </nav>

  <section id="tab-overview" class="panel active">
    <div id="advisoryBanner"></div>
    <div id="kpiCards" class="cards"></div>
    <div class="grid2">
      <div class="section">
        <h2>Excluded &amp; Flagged Slices 需重点关注切片</h2>
        <p class="muted">点击任意切片行可直接跳转至「单片聚焦」查看邻片空间对比、12 维残差与局部病灶 Mask。</p>
        <div id="attentionList"></div>
      </div>
      <div class="section">
        <h2>Series Profile &amp; Provenance 模态体检与溯源</h2>
        <div id="profileMeta"></div>
        <div style="margin-top:12px;display:flex;gap:8px;flex-wrap:wrap">
          <button class="btn" id="btnDownloadCsv">导出 Verdicts CSV</button>
          <button class="btn" id="btnDownloadJson">导出 Report JSON</button>
        </div>
      </div>
    </div>
  </section>

  <section id="tab-stats" class="panel">
    <div class="section">
      <h2>Per-Slice Z-Axis Trends 沿 Z 轴质量趋势</h2>
      <p class="muted">绿点 = Keep，橙点 = Flag（局部遮罩/轻中度衰减/错层提示），红方块 = Exclude。点击任意切片数据点即可跳转聚焦。</p>
      <div id="trendPlots" class="plots"></div>
    </div>
    <div class="section">
      <h2>12-Dim Residual Trigger Breakdown 12 维残差触发频次</h2>
      <p class="muted">统计在 Flag/Exclude 切片中各无量纲物理残差通道被标记为 FLAG 或 EXCLUDE 的切片数。</p>
      <div id="freqChart"></div>
    </div>
  </section>

  <section id="tab-focus" class="panel">
    <div class="section">
      <h2>Focused Slice Inspection 单张切片质控详情</h2>
      <div class="toolbar">
        <label class="field">聚焦切片 Focal Slice
          <select id="sliceSelect"></select>
        </label>
        <button class="btn" id="btnPrev">← 上一片</button>
        <button class="btn" id="btnNext">下一片 →</button>
        <label class="field">邻片窗口 Window
          <select id="winSelect">
            <option value="3">3 连续片 (t-1 .. t+1)</option>
            <option value="5" selected>5 连续片 (t-2 .. t+2)</option>
          </select>
        </label>
        <label class="field">着色模式 Color Mode
          <select id="colorSelect">
            <option value="umi">UMI Capture + SpatialMask 红区</option>
            <option value="mask">纯 Mask 对比（正常青 / 病灶红）</option>
          </select>
        </label>
        <label class="field">视野范围 Extent
          <select id="extentSelect">
            <option value="shared">窗口统一坐标范围</option>
            <option value="individual">单片自适应缩放</option>
          </select>
        </label>
      </div>
      <div id="focusReason" class="reason-box"></div>
      <div id="reinsertionCard"></div>
      <div id="sliceWindow" class="window"></div>
      <div class="legend">
        <span>低捕获</span><span class="ramp"></span><span>高捕获 (log1p UMI)</span>
        <span class="dot-key"><i style="background:#ef4444"></i>SpatialMask 局部病灶区</span>
        <span class="dot-key"><i style="background:#38bdf8"></i>当前聚焦片边框</span>
      </div>
    </div>
    <div class="section">
      <h2>12-Dimensional Physical Residual Profile 12 维无量纲物理残差</h2>
      <p class="muted">数值越大表示相对健康邻片/全局 Siegel 趋势偏离越严重（0 = 符合健康预期；不适用模态显式标注 SKIP_*）。</p>
      <div id="residualBars" class="res-grid"></div>
    </div>
  </section>

  <section id="tab-table" class="panel">
    <div class="section">
      <h2>All Slices Summary 全切片判定表</h2>
      <div class="toolbar">
        <label class="field">裁决筛选 Verdict
          <select id="filterVerdict">
            <option value="ALL">全部 All</option>
            <option value="Exclude">仅 Exclude</option>
            <option value="Flag">仅 Flag</option>
            <option value="Keep">仅 Keep</option>
          </select>
        </label>
        <label class="field">搜索切片名 / 原因 Search
          <input id="searchSlice" placeholder="输入切片 ID 或关键词...">
        </label>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th><th>Slice ID</th><th>Verdict</th><th>Score</th><th>Dim</th>
              <th>Cells N</th><th>Q75 UMI</th><th>Mask %</th><th>Reinsertion</th><th>Reason</th>
            </tr>
          </thead>
          <tbody id="allRows"></tbody>
        </table>
      </div>
    </div>
  </section>

  <section id="tab-guide" class="panel">
    <div class="grid2">
      <div class="section">
        <h2>Spateo-Referee v2.1 6-Stage Pipeline</h2>
        <p class="muted"><strong>Stage 0 · 模态体检：</strong>识别 raw_counts / log_norm / missing、有效标签数、原始对齐度（IoU ≥ 0.70）、规则晶格、Δz 与芯片边界。</p>
        <p class="muted"><strong>Stage 1–2 · 粗筛 + 纯刚体 O(2) 旋正：</strong>隔离极端废片防断链，72 姿态粗扫 + Kabsch SVD 严格零形变旋正（含孤立旋转片救回）。</p>
        <p class="muted"><strong>Stage 3 · 双池剥离 + Siegel 50% 趋势：</strong>几何池 2 轮冻结 + 表达池最多 6 轮剥洋葱，保护器官首尾自然收窄，输出 12 维无量纲物理残差与细胞级 SpatialMask。</p>
        <p class="muted"><strong>Stage 4–5 · 真实 Spateo 单调逻辑回归 + 重排建议：</strong>基于 644 轮真实 <code>morpho_align</code> 3D 损益冻结 16 参数非负权重（τ_flag = 0.438, τ_excl = 0.551）；C-Flag 切片自动走 Stage 5 区分错层好片与异源污染。</p>
      </div>
      <div class="section">
        <h2>Downstream Handoff to <code>st.align.morpho_align</code></h2>
        <p class="muted">经人工复核本报告后，可通过 <code>apply_referee_actions</code> 安全落地并送入 Spateo 3D 配准（内置极短/过疏卷保护）：</p>
        <pre>import spateo as st

res = st.pp.run_slice_referee(adata, slice_key="slice_id", spatial_key="spatial")
applied = st.pp.apply_referee_actions(
    adata,
    res,
    slice_key="slice_id",
    protect_short_sparse=True,
    mask_mode="obs_flag",
    apply_reordering=False,
    split_slices=True,
)
# aligned, pis = st.align.morpho_align(models=applied.slices, ...)</pre>
      </div>
    </div>
  </section>
</main>

<script id="referee-payload" type="application/json">__PAYLOAD_JSON__</script>
<script>
(function(){
  const P = JSON.parse(document.getElementById("referee-payload").textContent);
  const RECORDS = P.records || [];
  const POINTS = P.point_samples || {};
  const RES_META = {
    r_cap_glob:     ["E", "邻片捕获衰减"],
    r_cap_trend:    ["E", "全局捕获趋势掉坑"],
    r_cap_loc:      ["E", "局部低捕获暗斑"],
    r_dens_glob:    ["D", "邻片核密度衰减"],
    r_dens_trend:   ["D", "全局密度趋势掉坑"],
    r_thin_loc:     ["D", "局部稀疏区(Mask)"],
    r_miss_or_area: ["M", "组织缺损/面积骤降"],
    r_area_trend:   ["M", "全局面积趋势掉坑"],
    r_hole_iso:     ["M", "新增孤立穿孔(Mask)"],
    r_frag:         ["M", "组织碎裂度增量"],
    r_hole_tot:     ["M", "总孔洞比例增量"],
    r_cont_spike:   ["C", "生物连续性V字尖刺"]
  };
  const RES_KEYS = P.residual_names || Object.keys(RES_META);

  // Header
  if (P.report_title) document.getElementById("hdrTitle").textContent = P.report_title;
  document.getElementById("hdrSub").textContent =
    `Series: ${P.series_id} · Head: ${P.provenance.decision_head || "utility_ml"} · ` +
    `Version: ${P.provenance.package_version || "2.1.0"} · ` +
    `Runtime: ${P.provenance.runtime_sec ?? "-"}s · Slices: ${RECORDS.length}`;

  // Tabs
  function switchTab(name){
    document.querySelectorAll(".tab").forEach(b => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
    document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + name));
  }
  document.querySelectorAll(".tab").forEach(b => b.addEventListener("click", () => switchTab(b.dataset.tab)));

  function jumpToSlice(idx){
    const sel = document.getElementById("sliceSelect");
    sel.value = String(idx);
    renderFocus(idx);
    switchTab("focus");
  }

  // Overview
  const vc = P.verdict_counts || {Keep:0, Flag:0, Exclude:0};
  const nMasked = RECORDS.filter(r => r.n_masked_cells > 0).length;
  const nMisord = RECORDS.filter(r => r.reinsertion && r.reinsertion.classification === "LIKELY_MISORDERED").length;
  const exclFrac = RECORDS.length ? (vc.Exclude || 0) / RECORDS.length : 0;
  const isShortSparse = RECORDS.length <= 16 || !P.provenance.effective_aligned;

  const advEl = document.getElementById("advisoryBanner");
  if (isShortSparse && exclFrac > 0.25) {
    advEl.innerHTML = `<div class="alert"><strong>短/疏序列安全提醒：</strong>当前序列共 ${RECORDS.length} 片（对齐状态：${P.provenance.effective_aligned ? "已对齐" : "未对齐/降级模式"}），建议 Exclude 比例达 ${(exclFrac*100).toFixed(1)}%。下游执行 <code>apply_referee_actions(..., protect_short_sparse=True)</code> 将自动限制非灾难性删片比例，优先转为 Flag+Mask 以免拉大物理 Δz 跨度。</div>`;
  } else {
    advEl.innerHTML = `<div class="alert ok"><strong>质控完成：</strong>共评估 ${RECORDS.length} 张切片 — Keep ${vc.Keep||0}，Flag ${vc.Flag||0}，Exclude ${vc.Exclude||0}。本报告为非破坏性审阅视图，原数据零修改。</div>`;
  }

  const kpis = [
    ["总切片数 Slices", RECORDS.length, ""],
    ["保留 Keep", vc.Keep || 0, "keep"],
    ["警告/遮罩 Flag", vc.Flag || 0, "flag"],
    ["建议剔除 Exclude", vc.Exclude || 0, "excl"],
    ["含病灶 Mask 片数", nMasked, nMasked ? "flag" : ""],
    ["疑似错层 C-Flag", nMisord, nMisord ? "flag" : ""],
    ["空间对齐模式", P.provenance.effective_aligned ? "2D Aligned" : "Coord-Inv", ""],
    ["表达模态 Mode", P.profile.expr_scale_mode || "-", ""]
  ];
  document.getElementById("kpiCards").innerHTML = kpis.map(([k,v,cls]) =>
    `<div class="card ${cls}"><div class="k">${k}</div><b>${v}</b></div>`
  ).join("");

  const attn = RECORDS.filter(r => r.verdict !== "Keep");
  const attnEl = document.getElementById("attentionList");
  if (!attn.length) {
    attnEl.innerHTML = `<p class="muted">全部切片均为 Keep，未检出需要干预的异常切片。</p>`;
  } else {
    attnEl.innerHTML = attn.map(r => `
      <div class="action-item" data-idx="${r.slice_idx}">
        <div>
          <strong>#${r.slice_idx} ${r.slice_id}</strong>
          <span class="badge b-${r.verdict}">${r.verdict}</span>
          <span class="muted">dim=${r.primary_dimension} · score=${r.damage_score.toFixed(3)}</span>
          <div class="muted" style="margin-top:3px">${r.reason}</div>
        </div>
        <span class="muted">查看 →</span>
      </div>
    `).join("");
    attnEl.querySelectorAll(".action-item").forEach(el =>
      el.addEventListener("click", () => jumpToSlice(Number(el.dataset.idx)))
    );
  }

  const pr = P.prealign_report || {};
  const metaRows = [
    ["决策头 Decision Head", P.provenance.decision_head || "utility_ml"],
    ["模型/标尺 SHA-256", (P.provenance.ml_scorer_sha256 || P.provenance.calibrator_sha256 || "self_null").slice(0, 16) + "..."],
    ["原始对齐度 IoU", (P.profile.median_adj_iou_raw ?? 0).toFixed(3) + (P.profile.is_aligned_raw ? " (已对齐)" : " (未对齐)")],
    ["Stage 2 O(2) 预对齐", pr.attempted ? `${pr.accepted ? "通过" : "回退"} (${(pr.median_adj_iou_before||0).toFixed(3)} → ${(pr.median_adj_iou_after||0).toFixed(3)}, 正交误差 ${(pr.max_orthogonality_err||0).toExponential(1)})` : "无需整卷重排"],
    ["孤立旋转片救回", (pr.recovered_isolated_slices && pr.recovered_isolated_slices.length) ? pr.recovered_isolated_slices.join(", ") : "无"],
    ["多芯片台阶检测", P.provenance.chip_shift_detected ? "检测到跨芯片批次台阶（已自动补偿防误删）" : "未触发"],
    ["有效细胞类型数", P.profile.n_labels_eff ?? 0],
    ["中位细胞数 / Q75 UMI", `${Math.round(P.profile.median_cells || 0)} / ${Math.round(P.profile.median_q75_umi || 0)}`]
  ];
  document.getElementById("profileMeta").innerHTML = `<table><tbody>` +
    metaRows.map(([k,v]) => `<tr><th style="width:42%">${k}</th><td>${v}</td></tr>`).join("") +
    `</tbody></table>`;

  // CSV / JSON downloads
  function triggerDownload(filename, content, mime){
    const blob = new Blob([content], {type: mime});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  document.getElementById("btnDownloadCsv").addEventListener("click", () => {
    const cols = ["slice_idx","slice_id","z","verdict","damage_score","primary_dimension","n_cells","q75_umi","mask_frac","reason"];
    const lines = [cols.join(",")].concat(RECORDS.map(r => cols.map(c => JSON.stringify(r[c] ?? "")).join(",")));
    triggerDownload(`${P.series_id}_referee_verdicts.csv`, lines.join("\n"), "text/csv;charset=utf-8");
  });
  document.getElementById("btnDownloadJson").addEventListener("click", () => {
    triggerDownload(`${P.series_id}_referee_report.json`, JSON.stringify({series_id:P.series_id,provenance:P.provenance,profile:P.profile,verdict_counts:P.verdict_counts,records:RECORDS}, null, 2), "application/json");
  });

  // Statistics SVG trend plots
  function renderTrendSvg(title, accessor, opts={}){
    const vals = RECORDS.map(r => accessor(r));
    const finite = vals.filter(v => v !== null && v !== undefined && Number.isFinite(v));
    if (!finite.length) return `<div class="plot-box"><h3>${title}</h3><p class="muted">当前模态无该指标数据。</p></div>`;
    const W = 520, H = 205, PL = 46, PR = 16, PT = 16, PB = 28;
    const minV = opts.minY !== undefined ? opts.minY : Math.min(...finite) * 0.92;
    const maxV = opts.maxY !== undefined ? opts.maxY : Math.max(...finite, 1e-6) * 1.08;
    const span = Math.max(maxV - minV, 1e-6);
    const xOf = i => PL + (RECORDS.length <= 1 ? (W-PL-PR)/2 : (i/(RECORDS.length-1))*(W-PL-PR));
    const yOf = v => PT + (1 - (v - minV)/span)*(H-PT-PB);

    let pathD = "";
    vals.forEach((v, i) => {
      if (v === null || v === undefined || !Number.isFinite(v)) return;
      pathD += (pathD ? " L " : "M ") + `${xOf(i).toFixed(1)} ${yOf(v).toFixed(1)}`;
    });

    let guides = "";
    (opts.thresholds || []).forEach(([tv, col, lbl]) => {
      if (tv >= minV && tv <= maxV) {
        const yy = yOf(tv).toFixed(1);
        guides += `<line x1="${PL}" y1="${yy}" x2="${W-PR}" y2="${yy}" stroke="${col}" stroke-dasharray="4 3" stroke-width="1.3"/>`;
        guides += `<text x="${W-PR-2}" y="${Number(yy)-3}" text-anchor="end" font-size="10" fill="${col}">${lbl}</text>`;
      }
    });

    const dots = RECORDS.map((r, i) => {
      const v = vals[i];
      if (v === null || v === undefined || !Number.isFinite(v)) return "";
      const cx = xOf(i).toFixed(1), cy = yOf(v).toFixed(1);
      const col = r.verdict === "Exclude" ? "#dc2626" : (r.verdict === "Flag" ? "#d97706" : "#15803d");
      const shape = r.verdict === "Exclude"
        ? `<rect x="${Number(cx)-4.5}" y="${Number(cy)-4.5}" width="9" height="9" fill="${col}" stroke="#fff" stroke-width="1"/>`
        : `<circle cx="${cx}" cy="${cy}" r="${r.verdict==='Flag'?4.5:3.5}" fill="${col}" stroke="#fff" stroke-width="1"/>`;
      return `<g class="pt" data-idx="${i}" style="cursor:pointer"><title>#${i} ${r.slice_id}: ${v.toFixed(3)} (${r.verdict})</title>${shape}</g>`;
    }).join("");

    return `<div class="plot-box"><h3>${title}</h3>
      <svg viewBox="0 0 ${W} ${H}">
        <line x1="${PL}" y1="${H-PB}" x2="${W-PR}" y2="${H-PB}" stroke="#cbd5e1"/>
        <line x1="${PL}" y1="${PT}" x2="${PL}" y2="${H-PB}" stroke="#cbd5e1"/>
        <text x="${PL-6}" y="${PT+4}" text-anchor="end" font-size="10" fill="#64748b">${maxV.toFixed(maxV>=10?0:2)}</text>
        <text x="${PL-6}" y="${H-PB}" text-anchor="end" font-size="10" fill="#64748b">${minV.toFixed(maxV>=10?0:2)}</text>
        <text x="${PL}" y="${H-8}" font-size="10" fill="#64748b">#0</text>
        <text x="${W-PR}" y="${H-8}" text-anchor="end" font-size="10" fill="#64748b">#${Math.max(RECORDS.length-1,0)}</text>
        ${guides}
        <path d="${pathD}" fill="none" stroke="#3b82f6" stroke-width="1.8" opacity="0.85"/>
        ${dots}
      </svg></div>`;
  }

  const trendEl = document.getElementById("trendPlots");
  trendEl.innerHTML = [
    renderTrendSvg("Unified Damage Score 风险分 (0–1)", r => r.damage_score, {
      minY: 0, maxY: 1.02,
      thresholds: [[0.438, "#d97706", "τ_flag 0.438"], [0.551, "#dc2626", "τ_excl 0.551"]]
    }),
    renderTrendSvg("Cells / Spots per Slice 细胞数 N", r => r.n_cells, {minY: 0}),
    renderTrendSvg("Capture Brightness 捕获亮度 Q75 UMI", r => r.q75_umi, {minY: 0}),
    renderTrendSvg("Max Physical Residual 最大物理残差", r => Math.max(0, ...RES_KEYS.map(k => r.residuals[k] || 0)), {minY: 0})
  ].join("");
  trendEl.querySelectorAll(".pt").forEach(el =>
    el.addEventListener("click", () => jumpToSlice(Number(el.dataset.idx)))
  );

  // Trigger frequency chart
  const counts = RES_KEYS.map(k => {
    const hits = RECORDS.filter(r => ["FLAG","EXCLUDE"].includes(r.status_codes[k]));
    return [k, hits.length, hits.length ? hits[0].slice_idx : -1];
  }).sort((a,b) => b[1] - a[1]);
  const maxC = Math.max(1, ...counts.map(x => x[1]));
  document.getElementById("freqChart").innerHTML = counts.map(([k, c, firstIdx]) => {
    const [dom, zh] = RES_META[k] || ["?", k];
    const pct = (c / maxC) * 100;
    return `<div class="freq-row" style="${firstIdx>=0?'cursor:pointer':''}" data-idx="${firstIdx}">
      <div><strong>[${dom}] ${k}</strong><div class="muted" style="font-size:11px">${zh}</div></div>
      <div class="res-track"><i style="width:${pct.toFixed(1)}%;background:${c? '#dc2626':'#cbd5e1'}"></i></div>
      <div style="text-align:right;font-weight:700;color:${c?'#dc2626':'#94a3b8'}">${c} / ${RECORDS.length}</div>
    </div>`;
  }).join("");
  document.querySelectorAll("#freqChart .freq-row").forEach(el => {
    const idx = Number(el.dataset.idx);
    if (idx >= 0) el.addEventListener("click", () => jumpToSlice(idx));
  });

  // Slice Focus
  const sliceSelect = document.getElementById("sliceSelect");
  sliceSelect.innerHTML = RECORDS.map(r =>
    `<option value="${r.slice_idx}">#${r.slice_idx} ${r.slice_id} [${r.verdict} · ${r.damage_score.toFixed(3)}]</option>`
  ).join("");

  function viridisColor(t){
    const stops = [[29,53,115],[14,165,198],[250,204,21],[249,115,22]];
    const x = Math.max(0, Math.min(1, t)) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(x));
    const f = x - i;
    const c = [0,1,2].map(k => Math.round(stops[i][k] + f*(stops[i+1][k] - stops[i][k])));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }

  function renderCanvas(canvas, sample, bbox, colorMode, umiRange){
    const ctx = canvas.getContext("2d");
    const W = canvas.width = 360, H = canvas.height = 266;
    ctx.fillStyle = "#081220";
    ctx.fillRect(0, 0, W, H);
    if (!sample || !sample.x || !sample.x.length) {
      ctx.fillStyle = "#94a3b8"; ctx.font = "13px sans-serif";
      ctx.fillText("No spatial points", 120, 136);
      return;
    }
    const pad = 16;
    const dx = Math.max(bbox.maxX - bbox.minX, 1e-6);
    const dy = Math.max(bbox.maxY - bbox.minY, 1e-6);
    const scale = Math.min((W - 2*pad)/dx, (H - 2*pad)/dy);
    const ox = (W - dx*scale)/2 - bbox.minX*scale;
    const oy = (H - dy*scale)/2 - bbox.minY*scale;
    const n = sample.x.length;
    const rad = n > 700 ? 1.8 : (n > 250 ? 2.3 : 3.0);

    for (let i = 0; i < n; i++) {
      const px = sample.x[i]*scale + ox;
      const py = H - (sample.y[i]*scale + oy);
      const isM = sample.masked && sample.masked[i] === 1;
      if (isM) {
        ctx.fillStyle = "#ef4444";
      } else if (colorMode === "umi" && sample.log_umi) {
        const t = (sample.log_umi[i] - umiRange[0]) / Math.max(umiRange[1] - umiRange[0], 1e-6);
        ctx.fillStyle = viridisColor(t);
      } else {
        ctx.fillStyle = "#38bdf8";
      }
      ctx.fillRect(px - rad*0.5, py - rad*0.5, rad, rad);
    }
  }

  function renderFocus(idx){
    if (!RECORDS.length) return;
    idx = Math.max(0, Math.min(RECORDS.length - 1, idx));
    sliceSelect.value = String(idx);
    const r = RECORDS[idx];
    const winN = Number(document.getElementById("winSelect").value);
    const colorMode = document.getElementById("colorSelect").value;
    const extentMode = document.getElementById("extentSelect").value;

    const reasonEl = document.getElementById("focusReason");
    reasonEl.className = `reason-box ${r.verdict}`;
    reasonEl.innerHTML = `<strong>#${r.slice_idx} ${r.slice_id}</strong> &nbsp;<span class="badge b-${r.verdict}">${r.verdict}</span>
      &nbsp; Score = <strong>${r.damage_score.toFixed(3)}</strong> · Primary = <strong>${r.primary_dimension}</strong>
      · N = ${r.n_cells} · Q75 UMI = ${r.q75_umi !== null ? r.q75_umi.toFixed(1) : "N/A"} · Mask = ${(r.mask_frac*100).toFixed(1)}%
      <div style="margin-top:5px">${r.reason}</div>`;

    const rcEl = document.getElementById("reinsertionCard");
    if (r.reinsertion) {
      const a = r.reinsertion;
      rcEl.innerHTML = `<div class="alert"><strong>Stage 5 重排建议器（C-Flag）：</strong>分类 <strong>${a.classification}</strong> · 建议槽位 <strong>${a.suggested_slot !== null ? "#" + a.suggested_slot : "无匹配槽位"}</strong> · 愈合比 heal=${a.heal_ratio.toFixed(3)} · 能量下降 ΔE=${(a.energy_drop_rel*100).toFixed(1)}%</div>`;
    } else {
      rcEl.innerHTML = "";
    }

    const half = Math.floor(winN / 2);
    const start = Math.max(0, Math.min(RECORDS.length - winN, idx - half));
    const indices = [];
    for (let k = start; k < Math.min(RECORDS.length, start + winN); k++) indices.push(k);

    // Shared bbox & UMI scale across window
    let sharedBbox = {minX:Infinity, maxX:-Infinity, minY:Infinity, maxY:-Infinity};
    const umiVals = [];
    indices.forEach(k => {
      const s = POINTS[RECORDS[k].slice_id];
      if (!s || !s.x || !s.x.length) return;
      for (let i = 0; i < s.x.length; i++) {
        if (s.x[i] < sharedBbox.minX) sharedBbox.minX = s.x[i];
        if (s.x[i] > sharedBbox.maxX) sharedBbox.maxX = s.x[i];
        if (s.y[i] < sharedBbox.minY) sharedBbox.minY = s.y[i];
        if (s.y[i] > sharedBbox.maxY) sharedBbox.maxY = s.y[i];
      }
      if (s.log_umi) s.log_umi.forEach(v => umiVals.push(v));
    });
    umiVals.sort((a,b) => a - b);
    const umiRange = umiVals.length
      ? [umiVals[Math.floor(umiVals.length*0.04)], umiVals[Math.floor(umiVals.length*0.96)]]
      : [0, 1];

    const winEl = document.getElementById("sliceWindow");
    winEl.innerHTML = indices.map(k => {
      const rk = RECORDS[k];
      const isF = k === idx;
      return `<div class="slice-card ${isF?'focal':''}">
        <canvas id="cv-${k}"></canvas>
        <div class="slice-cap ${isF?'focal':''}">#${k} ${rk.slice_id} <span class="badge b-${rk.verdict}">${rk.verdict}</span><br>N=${rk.n_cells} · s=${rk.damage_score.toFixed(2)}</div>
      </div>`;
    }).join("");

    indices.forEach(k => {
      const s = POINTS[RECORDS[k].slice_id];
      let bb = sharedBbox;
      if (extentMode === "individual" && s && s.x && s.x.length) {
        bb = {minX:Math.min(...s.x), maxX:Math.max(...s.x), minY:Math.min(...s.y), maxY:Math.max(...s.y)};
      }
      renderCanvas(document.getElementById(`cv-${k}`), s, bb, colorMode, umiRange);
    });

    // 12-dim residual bars
    document.getElementById("residualBars").innerHTML = RES_KEYS.map(k => {
      const [dom, zh] = RES_META[k] || ["?", k];
      const val = r.residuals[k] || 0;
      const st = r.status_codes[k] || "PASS";
      const stCls = st.startsWith("SKIP") || st === "ENDPOINT_EXEMPT" ? "SKIP" : st;
      const pct = Math.min(100, (val / 3.0) * 100);
      return `<div class="res-row">
        <div><strong>${k}</strong><div class="muted" style="font-size:11px">${zh}</div></div>
        <div style="text-align:center;font-weight:700;color:#475569">${dom}</div>
        <div class="res-track"><i class="${stCls}" style="width:${pct.toFixed(1)}%"></i></div>
        <div class="num">${val.toFixed(3)}</div>
        <div><span class="badge b-${stCls}">${st}</span></div>
      </div>`;
    }).join("");
  }

  sliceSelect.addEventListener("change", () => renderFocus(Number(sliceSelect.value)));
  document.getElementById("winSelect").addEventListener("change", () => renderFocus(Number(sliceSelect.value)));
  document.getElementById("colorSelect").addEventListener("change", () => renderFocus(Number(sliceSelect.value)));
  document.getElementById("extentSelect").addEventListener("change", () => renderFocus(Number(sliceSelect.value)));
  document.getElementById("btnPrev").addEventListener("click", () => renderFocus(Number(sliceSelect.value) - 1));
  document.getElementById("btnNext").addEventListener("click", () => renderFocus(Number(sliceSelect.value) + 1));

  // Table
  function renderTable(){
    const fv = document.getElementById("filterVerdict").value;
    const q = document.getElementById("searchSlice").value.trim().toLowerCase();
    const rows = RECORDS.filter(r => {
      if (fv !== "ALL" && r.verdict !== fv) return false;
      if (q && !(`${r.slice_id} ${r.reason} ${r.notes.join(" ")}`.toLowerCase().includes(q))) return false;
      return true;
    });
    const tb = document.getElementById("allRows");
    tb.innerHTML = rows.map(r => `
      <tr data-idx="${r.slice_idx}">
        <td class="num">${r.slice_idx}</td>
        <td><strong>${r.slice_id}</strong></td>
        <td><span class="badge b-${r.verdict}">${r.verdict}</span></td>
        <td class="num">${r.damage_score.toFixed(3)}</td>
        <td>${r.primary_dimension}</td>
        <td class="num">${r.n_cells}</td>
        <td class="num">${r.q75_umi !== null ? r.q75_umi.toFixed(1) : "-"}</td>
        <td class="num">${(r.mask_frac*100).toFixed(1)}%</td>
        <td>${r.reinsertion ? r.reinsertion.classification : "-"}</td>
        <td>${r.reason}</td>
      </tr>
    `).join("");
    tb.querySelectorAll("tr").forEach(tr =>
      tr.addEventListener("click", () => jumpToSlice(Number(tr.dataset.idx)))
    );
  }
  document.getElementById("filterVerdict").addEventListener("change", renderTable);
  document.getElementById("searchSlice").addEventListener("input", renderTable);

  renderTable();
  if (RECORDS.length) {
    const firstBad = RECORDS.findIndex(r => r.verdict !== "Keep");
    renderFocus(firstBad >= 0 ? firstBad : 0);
  }
})();
</script>
</body>
</html>
"""


def build_viewer_html(payload: Dict[str, Any], *, title: Optional[str] = None) -> str:
    """Render a self-contained offline interactive HTML report from a Referee display payload."""
    enriched = dict(payload)
    resolved_title = title or f"Spateo-Referee v2.1 · {payload.get('series_id', '3D Stack')}"
    enriched["report_title"] = resolved_title
    safe_json = json.dumps(enriched, ensure_ascii=False, default=str).replace("</", "<\\/")
    return _HTML_TEMPLATE.replace("__PAGE_TITLE__", html.escape(resolved_title)).replace("__PAYLOAD_JSON__", safe_json)


def build_viewer_from_dir(
    input_dir: Path,
    output_html: Path,
    *,
    title: Optional[str] = None,
) -> Path:
    """Read ``referee_display_payload.json`` from ``input_dir`` and write an interactive HTML report."""
    payload_path = Path(input_dir).expanduser().resolve() / "referee_display_payload.json"
    if not payload_path.exists():
        raise FileNotFoundError(
            f"Missing {payload_path}. Run write_referee_outputs(..., write_display_payload=True) first."
        )
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    out_path = Path(output_html).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_viewer_html(payload, title=title), encoding="utf-8")
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a single-file offline interactive HTML report for Spateo-Referee v2.1."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input-dir", help="Directory containing referee_display_payload.json.")
    group.add_argument("--h5ad", nargs="+", help="Run Spateo-Referee v2.1 directly on one or more .h5ad files.")
    parser.add_argument(
        "-o", "--output", default=None, help="Output HTML path (default: <dir>/spateo_referee_report.html)."
    )
    parser.add_argument("--output-dir", default="referee_qc_output", help="Output directory when using --h5ad.")
    parser.add_argument("--head", choices=("utility_ml", "stat_calib", "self_null"), default="utility_ml")
    parser.add_argument("--slice-key", default="auto")
    parser.add_argument("--spatial-key", default="auto")
    parser.add_argument("--layer", default="auto")
    parser.add_argument("--title", default=None, help="Custom report title.")
    args = parser.parse_args(argv)

    if args.input_dir:
        in_dir = Path(args.input_dir).expanduser().resolve()
        out_html = Path(args.output).expanduser().resolve() if args.output else (in_dir / "spateo_referee_report.html")
        written = build_viewer_from_dir(in_dir, out_html, title=args.title)
        print(f"Wrote interactive HTML report: {written}")
        return 0

    # Direct H5AD mode: add repo root if invoked directly from checkout
    repo_root = str(Path(__file__).resolve().parents[3])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from spateo.preprocessing.referee import (
        RefereeConfig,
        run_slice_referee,
        write_referee_outputs,
    )

    data_arg = args.h5ad[0] if len(args.h5ad) == 1 else list(args.h5ad)
    res = run_slice_referee(
        data_arg,
        slice_key=args.slice_key,
        spatial_key=args.spatial_key,
        layer=args.layer,
        config=RefereeConfig(decision_head=args.head),
    )
    out_dir = Path(args.output_dir).expanduser().resolve()
    write_referee_outputs(res, out_dir, write_masks=True, write_display_payload=True)
    out_html = Path(args.output).expanduser().resolve() if args.output else (out_dir / "spateo_referee_report.html")
    written = build_viewer_from_dir(out_dir, out_html, title=args.title)
    print(f"Wrote QC outputs to {out_dir} and interactive HTML report: {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
