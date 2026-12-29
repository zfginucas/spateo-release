# Spateo-Referee v2.1 端到端流程与模块契约总览

本页汇总 **Spateo-Referee v2.1** 在 `spateo-release` 主线中的完整工程架构、端到端使用流程、各模块输入/输出契约以及历史版本隔离方案，供课题组对接与方案定型使用。

---

## 1. 端到端工作流程图（从原始切片到 Spateo 3D 重建）

```mermaid
flowchart LR
    A["原始输入\n单文件多片 AnnData/H5AD\n或多文件切片序列"] --> B["Stage 0–2\n模态体检 + 坐标无关粗筛\n+ 纯刚体 O(2) 旋正/孤立救回"]
    B --> C["Stage 3\n双池剥离 (pool_geom / pool_expr)\n+ Siegel 50% 趋势线\n→ 12 维残差 & SpatialMask"]
    C --> D["Stage 4–5\n冻结单调逻辑回归 (Head B1 v2.1)\n+ C-Flag 路径能量重排建议\n→ Keep / Flag / Exclude"]
    D --> E["交互审阅 Skill\nskills/spateo-referee-qc\n离线 HTML（总览/统计/单片聚焦）"]
    D --> F["下游衔接\napply_referee_actions\n(含极短/过疏卷安全保护)"]
    E -. 人工复核/微调排除清单 .-> F
    F --> G["Spateo 3D 重建\nst.align.morpho_align(models=applied.slices)"]
```

```text
[原始 AnnData / H5AD]
        │  (零细胞过滤、零原位修改)
        ▼
  st.pp.run_slice_referee(...)       ──►  RefereeSeriesResult (只读裁决表 + 12维残差 + SpatialMask + 重排建议)
        │
        ├──► st.pp.write_referee_outputs(...)  ──► CSV / JSON / SpatialMask / DisplayPayload
        │            └──► skills/spateo-referee-qc/scripts/build_referee_viewer.py
        │                 ──► 单文件离线交互 HTML（总览 + Z轴统计趋势 + 5连续片聚焦 + 12维残差）
        │
        └──► st.pp.apply_referee_actions(...)  ──► AppliedActionsResult
                     • 过滤 Exclude 切片（极短/过疏卷自动触发 protect_short_sparse 降级保护）
                     • 标注或屏蔽 SpatialMask 病灶细胞（默认 obs['referee_masked'] 非破坏性）
                     • 可选按 Stage 5 suggested_slot 重排错层切片（默认保守关闭，需显式开启）
                     └──► applied.slices (List[AnnData]) ──► st.align.morpho_align(models=applied.slices)
```

---

## 2. 模块分工与接口契约总表

| 层级 / 路径 | 角色定位 | 核心入口 / 符号 | 关键契约与不变量 |
|---|---|---|---|
| **主线门面**<br>`spateo/preprocessing/slice_quality.py` | 主线统一入口（~330 行清爽结构） | `run_slice_referee`, `apply_referee_actions`, `write_referee_outputs`, `calculate_slice_quality`, `scan_h5ad_series` | `SliceQCConfig.engine="referee_v21"` 为默认主线；`engine="legacy_v3"` 可一键回放历史版本；零原位修改输入 `AnnData` |
| **核心引擎包**<br>`spateo/preprocessing/referee/` | Stage 0–5 纯 CPU 核心算子（13 模块 + 内置冻结权重） | `RefereeEngine`, `RefereeConfig`, `UtilityMLScorer`, `StatCalibrator`, `adata_to_series_data` | 默认加载内置 `models/head_b1_v21_spateo_logistic.json`（SHA-256 锁定，严格单调 $w_j \ge 0$）；45 万细胞单片 `< 1s` |
| **下游衔接层**<br>`spateo/preprocessing/referee/actions.py` | 质控裁决 → `morpho_align` 切片列表 | `apply_referee_actions`, `AppliedActionsResult` | 默认 `copy=True`、`mask_mode="obs_flag"`、`apply_reordering=False`；短/疏卷（$S \le 16$ 或未对齐）超额非灾难删片自动降级为 `Flag(Protected)` |
| **一键 CLI**<br>`spateo/preprocessing/referee/__main__.py` | 命令行批量/演示入口 | `python -m spateo.preprocessing.referee` | 支持 `--head`、`--html`、`--apply-actions`、`--mask-mode`，单行命令产出 CSV/JSON/HTML/清洗后 H5AD |
| **交互展示 Skill**<br>`skills/spateo-referee-qc/` | 离线可交互质控报告生成器 + Skill 规范 | `SKILL.md`, `scripts/build_referee_viewer.py` | 5 页签（总览 / Z 轴统计趋势 / 单片聚焦 / 全切片表 / 流程说明）；JS 零重算，忠实渲染 Python 裁决 |
| **历史兼容归档**<br>`spateo/preprocessing/_legacy_slice_quality.py` | 历史 `bilateral-v3` 原样归档 | 原 `22b91af` 完整实现 | 与主线完全解耦，保障历史策略接口与 62 项旧回归测试 100% 通过 |
| **测试与验证资产**<br>`tests/preprocessing/` & `docs/technicals/spateo_referee_v21/` | 自动化回归测试 + 全套盲测证据 | `test_referee_v21.py`、`test_slice_quality.py`、`test_tissue_loss_v3.py`、Pool B/C/心脏真值 JSON、主图与 17 页 PDF | 覆盖物理不变量、AnnData 集成、下游保护、CLI 与 HTML 生成、历史兼容全量回归 |

---

## 3. 两种极简调用方式

### 方式 A：一行命令行（适合快速试跑与人工审阅）

```bash
python -m spateo.preprocessing.referee sample_stack.h5ad \
  -o qc_outputs \
  --head utility_ml \
  --html \
  --apply-actions
```

### 方式 B：Python 代码接入 Spateo 3D 重建流水线

```python
import spateo as st

# 1. 只读质控（默认使用内置冻结 v2.1 真实 Spateo 单调逻辑回归模型）
qc = st.pp.run_slice_referee(adata, slice_key="slice_id", spatial_key="spatial", layer="counts")
st.pp.write_referee_outputs(qc, "qc_outputs", write_masks=True, write_display_payload=True)

# 2. 安全落地到下游 Spateo 3D 配准（自动保护极短/过疏序列）
applied = st.pp.apply_referee_actions(
    adata,
    qc,
    slice_key="slice_id",
    protect_short_sparse=True,
    mask_mode="obs_flag",
    apply_reordering=False,
    split_slices=True,
)
# aligned_slices, pis = st.align.morpho_align(models=applied.slices, ...)
```

---

## 4. 供最终方案对齐的 3 个轻量决策点

以下内容已完成默认最优配置，若最终方案有不同偏好可一键切换：

1. **历史版本留存策略**：当前 `_legacy_slice_quality.py` 作为历史归档保留（确保旧接口零破坏）；若最终方案决定彻底废弃 `bilateral-v3`，后续只需移除该归档文件与对应旧测试即可，不影响 `spateo.preprocessing.referee` 主线。
2. **默认决策头选择**：当前默认 `decision_head="utility_ml"`（真实 Spateo 3D 损益 16 参数单调逻辑回归，Pool B/C 双料第一）；若特定场景要求极严零训练保守档，可切 `decision_head="stat_calib"`（内置 `head_a_v21_calibrator.json`）或 `"self_null"`。
3. **短/疏序列默认阈值**：`apply_referee_actions` 默认在 $S \le 16$ 或未对齐卷上将非灾难性删片上限控制在 `max_exclude_frac=0.25` 且至少保留 `min_keep_slices=8`；具体数值可按目标物种的切片厚度/采样间隔调整。
