# Spateo-Referee v2.1：三维空间转录组重建前切片质控算法与验证结果

**Spateo-Referee v2.1** 已作为本仓库（`zfginucas/spateo-release`）`main` 分支的**主线切片质控引擎**，集成在 `spateo.preprocessing.referee` 与 `spateo.preprocessing.slice_quality` 中，并通过 `spateo.pp` 统一导出。

![Spateo-Referee v2.1 Flagship Summary](spateo_referee_v21/fig_main_spateo_referee_v3.png)

## 1. 一句话原理与 6 阶段 CPU 秒级流水线

在将连续二维空间转录组切片送入 `spateo.align.morpho_align` 进行三维重构之前，Spateo-Referee v2.1 基于**统一多尺度三维预测残差场（Route 2）+ 真实 Spateo 3D 重建损益驱动的严格单调逻辑回归（Route 3）**，在不删除任何细胞、不篡改原始坐标的前提下，对每一张切片给出四档分级处置指令（`Keep` / `Flag` / `Flag + SpatialMask` / `C-Flag + Stage 5 重排建议` / `Exclude 邻片桥接`）：

1. **Stage 0 · 模态自动体检**：自动识别 `raw_counts` / `log_norm` / `missing`（纯几何）、有效细胞类型数、原始对齐度（`IoU ≥ 0.70`）、规则晶格、非均匀 Δz 与多芯片边界；不适用通道自动置灰跳过，零静默 NaN。
2. **Stage 1 · 坐标无关粗筛排雷**：在对齐前先隔离空片（`N < 5`）、极端测序崩盘（`E_floor`）、严重碎裂与强错序尖刺，防止废片卡断刚体对齐链。
3. **Stage 2 · 纯刚体无形变 O(2) 预对齐**：72 姿态粗扫 + 截断 ICP / Kabsch SVD（严格满足 `‖RᵀR − I₂‖_F < 1e-5`，面积/孔洞/密度 100% 守恒），同时支持已对齐卷中孤立旋转片的自动救回；未达 `IoU ≥ 0.70` 门控时安全退回坐标无关模式。
4. **Stage 3 · 双参考池解耦剥离 + Siegel 50% 趋势线**：分离几何池（`pool_geom`，2 轮冻结，保护几何完好的暗片）与表达池（`pool_expr`，最多 6 轮由外向内剥离连续坏块），结合 50% 崩溃点 Siegel 局部线性趋势与跨芯片台阶补偿，彻底根治器官首尾自然收窄（极区端片）的误删，输出 12 维无量纲物理残差 `r_1..12 ≥ 0` 及细胞级局部病灶 `SpatialMask`。
5. **Stage 4 · 真实 Spateo 3D 损益冻结单调逻辑回归（默认主力 `Head B1 v2.1`）**：仅用 Pool A（18 套）的 **644 轮真实 `st.align.morpho_align` 3D 重建损益**（综合链式配准漂移 `L_chain`、3D 几何保真 `L_geom` 与 3D 表达保真 `L_expr`）学出 16 参数严格单调非负权重（`w_j ≥ 0`，冻结阈值 `τ_excl = 0.551`、`τ_flag = 0.438`，SHA-256 锁定），并辅以短序列配对补齐与 `log_norm` 模态丢失增强；同时保留零训练统计标尺（`stat_calib`）与零参考自校准（`self_null`）供切换。
6. **Stage 5 · 错层/污染分诊器**：对 `C-Flag` 切片执行 `O(S)` 路径能量试插，区分**错序好片（`LIKELY_MISORDERED` 并给出建议槽位）**与**外来污染片（`LIKELY_CONTAMINATED`）**，Pool B 盲测区分率 **83.3%–87.8%**。

## 2. 核心验证结果汇总（8/8 独立防泄漏审计全 PASS）

全部评测严格物理切分为 **Pool A（18 套开发）**、**Pool B（71 套内部零接触盲测，1,355 轮受控注入）** 与 **Pool C（3 大外部未见平台：Open-ST 淋巴结 110 万细胞、Allen ABCA-2/3 MERFISH、Maynard DLPFC 4 片 Visium）**。

### 2.1 受控盲测（Pool B 71 套 + Pool C 3 大跨平台）

| 方法 | Pool B 复合删 | Pool B 复合含 Flag | Pool B 硬负例特异 | Pool B 邻片连带误伤 | Pool B 3D 净收益 ΔU | Pool C 综合 3D 净收益 ΔU |
|---|---:|---:|---:|---:|---:|---:|
| 单切片 2D（Scater） | 3.1% | 38.5% | 100.0% | 0.003% | +0.012 | -0.008 |
| 全序列 MAD | 49.2% | 66.2% | 92.6% | 0.391% | +0.131 | +0.243*（特异仅 64.3%） |
| 朴素邻片差值 | 100.0% | 100.0% | 44.7% | 0.525% | +0.222 | +0.275*（特异仅 57.1%） |
| 零训练统计标尺（Head A v2.1） | 21.5% | 69.2% | 99.5% | 0.113% | +0.179 | +0.192 |
| **Spateo-Referee v2.1（默认主力 Head B1）** | **76.9%** | **96.9%** | **99.5%** | **0.085%** | **+0.205** | **+0.241**（安全方法第 1） |

*Pool C 细分*：主力模型在 **Open-ST** 达 `+0.298`（全场第 1）、**DLPFC Visium 4 片短卷** 达 `+0.267`（特异 `100%`）、**ABCA-2 MERFISH (`log_norm`)** 复合检出 `100%`（特异 `100%`）。

### 2.2 纯真实野生验证与计算性能

- **留出集小鼠心脏 `E11.5` 专家标注（`n = 15`）**：`Head B1 v2.1` 准确率 **80.0%**（`TP=2/2`, κ = +0.471），对照浅层单调树 `Head B2 v2.1` 达 **93.3%**（κ = +0.762），全面领先经典基线（`60%–67%`）。
- **90 片跨物种盲态人工复核**：v2.0 曾误判为 `Exclude` 的 16 例端片/正常片（绒猴小脑、涡虫、果蝇、心脏等）在 v2.1 零调参全部自动救回。
- **真实 Spateo `st.align.morpho_align` 野生 3D 实测**：
  - 小鼠心脏 `E11.5`：邻层配准距离误差 **-15.2%**，最差层细胞类型一致率 **+3.1 ~ +4.8 pp**；
  - 斑马鱼 `zf10`（未对齐）：薄弱层 P10 一致率 **+11.0 pp**，配准距离误差 **-12.4%**；
  - 绒猴小脑 `Marmoset1`（首尾自然收窄）：**14/14 零误删**；
  - 人胚 `CS13`（强跨芯片效应）：**14/14 零误删**，且孤立倒转片 `#17` 经 $O(2)$ 刚体旋正 `-100.4°`。
- **单核 CPU 吞吐**：45 万细胞单片 **0.96 s**；110 万细胞 Open-ST **7.08 s**；157 万细胞 ABCA-3 **3.82 s**。

## 3. 快速上手（Python API）

```python
import spateo as st

# 方式 1：直接调用主线 Spateo-Referee v2.1（默认加载内置冻结 Head B1 模型）
result = st.pp.run_slice_referee(
    adata,
    slice_key="slice_id",
    spatial_key="spatial",
    layer="counts",
)
print(result.metrics[["slice_id", "verdict", "damage_score", "primary_dimension", "reason"]])
st.pp.write_referee_outputs(result, "referee_v21_outputs")

# 方式 2：兼容既有 calculate_slice_quality 入口（默认 engine="referee_v21"）
metrics = st.pp.calculate_slice_quality(
    adata,
    slice_key="slice_id",
    spatial_key="spatial",
    layer="counts",
)
```

## 4. 随仓库附带的完整设计文档、量化数据与图表

所有主线验证产物均归档于 [docs/technicals/spateo_referee_v21/](spateo_referee_v21/)：

- 17 页完整版原理与结果汇报 PDF：[Spateo_Referee_算法原理与结果.pdf](spateo_referee_v21/Spateo_Referee_%E7%AE%97%E6%B3%95%E5%8E%9F%E7%90%86%E4%B8%8E%E7%BB%93%E6%9E%9C.pdf)
- 总体架构蓝图与全阶段台账：[DESIGN_MASTER_V1.md](spateo_referee_v21/DESIGN_MASTER_V1.md)、[EXECUTION_PLAN.md](spateo_referee_v21/EXECUTION_PLAN.md)
- 发表级主图与专项图：[fig_main_spateo_referee_v3.pdf](spateo_referee_v21/fig_main_spateo_referee_v3.pdf)、[fig1_v21_pool_bc.png](spateo_referee_v21/fig1_v21_pool_bc.png)、[fig3_v21_spateo_route3.png](spateo_referee_v21/fig3_v21_spateo_route3.png)
- 机器可读基准结果与冻结模型：
  - [phase3_metrics_v21.json](spateo_referee_v21/phase3_metrics_v21.json)（Pool B 71 套 + Pool C 全指标）
  - [phase4_v21_summary.json](spateo_referee_v21/phase4_v21_summary.json)（心脏专家真值 + 5 卷野生 Spateo 实测 + 8/8 审计）
  - [spateo_collapse_curves.json](spateo_referee_v21/spateo_collapse_curves.json)、[p2_v21_loso_summary.json](spateo_referee_v21/p2_v21_loso_summary.json)、[human_blind_review_annotations.csv](spateo_referee_v21/human_blind_review_annotations.csv)
  - 冻结模型文件内置于 `spateo/preprocessing/referee/models/`（含 SHA-256 校验）。
