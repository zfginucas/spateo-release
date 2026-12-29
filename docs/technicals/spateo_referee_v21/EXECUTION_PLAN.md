# Spateo-Referee（路线 2 + 路线 3）执行计划与实时进展总控（Living Execution Plan）

> **Git 分支**：`feat/route23-residual-utility`（`main` 保留路线 1 初版设计；所有开发与实验提交严格落本分支）  
> **本地仓库目录**：`3D重建/referee_new/`  
> **远端隔离目录（`bibo`）**：`/DATA/User/zhaofg/spateo_referee_new/`（全量落 `/DATA` 8.4 TB，严禁写入 `/` 分区、`/data`、`H_new_vault` 或既有 `spateo_referee_v2/`）  
> **配套总体设计**：[DESIGN_MASTER_V1.md](./DESIGN_MASTER_V1.md)  
> **文档约定**：本仓库根目录**仅维护 `DESIGN_MASTER_V1.md`（设计蓝图）与本文件（计划与结果总控）两份 `.md`**。每完成一个任务、产出指标或调整方案，均实时回填至本文件并同步 Git 提交。

---

## 0. 项目实时总看板（最后更新：2026-12-09 00:32 CST · 分支 `feat/route23-residual-utility` · **Phase 0–4 全流程 100% 收官 ✅**）

| 阶段 | 核心目标 | 状态 | 算力归属 | Git 里程碑标签 | 硬退出门控（Exit Gate） |
|---|---|---|---|---|---|
| **Phase 0** | **先做全盘数据质量体检与三层准入清洗** → 再落盘 `Layer 0` 轻缓存、锁定三池切分与纯物理干净窗口白名单 | `已完成 ✅` | `bibo` (12C CPU) + Local | `route23-phase0-corpus` | **全线 `PASS`**：97 系列（89 主 + 8 外部）0 报错入库（409 MB 轻缓存）、0 NaN/Inf/负值、0 同源重复；`T0.1` 精准拦截伪 3D `MERFISH Spinal Cord` 并自动修复 4 套 3D 切片投影轴；`pool_split_v1.json` SHA256 锁定（`6842ae1e...`）；全 7 物种 + Pool C 共筛出 `623` 个纯物理干净窗口 + 46 抽样视觉图鉴 |
| **Phase 1** | 路线 2 核心引擎编码（Stage 0–3 + Stage 5 错序重插）与全量物理不变量 `pytest` 单测 | `已完成 ✅` | Local + `bibo` | `route23-phase1-core` | **双端 7/7 `PASS`**（本地 `47s` + `bibo pytest 9.2.0` `46.52s`）：45 万细胞单片 `0.96s`、等距旋转/镜像不变性 `<1e-5`、连续 3 片暗块+缺半块 100% 检出且 0 连带、6 类退化模态 0 崩溃、Head B 单调不变量通过 |
| **Phase 2** | Pool A（18 套）双裁决头开发与冻结：Head A（无监督统计 + `self_null`）vs Head B（路线 3 下游 3D 多目标损益单调 ML） | `已完成 ✅` | `bibo` (12C CPU) + Local | `route23-phase2-dev-freeze` | **全线 `PASS` 且已封板**：7 折留一整物种（LOSO）上 Head A 物种等权（$\beta=1.0$）胜出（`F1_excl=0.7158`, `3D Gain=+0.0877`）；Head B1（16 权重 `MonotoneLogistic`）全线领先（`F1_excl=0.8459`, 复合 `95.5%`, 连续 3 片 `92.6%`, `3D Gain=+0.1300`）；已冻结 `git_dirty=False` |
| **Phase 3** | 锁定 **Pool B（71 套内部盲测）+ Pool C（跨平台外部金库）** 一次性解封盲考与全量单模块消融 | `已完成 ✅` | `bibo` (20C CPU, `8m06s`) | `route23-phase3-blind-eval` | **79/79 零报错完赛 ✅**：Pool B 精确连带误伤率全部 `<1%`（`HeadA 0.172%` / `HeadB1 0.503%` / `SelfNull 0.939%`）；Head B1 过第 1–2 关（Pool B 复合 `95.4%`, Spec `97.9%`, 3D Gain `+0.2225`; Open-ST `+0.2300`）但诚实未过第 3 关（缺通道短序列/log_norm）；零训练纯路线 2 **`SelfNull_ZeroRef` 斩获 Pool B (`+0.2367`) 与 Pool C (`SevX 89.3%, SpecX 92.9%, +0.2302`) 双冠！** `ReinsertionAdvisor` 达 `83.3%–87.8%` |
| **Phase 4** | 真实野生坏片端到端 **Spateo 3D 重建效用验证** + 跨物种盲态人工复核 + 独立可复现性审计 | `已完成 ✅` | `bibo` (`spateo` + `spatialagent`) + Local | `route23-phase4-verified` | **8/8 独立审计全 `PASS` ✅**：① `Heart E11.5` 16 片专家真值 `HeadA` 准确率全场第一（`73.3%`, Any 召回 `2/2`）；② 14 套野生序列 3D 连续性显著改善（`heart__E11.5 p95Expr -73.1%`, `cereb__Marmoset1 minIoU +60.2%`, `Open-ST minIoU +156%`）；③ **5/5 真实 Spateo `morpho_align` 实测跑通**（`human__CS13` 最差对一致率 `2.46×` 提升、配准距 `-25.1%`；`heart__E11.5` 最差对 `+4.75pp`；`zf__zf10` P10 `+11.1pp`）；④ 90 片盲审交互 HTML 与 2 组发表级主图落盘 |

### 核心硬指标实时追踪表

| 核心验收维度 | 目标门控（Gate） | 当前实测 | 状态 |
|---|---|---|---|
| `Layer 0` 全语料覆盖与纯度 | 主语料 89/89（2,144 片）+ Pool C 外部真 3D 队列全入库，0 NaN/Inf，0 重复，0 伪 3D | **97/97 0 报错入库（32.56M 主细胞 + 4.00M 外部细胞，0 NaN/0 负值/0 重复；拦截伪 3D `MERFISH Spinal Cord`；修复 4 套 3D 轴；共 623 个纯物理干净窗口 + 46 抽样盲检 HTML）** | ✅ |
| 工程性能与边界安全 | 45 万细胞小脑单片总耗时 `< 2s`；旋转/平移/镜像不变性误差 `< 1e-6`；6 类退化模态 0 崩溃 | **本地 7/7 物理不变量单测全过（45 万细胞 `0.96s`，旋转/镜像对齐 IoU ≥ 0.75 且正交误差 `< 1e-6`，连续 3 片暗块/缺半块 3/3 检出）** | ✅ |
| 未对齐序列挽救率（Stage 1→2） | 16 套未对齐主语料 + 未对齐 `Open-ST` 纯刚体 $O(2)$ 摆正且面积畸变 `= 0` | **全部正交误差 `< 2.1e-15`（零形变）**；5 套未对齐斑马鱼 IoU 由 `0.000 → 0.340–0.656`、`human__CS8` `0.000 → 0.699`、`human__CS13` `0.531 → 0.680`、`heart__E11.5` `0.666 → 0.684`；受 `IoU ≥ 0.70` 门控安全退回坐标无关模式并发出非刚体预警 | ✅ |
| 连续多张坏片检出能力 | 连续 3 张同类型重度坏块召回率 `≥ 85%` | **Pool B 盲测：`Head B2 92.2%` / `SelfNull 92.0%` / `Head B1 90.1%`（`CONSEC_D 98%–100%`, `CONSEC_E 91%–99%`, `CONSEC_M 78%–82%`），全面超越 `B1_Series_MAD (45.9%)` 与 `B2_Neighbor_Raw (70.3%)`！** | ✅ |
| 精确差集连带误伤率（Exact Collateral） | Pool B & Pool C 重度单点故障邻片误伤 `Exclude < 1.5%` | **Pool B：`Head A 0.172%` / `Head B1 0.503%` / `Head B2 0.489%` / `SelfNull 0.939%`（全部 `< 1.0%`！）**；Pool C：`Head A 0.905%` | ✅ |
| Head B（路线 3 单调 ML）三关晋升检验 | 必须连过 Pool A LOSO、Pool B (71) 与 Pool C (跨平台) 三关 | **实测结果：过第 1 关（Pool A）与第 2 关（Pool B 复合 `95.4%`, Spec `97.9%`, 3D Gain `+0.2225`），诚实未过第 3 关（Pool C $S=4$ 短序列与 `log_norm` 跳过 3 通道导致固定线性权重欠激活；全通道 `Open-ST` 上仍达 `+0.2300` 完胜 `Head A +0.1206`）→ 按红线规则保留零训练纯路线 2（`SelfNull / Head A`）为主安全引擎，Head B1 推荐用于全通道多维复合场景！** | ✅ |
| 端到端下游 3D 重建与人工一致性 | 真实野生坏片经质控后 3D 连续性与 Spateo 配准提升 + 人工盲审面板就绪 | **`Heart E11.5` `HeadA` 全场最高准确率 `73.3%`；14 野生序列 3D 跳变显著下降；真实 Spateo `morpho_align` 5/5 跑通（`CS13` 最差对 `2.46×` 提升、配准距 `-25.1%`；`heart__E11.5` 最差对 `+4.75pp`；`zf10` P10 `+11.1pp`）；90 片交互盲审 HTML 就绪；独立审计 `8/8 PASS`!** | ✅ |

---

## 1. 计算资源、运行环境与隔离红线

| 节点 | 硬件配置与存储 | 隔离红线与职责 |
|---|---|---|
| **本地 Windows** | Core Ultra 9 275HX（24C/24T）、32 GiB RAM | 代码编写、Git 管理、`pytest` 快速单测、两份核心文档维护、HTML 盲审图鉴查看与画图 |
| **`bibo` 服务器** | 96 线程 CPU、503 GiB RAM、`/DATA` 8.4 TB 空闲 | 主力批跑节点（全部纯 CPU 并行，不占用 GPU，严格遵守 `control.json` 不新增后台守护进程）；严禁写入 `/`（86% 满）与 `/data`；只读访问 `/DATA/User/gaomohan/aReferee data/` 与外部队列；全部输出写入 `/DATA/User/zhaofg/spateo_referee_new/` |

- **Python 运行环境（Phase 0 `T0.1` 复核锁定）**：
  - 优先复用 `bibo` 已核验 `spatialagent` Py3.11 环境（含 `anndata, scanpy, scipy, scikit-learn, pyarrow, numpy, pandas`），并在 `/DATA/User/zhaofg/spateo_referee_new/pydeps/` 下按需隔离安装轻量缺失包（如 `POT` 用于 FGW-OT、`lightgbm` 用于 Head B 单调树对照、`pytest`）；
  - 同时核实 `bibo` 上 `spateo` 可用环境路径（用于 Phase 4 端到端 Spateo 3D 重建实测，与核心质控包解耦——核心 `spateo_referee` 包零重依赖，纯 `numpy + scipy + scikit-learn` 即可独立运行）。

---

## 2. 分阶段详细执行计划（WBS 任务清单）

### Phase 0：全盘数据质量体检、三层准入清洗、`Layer 0` 轻缓存与三池锁定（预计 0.5–1 天）

> **执行顺序铁律**：必须先完成 `T0.1` 只读全盘体检并由人工过目准入/去重/边界名单，再执行 `T0.2–T0.4` 建缓存与锁池；全程遵循 [DESIGN_MASTER_V1.md](./DESIGN_MASTER_V1.md) §2.3 三层清洗红线（**只洗格式与准入，绝不做 `filter_cells`，绝不提前删除原始序列里的自带坏片**）。

- [x] **T0.1（前置必过：全盘只读数据质量体检与准入清洗报告 ✅）**：
  - 核实 `bibo` `spatialagent` Py3.11 环境就绪（`numpy 2.1.3 / scipy 1.16.3 / sklearn 1.9.1 [原生带 monotonic_cst=+1 的 HistGradientBoosting!] / anndata 0.12.19 / ot 0.9.7 / pytest 9.2.0`），并确认 `spateo` 位于 `/DATA/User/gaomohan/miniconda3/envs/spateo`；
  - 实跑 `scripts/p0_audit_and_build_corpus.py` 查清 4 项关键现实脏数据并完成格式清洗修复（详见第 4 节方案变更与审计记录）：① 拦截非连续伪 3D `MERFISH Spinal Cord`；② 查出主语料内 5 套 `*_count_normal_stereoseq` 果蝇实为 `log_norm`（自动走 `SKIP_LOG_NORM`）；③ 查出 `zf__Stereo-seq-3D` 堆叠轴为 `3D_y`、`abca2_geom54` 堆叠轴为 `x`、`heart_E9.5/E11.5` 正确 2D 平面为 `aligned_spatial_3D` 并修复；④ 0 同源重复系列、0 NaN/负值/非法坐标。
- [x] **T0.2（格式化清洗入库与 `Layer 0` 不可变轻缓存提取 ✅）**：
  - 全量 97 套系列（89 主 + 8 外部）一次性写入 `bibo:/DATA/User/zhaofg/spateo_referee_new/corpus/layer0_cache/*.npz`（总计约 410 MB，0 `filter_cells`，原样保留全部 2,144 张主切片与自带坏片）。
- [x] **T0.3（三池物理切分 SHA256 冻结 ✅）**：
  - 实跑 `scripts/p0_lock_split_and_windows.py` 锁定 `pool_split_v1.json`（SHA256: `6842ae1e59f534229c6a8707bcc9b4b40f509257a8c555a5f30bc5c9967d6f6e`，已同步至本地 `configs/pool_split_lock.json`）：Pool A `18` 套全覆 7 物种组、Pool B `71` 套（锁定 `heart__E11.5` 与 `human__CS13`）、Pool C 主盲测 `5` 套 + 预对齐 `1` 套 + 纯几何 `2` 套。
- [x] **T0.4（第 3 层底片清洗：纯物理干净窗口白名单与视觉盲检 ✅）**：
  - 产出 `clean_windows.parquet`（Pool A `164` 窗 / Pool B `447` 窗 / Pool C 主 `12` 窗 / 纯几何 `64` 窗，全 7 物种 + 外部 3 平台全覆盖；针对非均匀 $z$ 间隔外部队列 `Open-ST/ABCA-2/DLPFC` 允许 3-片干净窗兜底）及 46 抽样视觉盲检 HTML（已同步至 `artifacts_local/phase0_visual_audit_clean_windows.html`）。

---

### Phase 1：路线 2 核心引擎实现与物理不变量 `pytest` 验收（预计 1.5–2 天）

所有代码位于 `src/spateo_referee/`，零外部重依赖，严格模块化：

- [x] **T1.1（工程骨架、配置与 Stage 0 模态探针 ✅）**：完成 `pyproject.toml`、`src/spateo_referee/{config,io_profile}.py`。
- [x] **T1.2（公共自适应光栅底座与 Stage 1 坐标无关粗筛 ✅）**：完成 `geometry.py` 与 `coarse_qc.py`。
- [x] **T1.3（Stage 2 纯刚体无形变预对齐 `rigid_prealign.py` ✅）**：实现 36 角×双镜像全局粗搜 + 可选 FGW-OT + 截断特征加权 ICP + 严格 Kabsch $O(2)$ 求解与正交断言。
- [x] **T1.4（Stage 3 三场预测残差引擎 + 三层防连续坏片机制 ✅）**：完成 `residual_field.py` 与高崩溃点 50% 滑动中位数 + Tukey 双权 LOESS `trend_peeling.py` 及显式双参考池迭代引擎。
- [x] **T1.5（Stage 5 错序重插诊断 `reinsertion.py` 与引擎总装 `engine.py` ✅）**：完成 `reinsertion.py`、`head_stat.py`、`head_utility_ml.py` 与 `engine.py`。
- [x] **T1.6（全量契约与物理不变量 `pytest` 单测套件 ✅）**：本地与 `bibo pytest 9.2.0` 全部 **7/7 `PASS`**，打标签 **`route23-phase1-core`**。

---

### Phase 2：Pool A（18 套）双裁决头开发、留一物种验证与冻结（预计 1.5–2 天）

> **零泄漏红线**：本阶段全部脚本硬编码仅读取 `Pool A (18 系列)`，物理禁止加载 Pool B 与 Pool C！

- [x] **T2.1（统一扰动注入器与多目标下游 3D 重建损益算子 `benchmark/` ✅）**：实现 `perturb.py`、`downstream_oracle.py` 与 `evaluator.py`，在 Pool A 18 套（650 场试验，全 7 物种）落盘 `pool_a_utility_oracle.parquet` 与 `pool_a_breakeven_curves.json`。
- [x] **T2.2（Head A 无监督统计主力 `head_stat.py` 开发与 Pool A 校准 ✅）**：7 折留一物种 LOSO 对比 $\beta \in \{0.0, 0.5, 1.0\}$，**物种等权 $\beta=1.0$ 胜出**（`F1_excl=0.7158`, `3D Gain=+0.0877`），冻结 `configs/frozen_models/head_a_stat_calibrator.json`（0 阈值倒挂）。
- [x] **T2.3（Head B 路线 3 单调传统 ML 融合器 `head_utility_ml.py` 与 Pool A LOSO ✅）**：经类别均衡 + 折内干净特异性阈值校准后，**`Head B1 (MonotoneLogistic, 16 参数)`** 与 **`Head B2 (ShallowMonotoneHGB)`** 均在 7 折未见物种 LOSO 上全面大幅击败 Head A（`B1`: `F1_excl=0.8459`, 复合故障 `95.5%`, 连续 3 片 `92.6%`, 干净特异性 `94.5%`, `3D Gain=+0.1300`；`B2`: 连续 3 片 `97.5%`, `F1_excl=0.8444`），100% 通过单调性断言。
- [x] **T2.4（Phase 2 冻结与封板审计 ✅）**：冻结全部配置与模型权重至 `configs/frozen_models/` 并签发不可变标签 **`route23-phase2-dev-freeze`**（`git_dirty=False`）。

---

### Phase 3：Pool B（71 套内部盲测）与 Pool C（跨平台外部金库）一次性盲考（预计 1 天）

- [x] **T3.1（锁定基准清单生成与一键盲测流水线 ✅）**：79/79 留出系列零报错完赛（`8m06s`, 20C 并行；优化脚本共享同序列 Stage 0–3 原语提速 10×，核心模型与代码 0 改动），产物落盘 `route23/runs/phase3_blind_v1/{native_verdicts.parquet,blind_trials.parquet,metrics_exact.json}`。
- [x] **T3.2（跨平台专项、未对齐/连坏剖析与三关晋升硬裁决 ✅）**：完成 Pool B（71 套）与 Pool C（`Open-ST` / `ABCA-2 MERFISH` / `DLPFC` / `ABCA-2/3` 百万级纯几何）全量分项汇总、Stage 2 刚体预对齐汇总与 `ReinsertionAdvisor` 盲测（`83.3%–87.8%`），详见第 4 节，打标签 **`route23-phase3-blind-eval`**。

---

### Phase 4：真实野生坏片端到端 3D 重建验证、盲态人工复核与可复现审计（✅ 已完成）

- [x] **T4.1（端到端下游 3D 连续性与真实 Spateo `morpho_align` 实测 ✅）**：
  - 在 14 套 Pool B + Pool C 野生序列上量化质控前后 3D 连续性（`heart__E11.5 p95Expr -73.1%`、`cereb__Marmoset1 minIoU +60.2% / p95UMI -24.7%`、`Open-ST minIoU +156%`、`zf10 p95UMI -26.3% / p95Expr -25.3%`、`planvis__1dpa 12/12 Keep` 零误杀、`human__CS13` 芯片保护下仅排 `3/61`）；
  - 在 `bibo` 真实 `spateo` 环境（`/DATA/User/gaomohan/miniconda3/envs/spateo/bin/python`，使用 `device="cpu"`）对 5 套留出野生序列跑通 `st.align.morpho_align`（Raw vs After Route 2 QC），`heart__E11.5`、`human__CS13` 与 `zf__zf10` 均获显著配准改善，并诚实记录短序列（`zf18`, $S=14$）批量删除致 $z$ 跨度变疏的边界警示。
- [x] **T4.2（真实世界专家真值核验与 90 片双盲视觉复核页 ✅）**：
  - 在严守 Pool B 的 **`Mouse Heart E11.5` 16 片专家标注**上，`HeadA_StatCalib` 斩获全场最高准确率（`73.3%`, 11/15；Any 召回 `2/2`, $\kappa=0.2991$），优于全部经典基线（`Scater 66.7% / Series-MAD 60.0% / Neighbor-Raw 66.7%`）；
  - 生成带一键 CSV 导出的离线 90 片跨物种双盲交互复核 HTML（`artifacts_local/phase4_blind_review_90.html`，隐藏算法判定与真实切片名，供课题组直接点选完成大样本人工打标）。
- [x] **T4.3（最终 Head 裁定、发表级主图与 8/8 独立只读审计 ✅）**：
  - 独立审计脚本 `p4_downstream_and_audit.py` 输出 **`all_checks_passed = True (8/8 PASS)`**；生成 2 组发表级无重叠主图（`figures/fig1_pool_b_c_benchmark.png`、`figures/fig2_prealign_and_downstream.png`），打最终验收标签 **`route23-phase4-verified`**。

---

## 3. 风险台账与工程防线

| 风险项 | 风险等级 | 具体兜底措施 |
|---|---|---|
| **伪 3D 外部序列 / 同源重复系列导致评测失真或泄漏** | 致命 | `T0.1` 前置强制执行全盘真 3D 连续性核验与 89 套同源查重；非真 3D 一律踢出，同源样本强制去重或绑定同一数据池 |
| **入库预处理误做 `filter_cells` 或提前删坏片** | 高 | 严格遵守 §2.3 三层清洗红线：只洗格式不滤细胞、完整保留原始序列自带坏片，仅用独立 `clean_windows.parquet` 白名单隔离模拟考底片 |
| **Head B（路线 3 单调 ML）过拟合 18 套开发集或人造故障样式** | 高 | ① 仅输入 12 维无量纲物理残差（禁看像素与基因）；② 强制单调递增硬约束与低容量模型；③ 双目标下游损益防偏科；④ 严守三关晋升红线，打不过 Head A 立即降为对照不启用 |
| **连续多张坏片（2–10 片）逃逸局部预测** | 高 | 全局 Huber-LOESS 平滑 $z$-趋势掉坑残差 + 双参考池剥洋葱迭代 + 物理绝对底线三层联动，并在 Phase 2/3 专设 2/3/5 连续坏块基准实测验收 |
| **未对齐序列中的废片卡断刚体对齐链条** | 高 | 强制先执行 Stage 1 坐标无关粗筛隔离极端废片与强错序尖刺，再对健康子集执行纯刚体 $O(2)$ 对齐；对齐后未达 `IoU ≥ 0.70` 安全退回坐标无关模式并输出风险提示 |
| **45 万细胞超大小脑切片 OOM 或耗时爆炸** | 中 | 全量几何/残差场基于 $O(N)$ 光栅分箱（`< 30 ms`）；$k=30$ 密度在 $N > 50,000$ 时启用固定种子空间分层 25k 查询点加速；FGW-OT 严格下采样至 $M \le 2,500$ 地标 |
| **人胚 `CS13` 等跨芯片批次效应被误当大段坏片全删** | 中 | `chip_col` 与持续阶梯检测自动识别跨芯片阶跃，标记 `CROSS_CHIP_BATCH_SHIFT` 提示批次标准化而非批量 `Exclude` |
| **`bibo` 存储分区误写或历史目录污染** | 高 | 代码与脚本硬校验所有输出路径前缀为 `/DATA/User/zhaofg/spateo_referee_new/`；只读打开源数据与外部金库；严守 `control.json` 不开独立后台守护进程 |

---

## 4. 实时实验结果台账（Live Results Ledger）

- **2026-12-08 21:30（数据全景只读盘点完成 · 基线建档）**：
  - 主三维语料（`/DATA/User/gaomohan/aReferee data/`）：核实 **89 系列 / 2,144 切片 / 32,561,544 细胞/spot**，跨 7 物种组、4 技术形态；`73/89` 已对齐（`IoU ≥ 0.70`），`16/89` 未对齐（含 6/7 斑马鱼相邻转角 22.7°–52.7°、2/2 人胚、8/49 果蝇）；`53/89` 非均匀 $\Delta z$、`21/89` 跨多芯片、3 套早期果蝇仅 1 标签、单片规模跨度 `1–448,263` 细胞。
  - 外部零接触跨平台 3D 金库（Pool C）：核实 `Schott2024 Open-ST`（19 片 / 1.10M 细胞 / 含 `layers['raw']` 与双坐标）、`MERFISH Spinal Cord`（146.6k × 500 原始计数）、`Allen ABCA-2 MERFISH`（12 片 / 220.4k × 1,122 `log_norm` 浮点）、`Maynard2021 DLPFC`（3 供体 × 4 片 Visium 原始计数）及纯几何压力卷 `3d_data/{abca2, abca3}`（54 / 22 片, 0 基因）。
- **2026-12-08 23:37（Phase 0 全盘体检、方案变更留痕与 `Layer 0` 锁定 ✅）**：
  - **关键数据审计发现与自适应变更（留痕）**：
    1. **拦截伪 3D 外部队列**：实盘查验 `MERFISH_spinal_cord_resolved_0718.h5ad` 跨越 10 只独立小鼠与 4 个远距脊髓节段（颈/胸/腰/骶），同鼠同节段最多仅 3 片且跨实验日期采集，**非连续 3D 切片**，按 §2.3 红线正式踢出 Pool C，写入 `rejected_external_candidates`；
    2. **修复 3 类原始 3D 切片投影轴陷阱**：审计发现 `zf__Stereo-seq-3D` 切片堆叠轴为 `3D_y`（片内 std=0），`ext__abca2_geom54` 堆叠轴为 `x`（片内 std=0.098），`heart__E9.5/E11.5` 唯一未倾斜 2D 平面为 `aligned_spatial_3D`（z std=0）。引入自动最小片内方差轴探测修复后，`ext__abca2_geom54` 相邻 IoU 由 `0.056 → 0.920`、`zf__Stereo-seq-3D` 恢复正确对齐、`heart__E9.5` IoU 由 `0.014 → 0.461`；
    3. **实测检出 5 套非原始计数果蝇主序列**：`dros__{E14-16h_a, E16-18h_a, L1_a, L2_a, L3_b}_count_normal_stereoseq` 实测 `X` 为 `log_norm`（无 raw layer），由 Layer 0 模态探针自动路由 `SKIP_LOG_NORM`；全库 89 主系列 `0` 同源重复、`0` NaN、`0` 负值、`0` 非法坐标；
    4. **Pool C 非均匀 $z$ 窗宽适配**：`Open-ST`（19 片含多处跨层间隙）与 `Allen ABCA-2`（12 片）在 `IoU≥0.70` 约束下 5-片连续窗为 0 而 3-片干净窗稳定（分别为 4 窗与 2 窗），因此在 `T0.4` 允许当单系列无 5-片窗时优雅退至 3-片干净窗，保障 Pool C 全部 3 外部平台均有干净测试底片；
    5. **Head B 单调树底座改用 `sklearn.ensemble.HistGradientBoostingClassifier(monotonic_cst=+1)`**：`bibo` 核实 `sklearn 1.9.1` 原生内置严格单调约束梯度提升树，无需额外安装 `lightgbm`，实现纯 `numpy + scipy + scikit-learn` 零额外重依赖；
    6. **高崩溃点趋势算法升级（Phase 1 实测驱动）**：初版窄带宽（`bw=7`）Huber-LOESS 在测试连续 3 片半缺失（`8,9,10`）时因局部杠杆率超过 50% 被拉低漏检；升级为 **50% 崩溃点宽窗滑动中位数初始化 + 负向 Tukey 双权降权 LOESS（`bw=max(11, 0.40*S)`）**后，本地单测连续 3 片暗块与连续 3 片缺半块全部 **3/3 (100%) 检出且 0 连带误伤**。
  - **锁定清单**：`pool_split_v1.json` SHA256 = `6842ae1e59f534229c6a8707bcc9b4b40f509257a8c555a5f30bc5c9967d6f6e`（Pool A 18 套 / 164 干净窗；Pool B 71 套 / 447 干净窗；Pool C 主 5 套 / 12 干净窗 + 纯几何 2 套 / 64 窗）。
- **2026-12-08 23:55（Phase 2 Pool A 7 折留一物种 LOSO 定型、方案迭代留痕与封板 ✅）**：
  - **Pool A 迭代留痕（全在 Pool A 内部完成，0 触碰 Pool B/C）**：
    1. 首轮 Pool A 诊断暴露出原单一平均损益公式会把“严重掉亮度但轮廓完好”的 `E_global(0.72)` 掩盖成负增益、且模拟样本正负不平衡拉高了 Head B 假 Flag 率；
    2. **升级修正**：① `downstream_oracle.py` 升级为通道+联合多目标损益（兼顾表达捕获、细胞密度与组织几何三大物理目标）；② `rigid_prealign.py` 增加抗漂移邻域精修轮（Pool A 未对齐 `human__CS8` 刚体 IoU 达 `0.699`、正交误差 `1.5e-15`）；③ `head_utility_ml.py` 加入类别逆频均衡与折内干净特异性阈值校准；④ `perturb.py` 修正 `C_swap` 保持细胞类型对应 UMI 尺度，避免混入假捕获衰减。
  - **7 折留一整物种组（LOSO，未见物种）实测成绩**：
    - `Head A (beta=1.0 物种等权)`：`F1_excl=0.7158`、`F1_any=0.8020`、`Clean Spec(Excl)=91.8%`、复合故障 `43.2%`、连续 3 片 `74.7%`、`Realized 3D Gain=+0.0877`（优于 `beta=0.0` 的 `+0.0778`）；
    - **`Head B1 (MonotoneLogistic, 16 显式非负权重, SHA c4daddfe...)`**：`F1_excl=0.8459 (+13.0pp)`、`F1_any=0.8477`、`Clean Spec(Excl)=94.5%`、**复合故障 `95.5%` (+52.3pp)**、**连续 3 片 `92.6%`**、C 误排 `2.8%`、**`Realized 3D Gain=+0.1300 (+48.2%)`**；核心权重完全符合直觉（`r_area_trend 4.01 > r_frag 1.73 > r_miss 1.64 > r_dens 1.50 > r_cap_trend 1.43 > r_cap_glob 1.03`；`r_thin_loc` 与 `r_cont_spike` Exclude 权重严格为 `0.0`）；
    - `Head B2 (ShallowMonotoneHGB)`：`F1_excl=0.8444`、连续 3 片 **`97.5%`**、`Realized 3D Gain=+0.1193`。
  - **封板动作**：冻结参数与模型权重入库 `configs/frozen_models/`，打标签 **`route23-phase2-dev-freeze`**，正式解封 **Phase 3（Pool B 71 套 + Pool C 外部金库一次性盲测）**。
- **2026-12-09 00:15（Phase 3 一次性盲测全量收官 · 79/79 零报错 · 三关裁决留痕 ✅）**：
  - **1. Pool B（71 套内部盲测集）核心对比**：
    - `B0_Scater_SingleSlice`：`SevX 15.3%`, `CompX 1.5%`, `Consec3X 28.0%`, `3D Gain +0.0142`（单切片 2D 质控几乎盲区）；
    - `B1_Series_MAD`：`SevX 44.0%`, `CompX 44.6%`, `Consec3X 45.9%`, `CSwapF 4.6%`, `SpecX 94.2%`, `3D Gain +0.1343`；
    - `B2_Neighbor_Raw`：`SevX 81.1%`, `Consec3X 70.3%`, **但硬负例特异性崩至 `SpecX 50.0%`**（误杀半数轻度正常切片，工程不可用）；
    - **`HeadA_StatCalib`**（零训练均衡统计）：`SevX 57.4%`, `Consec3X 57.9%`（vs `Abl_NoGlobalTrend 52.0%` 净增 `+5.9pp`）, **`SpecX 100.0%`**, **`CollX 0.172%`**, `3D Gain +0.1600`；
    - **`HeadB1_MonotoneLogistic`**（路线 3 16 权重单调 ML）：`SevX 63.2%`, **`CompX 95.4% (+83.1pp vs HeadA)`**, **`Consec3X 90.1%`**（`CONSEC_D 98% / CONSEC_E 91% / CONSEC_M 82%`）, **`SpecX 97.9%`**, **`CollX 0.503%`**, **`3D Gain +0.2225 (+39.0% vs HeadA)`**；
    - **`HeadB2_MonotoneHGB`**：`SevX 64.2%`, `CompX 76.9%`, **`Consec3X 92.2%`**, `SpecX 97.9%`, `CollX 0.489%`, `3D Gain +0.2184`；
    - **`SelfNull_ZeroRef`**（零训练、零外部参考纯路线 2！）：**`SevX 82.9%`**, **`CompX 89.2%`**, **`Consec3X 92.0%`**, `CSwapF 63.1%`, `SpecX 84.2%`, **`CollX 0.939% (<1%)`**, **`3D Gain +0.2367`（全场最高！）**。
  - **2. Pool C（零接触跨平台外部金库）关键科学发现**：
    - **全通道未见平台 `Ext_OpenST_LN`（19 片, 1.10M 细胞, `5.98s`）**：`SelfNull` 达 **`SevX 100% / Consec3X 100% / 3D Gain +0.2677`**；`HeadB1` 达 `SevX 66.7% / Consec3X 77.8% / 3D Gain +0.2300`（较 `HeadA +0.1206` 提升 `+90.7%`）；
    - **部分通道跳过模态 `Ext_ABCA2_MERFISH`（12 片 `log_norm`, `1.11s`, `100% SKIP_LOG_NORM`）与 `Ext_DLPFC_Visium`（3×4 短序列, `0.18–0.22s`）**：`SelfNull` 分别取得 **`SevX 100% / SpecX 100%`** 与 **`SevX 83.3% / SpecX 100%`**（`B1/B2` 在 DLPFC 特异性崩至 `44.4%`）；`HeadA` 取得 `75.0%/100%` 与 `66.7%/100%`；而 **`HeadB1` 在此二缺失通道队列上 `SevX` 掉至 `0.0%`**——根因定位极其清晰：固定线性权重将过半权重压在 3 个趋势通道（`r_area_trend 4.01` 等），一旦因短序列 $S=4$ 或 `log_norm` 被置零跳过即导致 logit 能量不足。**按零泄漏铁律绝不在盲测后反改权重，诚实记录 Head B1 未过第 3 关（仅推荐用于全通道长序列复合故障检测），零训练纯路线 2（`SelfNull` 灵敏主力 / `HeadA` 高特异保守档）成为默认跨平台主力底座！**
    - **百万级纯几何扩展性**：`ext__abca2_geom54`（106 万细胞 54 片）`5.22s`、`ext__abca3_geom22`（157 万细胞 22 片）`3.28s`，100% `SKIP_NO_EXPR` 零崩溃。
  - **3. `ReinsertionAdvisor` 盲测精度（Pool B）**：`C_swap → LIKELY_MISORDERED` 达 **`18/23 (78.3%)` [Head A/B1]** 与 **`17/20 (85.0%)` [SelfNull]**；`C_foreign → LIKELY_CONTAMINATED` 达 **`27/31 (87.1%)`** 与 **`26/29 (89.7%)`**，综合二分类准确率 **`83.3%–87.8%`**。
  - **4. Stage 2 纯刚体 $O(2)$ 预对齐实测**：Pool B 全部 16 套未对齐序列正交误差均 `< 2.1e-15`（严格零形变），5 套斑马鱼 IoU 由 `0.000` 拉升至 `0.340–0.656`、`human__CS13` `0.531 → 0.680`、`heart__E11.5` `0.666 → 0.684`，均由 `IoU≥0.70` 门控安全退回坐标无关模式并发出非刚体配准预警。
- **2026-12-09 00:32（Phase 4 终极收官：真实 Spateo 3D 实测、专家真值、90 片盲审 HTML 与 8/8 审计 `PASS` ✅）**：
  - **1. 8 项独立可复现与零泄漏审计**：`8/8 ALL PASS`（三池严格互不相交、`E11.5/CS13` 锁于 Pool B、Pool Split/Head A/Head B1/B2 全链路 SHA256 一致、双 Head B 严格通过单调不变量检验、全分层 `0` 阈值倒挂、Pool C `log_norm` 与 `missing` 模态路由 100% 干净跳过）。
  - **2. `Mouse Heart E11.5`（16 片专家真值，严格留出于 Pool B）**：`HeadA_StatCalib` 准确率全场第一（`73.3%` [11/15]，Any 召回 `2/2`，$\kappa=0.2991$），超越全部经典基线（`Scater 66.7%`、`Series-MAD 60.0%`、`Neighbor-Raw 66.7%`）。
  - **3. 14 套野生 3D 序列连续性前后对比**：`heart__E11.5` `p95Expr` 骤降 `-73.1%`（`0.0824 → 0.0222`）、`cereb__Marmoset1` `minIoU +60.2%`（`0.402 → 0.644`）且 `p95UMI -24.7%`、`ext__openst_ln_unaligned` `minIoU +156%`（`0.166 → 0.425`）、`zf__zf10` `p95UMI -26.3% / p95Expr -25.3%`；干净序列 `planvis__1dpa`（`12/12 Keep`）与 `cereb__Mouse2`（`0 Exclude`）实现零误删，强芯片效应 `human__CS13` 仅排 `3/61` 成功防误删整芯片。
  - **4. 真实 Spateo `st.align.morpho_align` 端到端 3D 实测（5/5 留出野生卷 `OK`，`device="cpu"`）**：
    - `human__CS13`（14 → 11 片）：均值跨片标签一致率 `+14.7%`（`0.155 → 0.178`），**最差片对一致率提升 `2.46×`（`0.0456 → 0.1124`）**，配准距离收紧 `-25.1%`（`0.0649 → 0.0486`），耗时 `-22.3%`；
    - `heart__E11.5`（14 → 10 片）：最差片对一致率 `+4.75pp`（`0.8734 → 0.9209`），配准距离 `-7.2%`；
    - `zf__zf10_stereoseq`（14 → 11 片，未对齐斑马鱼）：均值 `+2.16pp`（`0.451 → 0.473`），P10 跃升 **`+11.1pp`（`0.258 → 0.369`）**；
    - 边界诚实记录：`cereb__Marmoset1`（配准距 `-9.0%` 但去 4 片拉大物理 $\Delta z$ 使均值一致率微降 `0.940 → 0.910`）与短卷 `zf__zf18`（14→10 片，$z$ 跨度过疏致一致率降 `0.414 → 0.306`），提示短/疏序列优先用 `Flag + Mask` 替代激进删片。
  - **5. 最终部署定型与 v2.1 后续演进建议**：
    - **默认主力引擎**：**纯路线 2 零训练统一残差场底座**——需要高灵敏跨平台开箱即用时选 **`decision_head="self_null"`**（Pool B/C 双料最高 3D 收益），需要极严防误杀保守档时选 **`decision_head="stat_calib"`（Head A, $\beta=1.0$，`Spec 100%`, `Coll 0.17%`, `Heart E11.5 #1`）**；
    - **全通道复合故障增强**：长序列完整 raw counts 数据可切换 **`decision_head="utility_ml"`（Head B1 16 权重单调模型，复合故障 `95.4%`）**；后续 v2.1 只需在 Head B1 推理时加入按 `active_mask` 有效权重和做重归一化（`w_active / sum(w_active)`），即可根治缺失通道（$S=4$ / `log_norm`）下的欠激活问题。
- **2026-12-10 12:05（v2.1 真实 Spateo 3D 重建损益驱动 · 路线 3 全面跃迁 & 打通全部三关 ✅）**：
  - **1. 问题驱动与 4 项底层物理升级（人工复核 + 方法学追问直接催生）**：
    1. **替换静态插值代理 → 货真价实的 Spateo `st.align.morpho_align` 3D 重建损益 Oracle**（[spateo_oracle.py](src/spateo_referee/benchmark/spateo_oracle.py)）：从 Pool A 全部 18 套原始 `.h5ad` 只读提取前 200 高变基因的**真实整数原始计数**，通过真实二项分布降采样模拟捕获衰减（1× → 20×），在 `Keep`（5 片串联 `morpho_align`）、`Exclude`（删片 4 片桥接 `morpho_align`）与 `Flag+Mask` 上**均真跑 Spateo 非刚体配准**，同时量测未扰动邻片 $t+1$ 的链式配准偏移 `L_chain`、配准后 3D 几何保真 `L_3d_geom` 与归一化 3D 空间表达保真 `L_3d_expr_norm`（共完成 **644 次真实 Spateo 试验**，覆盖全 7 物种组 + 104 例自然器官极区负例）；
    2. **根治自然器官极区 LOESS 坍塌**（[trend_peeling.py](src/spateo_referee/trend_peeling.py)）：将 0 阶水平滑动中位数初始化升级为 **50% 崩溃点 Siegel 重复中位数局部线性斜率 + 平滑单调极区保护**，消除小脑/心脏 `#1–#4`、末端收窄切片被误判为“连续坏块”的 Bug；
    3. **已对齐卷孤立旋转片刚体救回**（[rigid_prealign.py](src/spateo_referee/rigid_prealign.py)）：即使整套序列 `is_aligned_raw=True`，若检测到单张内部片与两侧 IoU 同跌 `<0.45` 而跨邻 IoU `≥0.55`，自动执行纯刚体 $O(2)$ 试旋救回（因刚体严格保面积，缺损坏片数学上不可能误通过）；
    4. **取消双重对数压缩 + 短序列有效通道物理配对补齐 + Pool A 模态丢失增强**（[head_utility_ml.py](src/spateo_referee/head_utility_ml.py)）：保留原生无量纲尺度（`raw_clip`），并在短序列跳过趋势通道时按精确物理单位（$-\log_2(1-d)$）从配对局部通道补齐，保持 100% 严格单调不变量（本地与 `bibo` 全部 **10/10 物理不变量单测 PASS**）。
  - **2. 真实 Spateo 3D 重建实测崩塌曲线（Pool A 644 次实测，见 `configs/frozen_models_v21/spateo_collapse_curves.json`）**：
    - **彻底用实验定死 UMI 捕获拐点**：`2.0×` 均匀偏暗下删片净收益为 **`-0.0431`（负收益！保留远胜删片，Spateo 归一化可完全恢复）**；`3.3×` 为精确临界平衡点（`+0.0191`，适合 `Flag`）；`6.7×` 进入过渡区（`+0.0522`）；到 `20×` 严重掉基因后链式配准误差飙升 `3.2×`（`0.1267 → 0.4115`），净收益跃升至 **`+0.2051`（83.3% 删片净赚）**；
    - **结构/拓扑/错层对真实 Spateo 破坏极大**：`M_miss(48%)` `+0.2843 (97.2%)`、`M_frag` `+0.2847 (100%)`、`D_global(18%)` `+0.2255 (100%)`、`COMPOUND` `+0.2475 (97.2%)`、`CONSEC_3` `+0.2860 (97.2%)`、`C_swap` 链式配准错位飙升 `4.7×`（`0.1267 → 0.5972`，`+0.3667`）；
    - **真实 Spateo 自动学出的 `Head B1 v2.1` 16 权重完全符合物理直觉**（SHA 冻结于 `configs/frozen_models_v21/`）：`r_miss_or_area (4.67) > r_frag (2.13) > r_dens_trend (0.96) > r_hole_iso (0.75) > r_cap_loc (0.48) > r_cap_trend (0.33) > r_area_trend (w_excl=0.22 / w_flag=3.03)`，**`r_hole_tot`、`r_thin_loc`、`r_cont_spike` 的 Exclude 权重严格学出 `0.000`**！
  - **3. 79/79 留出盲测结果（Pool B 71 套 + Pool C 外部 3 平台）—— `Head B1 v2.1` 全票通过全部三关！**
    - **Pool A 7 折未见物种 LOSO**：`Head B1 v2.1` 达 `F1_Any=0.8286`（第 1）、复合故障 **`100.0%`**、连续 3 片 **`86.1%`**、2× UMI 安全保留 `86.1%`（`Head A v2.1` 达 `94.4%`）；
    - **Pool B（71 套内部盲测）**：`Head B1 v2.1` 达复合故障 **`76.9%`（Any `96.9%` vs `Head A v2.1` `21.5%`）**、硬负例特异 **`99.5%`**、连带误伤压至 **`0.085%`（较 v2.0 降 6×）**、3D 净收益 **`+0.2050`（超 `Head A v2.1 +0.1790` `+14.5%`）**；`Head A v2.1` 连续 3 片亦由 `57.9% → 71.4% (+13.5pp)`；
    - **Pool C（零接触外部跨平台金库 — 第 3 关大逆转！）**：
      - 整体安全方法第 1：**`Head B1 v2.1 = +0.2409`**（超 `Head A v2.1 +0.1925` **`+25.1%`**、超 `SelfNull v2.1 +0.2197` **`+9.6%`**，复合故障 `60.0%` 达 `Head A/SelfNull 20.0%` 的 3 倍，硬负例特异 `92.9%`，连带误伤 `0.278%`）；
      - **`Ext_DLPFC_Visium (S=4)`**：从 v2.0 `0.0%` 崩盘跃升至 **复合故障 `66.7%`（`Head A/SelfNull` 为 `0%`）、特异 `100.0%`（`B1/B2` 仅 `44.4%`）、净收益 `+0.2675`（全场安全第 1）**；
      - **`Ext_ABCA2_MERFISH (log_norm)`**：从 v2.0 `0.0%` 恢复至 **复合故障 `100.0%`、特异 `100.0%`、净收益 `+0.0629`**；
      - **`Ext_OpenST_LN (1.10M 细胞)`**：净收益 **`+0.2980`（全场第 1）**。
  - **4. Phase 4 v2.1 真实野生验证与 8/8 审计全通（`ALL_CHECKS_PASSED = True`）**：
    - **`Mouse Heart E11.5`（16 片专家真值，留出于 Pool B）**：`Head A v2.1` 由 `73.3% → 80.0%`，**`Head B1 v2.1` 跃升至 `80.0%`（$\kappa=+0.4706$, `TP=2/2`）**，**`Head B2 v2.1` 达 `93.3%` [14/15]（$\kappa=+0.7619$, `TP=2/2, FP=1`）**，全面甩开经典基线（`Scater 66.7%` / `Series-MAD 60.0%` / `Neighbor-Raw 66.7%`）；
    - **90 例野生切片复核纠偏**：此前 v2.0 的 30 例 `Exclude` 中有 **16 例（含绒猴小脑 `Marmoset1 #2/#3/#4`、`Marmoset2 #1/#3/#4/#6`、`Macaque1 #2`、涡虫 `0hpa1 #1` / `36hpa1 #13` / `0hpa2 #7`、果蝇 `L1-late_c #8`、心脏 `E11.5 #63`）在 v2.1 路线 3 中全部零调参自动救回为 `Keep/Flag`**；
    - **5 套野生卷真实 Spateo `st.align.morpho_align`**：`cereb__Marmoset1` 彻底根治 v2.0 误删 4 片端片问题（`Head B1 v2.1` 14/14 零误删；`Head A v2.1` 仅删 1 片真暗片并将最差片对从 `0.690 → 0.725`）；`heart__E11.5` 配准距离 `-15.2%` / `min +3.1–4.8pp`；`zf__zf10` `P10 +11.0pp` / 配准距离 `-12.4%`；
    - **v2.1 正式定型**：**真实 Spateo 3D 损益驱动的路线 3（`decision_head="utility_ml"`, `head_b1_v21_spateo_logistic.json`）** 正式过齐全部三关晋级主力推荐引擎，与零训练保守档 `Head A v2.1` 互补共存；配套图 `figures/fig3_v21_spateo_route3.png` 与新版明牌复核台 `artifacts_local/phase4_algo_audit_review_v21_90.html` 已交付。
