# 多源降水融合系统

Multi-Source Precipitation Fusion System

> 北京全域 1km 逐小时降水估计，融合测雨雷达、水利部短期预报、ECMWF 数值预报、智能网格预报与地面站点观测。
> Beijing 1km hourly precipitation estimation fusing weather radar, MWR short-term forecast, ECMWF NWP, Smart Grid forecast, and ground station observations.

---

## 快速开始 / Quick Start

```bash
# 1. 环境准备 / Environment
uv sync

# 2. 数据预处理（全量）/ Preprocess (full)
uv run python codes2/step1_preprocessor/main.py

#    或增量调度（推荐）/ Incremental dispatch (recommended)
uv run python -m codes2.utils.dispatch auto

# 3. 查看状态 / Check status
uv run python -m codes2.utils.dispatch status

# 4. VGLM 偏差校正 / Bias correction
uv run python codes2/step2_VGLM/VGLM.py

# 5. PDF 分位数映射（仅雷达）/ Quantile mapping (radar only)
uv run python codes2/step3_PDF/PDF.py

# 6. BMA 融合 / Bayesian Model Averaging
uv run python codes2/step4_BMA/train_combinatorial.py   # 训练权重 / train weights
uv run python codes2/step4_BMA/predict_best.py          # 生成产品 / predict

# 7. XGBoost ML 管线 / ML pipeline
uv run python codes2/step4_ml/train.py
uv run python codes2/step4_ml/predict.py
uv run python codes2/step4_ml/evaluate.py

# 8. 极值场景 / Extreme scenario
uv run python codes2/step5_worst_data_calculation/calculate.py

# 9. 克里金插值（站点观测 → 1km 网格，可选留一验证）/ Ordinary kriging
uv run python -m codes2.step_kriging.main --validate

# 输出目录 / Output
#   processed1/final_product/precip_bma_final.nc           (BMA 融合)
#   processed1/ml_model/precip_ml.nc                       (XGBoost 预测)
#   processed1/final_product/precip_extreme_scenario_refined.nc (极值)
#   processed1/kriging/precip_kriging.nc                   (普通克里金降水场 + 方差)
#   processed1/kriging/variogram_params.csv                (逐时次变异函数参数)
#   processed1/kriging/loo_validation.csv                  (留一交叉验证，--validate 时生成)
```

---

## 方法 / Methods

- **传统统计路径 / Statistical path**：VGLM（主链 `VGLM.py` 为带地形因子的 MLP + `log1p` 偏差校正，含熔断回滚；`Tweedie.py` 为对比实验脚本）→ PDF（经验分位数映射，仅对雷达启用）→ BMA（16 行政区经验贝叶斯 NNLS 权重求解）
- **机器学习路径 / ML path**：XGBoost 两阶段（分类器 + 强度回归器），**29 维特征**（4 源 + 3/6/12h 独占累计 × 4 源 + 1h 趋势 `delta_1h` × 4 源 + 5 地形 + `lon/lat` + `hour_sin/hour_cos`），CV 早停仅使用训练折内部尾部验证窗
- **去重雷达与无泄露折内融合实验 / Leak-free fusion benchmark**（推荐主协议）：`bash scripts/radar/fusion_experiment.sh processed1/radar_candidates/paired_20261224_110739_291041` — 在去重后的 49h 配对样本上按时间前推切分，所有单源订正（折内缩放、折内 QM）与融合（自由/归一化 NNLS、岭回归、强正则浅树/原版 XGBoost）均严格在训练折内拟合，测试折零泄露
- **历史对比实验 / Legacy contrast**：`uv run python codes2/utils/contrast_experiment.py --cv {random|time|group}` — 基于旧版未去重雷达的 PDF 产物（上游 VGLM/PDF 在全量观测上拟合，存在跨折分布泄露），仅保留作历史演进对照
- **克里金插值 / Ordinary kriging**：`codes2/step_kriging/` — 逐时次用 549 站观测拟合各向同性半变异函数（spherical / exponential / gaussian / linear 加权最小二乘自动选优），求解普通克里金权重并输出 1 km 降水场与预测方差；`--validate` 执行留一交叉验证（RMSE / Bias / Corr / MAE）
- **极值场景 / Extreme scenario**：保留原始来源追踪，无高斯平滑。Original source tracking preserved, no Gaussian smoothing.

### 克里金插值模块 / Kriging module

```bash
uv run python -m codes2.step_kriging.main              # 全量增量插值（已有时次自动跳过）
uv run python -m codes2.step_kriging.main --times 2    # 仅试跑前 2 个时次
uv run python -m codes2.step_kriging.main --validate   # 追加留一交叉验证（全部非恒定场时次）
```

- 半变异函数：spherical / exponential / gaussian / linear，按加权残差平方和自动选优，`--model` 可固定模型；块金/基台比约束在 [1%, 99%]，避免零块金高斯模型导致克里金矩阵病态。
- 求解：站点数 ≤ 600 时使用全局克里金矩阵一次分解；更大样本自动切换为最近 16 站（`--neighbors`）局部克里金。留一验证对全局模式用增广矩阵求逆一次算出全部留一预测（与逐点重解等价，快 ~150 倍）。
- 输出：`processed1/kriging/precip_kriging.nc`（`precip_kriging` 降水场 + `precip_kriging_var` 预测方差）、`variogram_params.csv`（逐时次变异函数参数，支持断点续跑合并）、`loo_validation.csv`（留一验证 RMSE / Bias / Corr / MAE）。
- 运行脚本：`bash scripts/run_kriging.sh [--validate]`。

---

## 数据源 / Data Sources

| Source | Coverage | Description |
|--------|----------|-------------|
| 测雨雷达 Radar (RR) | 133 h（旧产品）/ 84 完整小时（去重） | 北京测雨雷达 5 分钟预报/估测产品 |
| 水利部短期预报 DL | 324 h | 水利部区域短期降水预报（MWR short-term forecast） |
| 欧洲中心数值预报 EC | 493 h | ECMWF 数值天气预报（European Centre NWP） |
| 智能网格预报 WG | 468 h | 智能网格 3h→1h 均分降水预报（Smart Grid forecast） |
| 彩云 Caiyun | — | 2023 年历史数据，未参与 2025 融合 |
| 睿思 Ruisi | — | 已停更弃用 |

- 地面观测 / Station obs：549 站逐小时雨量（148 个整点小时，2025-07-23 09:00 至 07-29 12:00；源文件 `DATA/卢亚静-257气象.xlsx`，文件名中"257"为历史命名，实为 549 站）
- 网格 / Grid：358 × 465, 1 km, EPSG:4490 (CGCS2000)

---

## 工具 / Utilities

| Utility | Command | Description |
|---------|---------|-------------|
| 增量调度 | `uv run python -m codes2.utils.dispatch auto` | Only process new time steps |
| 状态查看 | `uv run python -m codes2.utils.dispatch status` | Coverage per source |
| 全量测试 | `bash scripts/run_tests.sh` | Run full pytest suite with log output |
| 无泄露融合实验 | `bash scripts/radar/fusion_experiment.sh processed1/radar_candidates/paired_20261224_110739_291041` | Leak-free in-fold calibration & fusion benchmark |
| 质量门控 | `append_ds_to_nc_with_gate()` | Auto-check range/NaN/coords/duplicates |

---

## 项目结构 / Project Structure

```
├── codes2/
│   ├── cpp_core/             # C/C++ 高性能计算核（NNLS / QM / 邻域中值）
│   ├── evaluation/           # 严格同小时原始四源时间前推评估框架
│   ├── radar/                # 雷达去重审计、显式假设重建、消融与无泄露融合实验
│   ├── step1_preprocessor/   # 6 源预处理 / 6-source preprocessing
│   ├── step2_VGLM/           # MLP 偏差校正（主链）与 Tweedie 对比脚本
│   ├── step3_PDF/            # 分位数映射 / quantile mapping
│   ├── step4_BMA/            # 16 区贝叶斯模型平均 / Bayesian averaging
│   ├── step4_ml/             # XGBoost 两阶段 / two-stage ML (29 维特征)
│   ├── step5_worst_data_calculation/ # 极值场景 / extreme scenario
│   ├── step6_visualize/      # 空间场与时序可视化
│   ├── step_kriging/         # 普通克里金站点插值与留一验证 / ordinary kriging
│   └── utils/                # 公共工具、质量门控、清单与自检
├── scripts/                  # 运行、测试与基准脚本 (.sh，日志统一输出至 logs/)
├── docs/                     # 正式实验记录、技术分析与研究手稿
├── processed1/               # 输出产物 / outputs (git-ignored)
└── DATA/                     # 输入数据 / inputs (git-ignored)
```

---

## 学术论文 / Paper

> 方法研究手稿：[基于开源GIS与多源遥感数据融合的北京市1km逐小时降水估计方法研究](docs/论文_多源降水融合_GIS.md)
> Research manuscript: "1 km hourly precipitation estimation for Beijing based on open-source GIS and multi-source data fusion."

- **边界说明 / Boundary**：手稿已完成与最新真实实验（549 站、MLP 主链、去重雷达无泄露折内融合实验）的口径对齐；原始雷达单位、`-9999` 含义、时间边界与跨事件外推仍列为未证实限制条件。详见 [docs/去重雷达无泄露融合实验.md](docs/去重雷达无泄露融合实验.md) 与 [discuss/答辩Q&A.md](discuss/答辩Q&A.md)。

---

## 关键结果 / Key Results

### 1. 主结果：去重雷达严格无泄露折内时间前推复评（推荐引用口径）

> 出处：`processed1/radar_candidates/paired_20261224_110739_291041/fusion_exp_20261225_185839_578560/scores.csv`（详见 [docs/去重雷达无泄露融合实验.md](docs/去重雷达无泄露融合实验.md)）。
> 协议：49 个完整小时 ∩ 548 站（26,852 条），按时间前推 4 折测试（合计 n = 21,372）；所有订正与融合严格在训练折内部拟合，测试折零泄露。

- **雷达去重收益**：剔除重复起报与未来起报后，雷达单源时间前推 RMSE 从旧产品的 **19.5724** 降至 **3.2744**（`end_sum` 假设，R²=+0.3615，KGE=+0.3149，TS10=0.3277）。
- **无泄露融合最优（连续误差与尺度鲁棒性）**：去 WG 的三源自由非负最小二乘（`nnls_free_3src_nowg`，雷达 + DL + EC）在全部 4 种雷达假设下均列 RMSE 第一；在 `end_sum` 与 `end_rate` 假设下均取得 **RMSE = 3.2402 / R² = +0.3748 / KGE = +0.4133 / Bias = -0.2963 / TS10 = 0.3315**，四折 R² 全正且自动吸收 12 倍单位尺度差异。四源自由 NNLS 为 **RMSE = 3.2614 / KGE = +0.4532 / Bias = -0.1187 / TS10 = 0.3348**。
- **无泄露折内 QM + 融合（强降水事件最优）**：折内仅对雷达拟合分位数映射再与四源自由 NNLS 融合（`infold_qm_radar_nnls_4src`），`end_sum` 下 RMSE = 3.3232，但强降水（≥ 10 mm/h）**TS10 达全场最高 0.3749**，**KGE 达 +0.4643**。
- **机器学习过拟合诊断**：原版 7 维 400 树深 6 XGBoost 在 `end_sum` 下 RMSE = 3.7777（R²=+0.1502）；改用无时空坐标 + 物理交互特征 + 强正则浅树（`xgb_reg_1stage_4src`）后 RMSE 降至 **3.5392**（R²=+0.2541），改善 0.2385，但在单次过程小样本上仍弱于低方差自由 NNLS。
- **普通克里金站点插值**：146 个非恒定场时次留一验证（`processed1/kriging/loo_validation.csv`）平均 **Corr = 0.5832、MAE = 0.7932**（中位 Corr = 0.6371、MAE = 0.5717）。
- **待核实前提**：原始雷达单位（累计量 vs 雨强）、`-9999` 含义、时间区间边界、源 CRS 与时区尚待提供方确认；`DATA/2025场次雨/` 的 22 场观测与当前四源产品无时间重叠，跨事件独立验证待补齐四源数据。

### 2. 历史演进对照（旧版未去重 PDF 协议，注意边界）

> ⚠️ 以下旧协议产物（`processed1/contrast_cv_*.csv`、`processed1/pseudo_independent_validation.csv`）存在两项已审计缺陷：(1) 上游雷达未去重；(2) 上游 VGLM/PDF 在全量观测上拟合，存在跨折分布泄露。仅用于说明“随机切分虚高 vs 时间切分崩溃”的方法学演进，**勿作最终无泄露融合排名**。

- **旧版 PDF 协议对比**（公共 64h / 35,072 样本）：随机 5 折下 XGBoost 均值 RMSE=2.28 / R²=+0.57，但时间前推跌至 R²=-0.69，伪独立末段留出（n=12,056）中 `XGBoost` RMSE=2.624 / R²=-0.388，而 `mean`（RMSE=2.080 / R²=+0.128）与 `BMA`（RMSE=2.082 / R²=+0.126）保持正 R²。
