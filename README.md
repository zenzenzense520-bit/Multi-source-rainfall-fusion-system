# 多源降水融合系统

Multi-Source Precipitation Fusion System

> 北京全域 1km 逐小时降水估计，融合雷达、卫星、数值预报与地面观测。
> Beijing 1km hourly precipitation estimation fusing radar, satellite, NWP and station observations.

---

## 快速开始 / Quick Start

```bash
# 1. 环境准备 / Environment
uv sync

# 2. 数据预处理（全量）/ Preprocess (full)
uv run python codes2/step1_preprocessor/main.py

#    或增量调度（推荐）/ Incremental dispatch (recommended)
uv run python -m utils.dispatch auto

# 3. 查看状态 / Check status
uv run python -m utils.dispatch status

# 4. VGLM 偏差校正 / Bias correction
uv run python codes2/step2_VGLM/VGLM.py

# 5. PDF 分位数映射（仅雷达）/ Quantile mapping (radar only)
uv run python codes2/step3_PDF/PDF.py

# 6. BMA 融合 / Bayesian Model Averaging
uv run python codes2/step4_BMA/01_bma_train_combinatorial.py   # 训练权重 / train weights
uv run python codes2/step4_BMA/02_bma_predict_best.py          # 生成产品 / predict

# 7. XGBoost ML 管线 / ML pipeline
uv run python codes2/step4_ml/config.py
uv run python codes2/step4_ml/data_loader.py
uv run python codes2/step4_ml/train.py
uv run python codes2/step4_ml/predict.py
uv run python codes2/step4_ml/evaluate.py

# 8. 极值场景 / Extreme scenario
uv run python codes2/step5_worst_data_calculation/calculate.py

# 输出目录 / Output: processed1/final_product/
#   precip_bma_final.nc           (BMA 融合)
#   precip_ml.nc                  (XGBoost 预测)
#   precip_extreme_scenario_refined.nc (极值)
```

---

## 方法 / Methods

- **传统统计路径 / Statistical path**：VGLM（MLP 偏差校正）→ PDF（分位数映射）→ BMA（贝叶斯模型平均，NNLS 求解）
- **机器学习路径 / ML path**：XGBoost 两阶段（分类器 + 回归器），12 维特征（4 源 + 5 地形 + 3 时空）
- **对比实验 / Contrast**：`codes2/utils/contrast_experiment.py` — 统一评估单源/算术平均/BMA/XGBoost，输出对比表
- **极值场景 / Extreme scenario**：保留原始来源追踪，无高斯平滑。Original source tracking preserved, no Gaussian smoothing.

---

## 数据源 / Data Sources

| Source | Coverage | Description |
|--------|----------|-------------|
| 雷达 Radar | 133 h | QPE product |
| 深度学习 DL | 324 h | Satellite retrieval |
| EC 数值预报 | 493 h | European Centre |
| 天气发生器 WG | 468 h | Statistical downscaling |
| 彩云 Caiyun | — | 2023 only, unused |
| 睿思 Ruisi | — | Deprecated |

- 地面观测 / Station obs：549 站逐小时雨量（训练/验证）549 stations hourly
- 网格 / Grid：358 × 465, 1 km, EPSG:4490 (CGCS2000)

---

## 工具 / Utilities

| Utility | Command | Description |
|---------|---------|-------------|
| 增量调度 | `uv run python -m utils.dispatch auto` | Only process new time steps |
| 状态查看 | `uv run python -m utils.dispatch status` | Coverage per source |
| 质量门控 | `append_ds_to_nc_with_gate()` | Auto-check range/NaN/coords/duplicates |
| 审查报告 | auto-generated | Summary after each full pass |

---

## 项目结构 / Project Structure

```
├── codes2/
│   ├── step1_preprocessor/   # 6 源预处理 / 6-source preprocessing
│   ├── step2_VGLM/           # MLP 偏差校正 / bias correction
│   ├── step3_PDF/            # 分位数映射 / quantile mapping
│   ├── step4_BMA/            # 贝叶斯模型平均 / Bayesian averaging
│   ├── step4_ml/             # XGBoost 两阶段 / two-stage ML
│   ├── step5_worst_calculation/ # 极值场景 / extreme scenario
│   └── utils/                # 公共工具 / shared utilities
├── scripts/                  # 运行脚本 / run scripts (.sh)
├── processed1/               # 输出产物 / outputs (git-ignored)
└── DATA/                     # 输入数据 / inputs (git-ignored)
```

---

## 学术论文 / Paper

> 研究草稿（虚构示例）：[基于开源GIS与多源遥感数据融合的北京市1km逐小时降水估计方法研究](docs/论文_多源降水融合_GIS.md)
> Draft manuscript (fictional example): "1 km hourly precipitation estimation for Beijing based on open-source GIS and multi-source data fusion."

- **内容 / Contents**：VGLM + PDF 统计订正 → BMA 组合融合 → 两阶段 XGBoost 机器学习的完整方法对比
- **说明 / Note**：文中人物与数据为虚构示例，仅供参考格式与结构

---

## 关键结果 / Key Results

- **BMA 融合 / BMA fusion**：16 区逐区 NNLS 最优权重，输出 `precip_bma_final.nc`。Per-district NNLS weights across 16 districts.
- **XGBoost 两阶段 / Two-stage XGBoost**：分类器 AUC=0.967，回归器 RMSE=2.05，R²=0.630。Classifier AUC=0.967, regressor RMSE=2.05.
- **时序泛化挑战 / Temporal generalization**：时序 CV 平均 R²≈0.0，暴露出跨时间外推的困难，持续改进中。Time-series CV exposes cross-temporal extrapolation challenge (mean R²≈0.0); under active improvement with temporal features.
