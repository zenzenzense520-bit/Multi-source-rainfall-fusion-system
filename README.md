# 多源降水融合系统

Multi-Source Precipitation Fusion System

北京全域 1km 逐小时降水估计，融合雷达、卫星、数值预报与地面观测。

## 快速开始

```bash
# 1. 环境准备
uv sync                     # 安装依赖

# 2. 数据预处理（全量）
uv run python codes2/step1_preprocessor/main.py

# 或增量调度（推荐，只处理新时次）
uv run python -m utils.dispatch auto

# 3. 查看预处理状态
uv run python -m utils.dispatch status

# 4. VGLM 偏差校正
uv run python codes2/step2_VGLM/VGLM.py

# 5. PDF 分位数映射（仅雷达）
uv run python codes2/step3_PDF/PDF.py

# 6. BMA 融合
uv run python codes2/step4_BMA/01_bma_train_combinatorial.py   # 训练权重
uv run python codes2/step4_BMA/02_bma_predict_best.py          # 生成融合产品

# 7. XGBoost ML 管线
uv run python codes2/step4_ml/config.py                        # 配置
uv run python codes2/step4_ml/data_loader.py                   # 数据准备
uv run python codes2/step4_ml/train.py                         # 训练
uv run python codes2/step4_ml/predict.py                       # 预测
uv run python codes2/step4_ml/evaluate.py                      # 评估

# 8. 极值场景
uv run python codes2/step5_worst_data_calculation/calculate.py

# 输出目录：processed1/final_product/
#   - precip_bma_final.nc          (BMA 融合)
#   - precip_ml.nc                 (XGBoost 预测)
#   - precip_extreme_scenario_refined.nc (极值)
```

## 方法

- **传统统计路径**：VGLM（MLP 偏差校正）→ PDF（分位数映射）→ BMA（贝叶斯模型平均，NNLS 求解）
- **机器学习路径**：XGBoost 两阶段（分类器 + 回归器），12 维特征（4 源 + 5 地形 + 3 时空）
- **极值场景**：保留原始来源追踪，无高斯平滑

## 数据源

| 源 | 时效 | 说明 |
|---|---|---|
| 雷达 (radar) | 133 h | QPE 产品 |
| 深度学习 (dl) | 324 h | 卫星反演 |
| EC 数值预报 (ec) | 493 h | 欧洲中心 |
| 天气发生器 (wg) | 468 h | 统计降尺度 |
| 彩云 (caiyun) | — | 2023 年，暂未使用 |
| 睿思 (ruisi) | — | 已弃用 |

- 地面观测：549 站逐小时雨量（用于训练/验证）
- 网格：358 × 465，1km 分辨率，EPSG:4490（CGCS2000）

## 工具

- **增量调度**：`uv run python -m utils.dispatch auto` — 只处理新时次
- **状态查看**：`uv run python -m utils.dispatch status` — 各源数据覆盖情况
- **质量门控**：写入前自动检查值域/NaN/坐标/时间重复，支持 warn/reject 模式
- **审查报告**：全部预处理完成后输出汇总（状态/耗时/时次/精度）

## 项目结构

```
├── codes2/
│   ├── step1_preprocessor/   # 6 源预处理
│   ├── step2_VGLM/           # MLP 偏差校正
│   ├── step3_PDF/            # 分位数映射
│   ├── step4_BMA/            # 贝叶斯模型平均
│   ├── step4_ml/             # XGBoost 两阶段
│   ├── step5_worst_data_calculation/ # 极值场景
│   └── utils/                # 公共工具（调度/日志/质量门控）
├── scripts/                  # 运行脚本（.sh）
├── processed1/               # 输出产物（git-ignored）
└── DATA/                     # 输入数据（git-ignored）
```

## 关键结果

- BMA 融合：16 区逐区 NNLS 最优权重，输出 `precip_bma_final.nc`
- XGBoost 两阶段：分类器 AUC=0.967，回归器 RMSE=2.05，R²=0.630
- 时序交叉验证暴露跨时间泛化挑战（平均 R²≈0.0），通过加入时序特征等方式持续改进中
