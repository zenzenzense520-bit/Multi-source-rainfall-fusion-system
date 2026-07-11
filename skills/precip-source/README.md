# 单源预处理指南 (precip-source)

独立处理雷达、睿思、水利部、智能网格、EC、彩云中任意一个降水数据源。自带增量检测和质量门控，适合单独重跑或排查特定源的问题。

## 功能

- **6 源全覆盖** — radar / ruisi / DL / WG / EC / caiyun
- **增量感知** — 自动跳过输出 NC 中已存在的时次
- **独立运行** — 不依赖主管线，出错不影响其他源
- **质量门控** — 写入前校验值域/NaN/坐标/时间重复
- **精度评价** — 输出 Bias/RMSE/Corr

## 使用

```bash
# 处理雷达
uv run python codes2/step1_preprocesser/radar_preprocess.py

# 处理彩云
uv run python codes2/step1_preprocesser/caiyun_preprocess.py

# 查看各源状态
uv run python -m utils.dispatch status
```

## 使用示例

```
跑一下雷达，看看有没有新数据
→ 执行 radar_preprocess.py → 检查日志
```

```
彩云数据好像有问题，帮我单独重跑一下
→ 删除旧输出 NC → 重跑 → 验证
```

```
上次管线中 DL 失败了，重新跑一下
→ 单独执行 DL_preprocess.py → 确认日志正常
```

## 文件结构

```
skills/precip-source/
├── README.md     # 本文件
└── SKILL.md      # Agent 操作指南 + 决策树 + 各源特殊逻辑

预处理器: codes2/step1_preprocesser/{radar,ruisi,DL,WG,EC,caiyun}_preprocess.py
```

## 详见

- `skills/precip-pipeline/` — 全管线编排
- `skills/precip-quality/` — 质量门控与审查报告
