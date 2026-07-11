# 质量门控与审查 (precip-quality)

数据写入前的最后防线 + 处理完成后的回顾报告。两阶段设计：写入前 4 项自动化校验阻断坏数据，写入后审查报告提供全局状态概览。

## 功能

- **值域校验** — 降水 ≥ 0mm 且单小时 < 300mm（可调）
- **NaN 比例** — 超过 95% NaN 时告警/阻断
- **坐标检查** — lon/lat 维度必须存在
- **时间去重** — 新数据内部重复时次占比限制
- **审查报告** — 管线完成后输出状态表（✅/⚠️/❌）
- **两种模式** — warn（记录不阻断）/ reject（严格阻断）

## 使用

```bash
# 查看最近日志中的门控记录
Select-String -Path (Get-ChildItem logs/*.log | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName -Pattern "质量门控|QualityViolation"

# 检查输出 NC 完整性
python -c "from utils.state_tracker import get_existing_times; times = get_existing_times('processed1/clipped_v2/ec_forecast_clipped.nc'); print(f'{len(times)} times')"
```

## 使用示例

```
管线跑完了，结果怎么样？
→ 查找审查报告 → 按状态总结
```

```
为什么有门控警告？是数据问题还是阈值太严？
→ 定位具体违规行 → 判断类型 → 建议修正
```

```
帮我调成严格模式，有问题的数据不要写进去
→ quality_config.py GATE_MODE 改为 reject
```

## 文件结构

```
skills/precip-quality/
├── README.md            # 本文件
└── SKILL.md             # Agent 操作指南 + 失败模式表

相关文件: utils/quality_gate.py, utils/quality_config.py
```

## 详见

- `skills/precip-pipeline/` — 全管线编排
- `skills/precip-source/` — 单源处理指南
