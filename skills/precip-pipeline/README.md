# 降水预处理管线编排 (precip-pipeline)

增量感知 + 并行执行 + 质量门控三位一体的管线编排 Skill。智能检测新增数据，跳过已处理时次，多源并行，输出审查报告。

## 功能

- **增量扫描** — 自动对比输出 NC 时间戳，只处理有新增文件的源
- **并行处理** — 最多 4 路并行，单个源失败不影响其他源
- **质量门控** — 写入前执行 4 项校验（值域/NaN/坐标/时间重复）
- **审查报告** — 处理完成后输出多源状态表，一眼判断管线是否正常
- **模板自动生成** — 首次运行时自动生成标准网格模板

## 使用

```bash
# 增量处理（推荐）
uv run python -m utils.dispatch auto

# 查看状态
uv run python -m utils.dispatch status

# 全量重新处理
scripts/run_preprocess_full.sh
```

## 使用示例

```
有新数据到了，处理一下
→ 自动扫描 → 并行处理 6 个源 → 输出审查报告
```

```
全量重新处理一遍
→ 不触发本 Skill，建议用 scripts/run_preprocess_full.sh
```

```
只跑雷达和 EC，其他源跳过
→ 建议激活 precip-source 逐一处理
```

## 文件结构

```
skills/precip-pipeline/
├── README.md     # 本文件
└── SKILL.md      # Agent 操作指南

相关文件: utils/dispatch.py, utils/state_tracker.py
```

## 详见

- `skills/precip-source/` — 单源处理指南
- `skills/precip-quality/` — 质量门控与审查报告
