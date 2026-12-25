---
name: precip-pipeline
description: Run the full precipitation pre-processing pipeline. Use when the user says 处理新数据/跑预处理/更新预报/跑管线/调度一下，or when DATA/ has new files.
mode: pipeline
scenario: engineering
trigger: auto
tags: [precipitation, pipeline, dispatch, quality-gate, nc]
---

# 降水数据预处理管线：增量感知编排引擎

## 铁律 / Hard Constraints

- 必须先检查真实输入文件是否存在，不能在缺失数据时伪装为成功。
- 处理前优先判断输出 NC 是否已存在；已有时次应增量跳过，不做无条件全量重写。
- 任何失败都必须保留到日志，禁止静默吞掉异常或仅输出“已完成”。
- 运行脚本必须优先使用 `scripts/` 下的 `.sh` 包装器；直接调用 `python`/`uv run` 只在脚本不可用时作为兜底。
- 质量门控失败时必须输出明确原因，并让失败源独立可追踪。
- 仅对用户已明确要求的全量重建，才允许跳过增量判断；默认保持增量安全模式。
- 所有处理结果都应记录到 `logs/`，便于人工审查和回放。

## 处理哲学 / Decision Model

1. 先确认真实输入：检查 `DATA/` 中是否真的有新文件，而不是直接假设已有新数据。
2. 先判断是否增量可跳过：如果目标时次已存在，优先跳过，避免重复产物污染。
3. 先做隔离执行：每个数据源独立处理，失败只影响该源，不让单点错误拖垮整条管线。
4. 处理后做质量审查：检查值域、NaN、时间递增和网格一致性，再决定是否进入下一阶段。
5. 只有在用户明确要求“全量重建”时，才启用非增量模式。

## 生态位

**这不是 main.py 的替代品，而是增量感知 + 并行 + 门控三位一体的预处理编排引擎。**

| 对比 | main.py | 本 Skill |
|---|---|---|
| 策略 | 全量串行，一个失败全崩 | 增量并行，独立失败隔离 |
| 增量 | 不支持 | 自动检测输出 NC 时间戳，跳过已有 |
| 质量 | 无 | 写入前值域/NaN/坐标校验 |
| 审查 | 无 | 完成后输出多源审查报告 |

## 触发条件

### 可用触发语
- "处理新数据" / "新预报数据来了" / "DATA/ 目录有更新"
- "跑一下预处理" / "把管线跑一遍" / "调度一下"
- "更新源数据" / "处理雷达/EC/DL/WG"
- "有没有新的时候次需要处理" / "只处理新增时次"

### ✅ 激活
- "处理新数据" / "新预报数据来了" / "DATA/ 目录有更新"
- "跑一下预处理" / "把管线跑一遍"
- "有新文件到了，处理一下"
- 检测到 `DATA/` 目录的 `.tif` / `.nc` 文件写入事件

### ❌ 不激活
- "全量重建" / "从头处理" → 应使用 `scripts/run_preprocess_full.sh`
- "检查日志" / "看上次处理结果" → 应使用手动查看 logs/
- "新增数据源" / "接入新源" → 应参考 `precip-source` skill
- "只处理雷达" / "单独跑 EC" → 应激活 `precip-source` skill

## 管线总览

```
         ┌──────────────┐
         │ 模板生成      │  ← 00_make_template.py（无模板时才运行）
         └──────┬───────┘
                ▼
         ┌──────────────┐
         │ 扫描数据源    │  ← utils/dispatch.py :: scan_all_sources()
         │ 决定跑哪些    │    对比输出 NC 时间戳，只选有新文件的源
         └──────┬───────┘
                ▼
         ┌──────────────┐
         │ 并行处理      │  ← ThreadPoolExecutor + subprocess
         │ (max 4路)    │    每个源独立运行对应预处理器
         └──────┬───────┘
                ▼
         ┌──────────────┐
         │ 质量审查      │  ← utils/dispatch.py :: review_results()
         │ 输出报告      │    状态 ✅❌ + 耗时 + 时次范围 + 精度指标
         └──────────────┘
```

## 步骤详解（含检查点）

### Step 0: 模板生成

只在 `processed1/clipped_v2/grid_template_radar.nc` 不存在时执行。

```bash
uv run python codes2/step1_preprocesser/00_make_template.py
```

**🛑 检查点 CP0** — 确认模板生成成功：
```bash
python -c "
import xarray as xr
ds = xr.open_dataset('processed1/clipped_v2/grid_template_radar.nc')
print(f'lon: {ds.lon.values.min():.2f}~{ds.lon.values.max():.2f}')
print(f'lat: {ds.lat.values.min():.2f}~{ds.lat.values.max():.2f}')
# 预期：lon 约 115.5~117.5, lat 约 39.5~41.0
"
```

### Step 1: 扫描数据源

```bash
uv run python -m utils.dispatch status
```

**🛑 检查点 CP1** — 确认扫描结果：
```
源        已有时次    新增待处理
radar     36          12        ← 有新文件，需要处理
EC        48          0         ← 无新增，跳过
DL        24          6         ← 有新文件，需要处理
...
```
- 如果 **无任何源有新文件** → 终止管线，输出"所有源已是最新"
- 如果 **有源有新文件** → 记下需要处理的源列表，进入 Step 2

### Step 2: 并行处理

```bash
uv run python -m utils.dispatch auto
```

**🛑 检查点 CP2** — 确认处理后日志：
```bash
# 检查最近日志中是否有 QualityViolation
Select-String -Path (Get-ChildItem logs/*.log | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName -Pattern "质量门控|QualityViolation|ERROR"
```
- 零匹配 → 可进入 Step 3
- 有匹配 → 需要人工检查具体违规内容

### Step 3: 审查报告

由 `dispatch auto` 自动输出。报告示例：

```
📋 并行预处理 — 审查报告
==================================================
源         状态   耗时   输出 NC                                   精度
radar      ✅    12s    36 时次 [07-22 08:00]~[07-25 23:00]    Bias=0.12
EC         ✅    15s    48 时次 [07-22 08:00]~[07-26 11:00]    无变化
DL         ❌    3s     文件不存在                               -
```

**🛑 检查点 CP3** — 根据报告决策：
- 全部 ✅ → 管线完成
- 有 ❌ → 检查失败源的 stderr 最后 5 行，判断是重试还是跳过
- 有 ⚠️（质量门控警告）→ 检查 logs/ 中的具体违规

### 测试 Prompt

```text
用户: "有新数据来了，处理一下"

→ 触发 precip-pipeline
→ Agent 执行:
   1. uv run python -m utils.dispatch status
   2. 看输出 → radar 有 12 个新文件
   3. uv run python -m utils.dispatch auto
   4. 打印审查报告
   5. 报告全部 ✅ → 回复 "处理完成，雷达新增 12 时次，质量门控全部通过"
```

```text
用户: "全量重新处理一遍"

→ 不触发 precip-pipeline（否定条件）
→ Agent 回复: "全量重建应使用 scripts/run_preprocess_full.sh，需要我执行吗？"
```

## 失败模式

| 步骤 | 失败点 | 现象 | 处理 |
|---|---|---|---|
| CP0 | `00_make_template.py` 找不到雷达模板源文件 | ERROR: 找不到输入 .tif | 检查 `config.DIR_RADAR` 目录是否存在 |
| CP0 | 模板生成后 CP0 坐标异常 | lon/lat 范围不对 | 检查 `config.TARGET_CRS` 和输入文件 CRS |
| CP1 | `status` 命令输出空表 | 所有源目录都不存在 | 检查 `config.py` 中的路径配置 |
| CP2 | 某个预处理器子进程超时（>30min） | 审查报告显示 ❌ + timeout | 单独运行该源预处理器排查 |
| CP2 | 多个预处理器同时读写同一 NC | NC 文件损坏，无法追加 | 检查 dispatch 的 max_workers 是否过大 |
| CP2 | 磁盘空间不足 | 写入失败，OSError | 检查 `processed1/` 分区剩余空间 |
| CP3 | 审查报告解析不到精度指标 | "精度"列全空 | 预处理器 stdout 中缺少 "Bias=" 输出 |
| CP3 | 报告显示 ⚠️ 但未触发 reject | NaN 比例超过阈值但 GATE_MODE=warn | 确认是否需要切换到 reject 模式 |

## 相关文件

| 角色 | 文件 |
|---|---|
| 调度引擎 | `codes2/utils/dispatch.py` |
| 增量状态 | `codes2/utils/state_tracker.py` |
| 质量门控 | `codes2/utils/quality_gate.py` + `quality_config.py` |
| 日志 | `codes2/utils/logger.py` |
| 脚本入口 | `scripts/run_preprocess.sh`（增量） / `run_preprocess_full.sh`（全量） |
