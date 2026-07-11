---
name: precip-quality
description: Validate data quality and review pipeline results. Use when the user says 检查质量/看审查报告/门控触发了/管线结果怎样/有没有告警，or auto-triggered after each dispatch run.
---

# 质量门控与审查：数据校验 + 结果报告

## 生态位

**这不是一个可选的检验步骤，而是整个管线不输出坏数据的最后防线。**

两阶段设计：
1. **写入前** — 4 项自动化校验，阻止/警告无效数据进入 NC
2. **写入后** — 审查报告，让用户和 Agent 一眼判断管线是否正常

## 触发条件

### ✅ 主动触发
- "检查一下刚才处理的数据质量"
- "看下审查报告" / "管线结果怎么样"
- "有没有质量告警" / "门控有没有触发"

### ✅ 被动触发（Agent 自动执行）
- `append_ds_to_nc_with_gate` 被预处理器调用时（每次写入前）
- `dispatch auto` / `dispatch all` 执行完毕后（输出审查报告）

### ❌ 不触发
- "帮我调大 NaN 阈值" → 应修改 `quality_config.py`
- "关掉门控" → 设置 `GATE_MODE = "warn"`（warn 模式下不阻断，但不建议完全关闭）

---

## 阶段 1：写入前 — 质量门控

### 4 项检查

| # | 检查 | 方法 | 阈值（可在 `quality_config.py` 中按源调整） |
|---|---|---|---|
| 1 | 值域 | `np.nanmin / np.nanmax` | `PRECIP_MIN=0.0`（降水 ≥ 0）`PRECIP_MAX=300.0`（单小时 < 300mm） |
| 2 | NaN 比例 | 每时次 NaN 像素占比 | `NAN_RATIO_MAX=0.95`（允许 95% 空值） |
| 3 | 坐标完整性 | lon/lat 维度是否存在 | 无坐标 → 直接 reject |
| 4 | 时间重复 | 新数据内部重复时次占比 | `DUPLICATE_TIME_RATIO_MAX=0.5` |

### 模式

在 `quality_config.py` 中设置：

```python
GATE_MODE = "warn"   # 默认：违规写日志警告，不阻断写入
# GATE_MODE = "reject"  # 严格：抛出 QualityViolation，写入被中断
```

### 门控触发时的日志输出

warn 模式下：
```
[WARN] 质量门控: 时次 2024-07-22 12:00 降水值 320.5mm 超出阈值 PRECIP_MAX=300.0
[WARN] 质量门控: 时次 2024-07-22 13:00 NaN 占比 0.97 > 0.95
[INFO] 写入继续（GATE_MODE=warn）
```

reject 模式下：
```
[ERROR] 质量门控: 时次 2024-07-22 13:00 NaN 占比 0.97 > 0.95
[ERROR] QualityViolation: 写入被阻断
Traceback (most recent call last):
  ...
QualityViolation: NaN ratio 0.97 exceeds threshold 0.95
```

---

## 阶段 2：写入后 — 审查报告

### 报告结构

由 `dispatch auto` / `dispatch all` 自动输出：

```
==================================================
📋 并行预处理 — 审查报告
==================================================
源         状态   耗时   输出 NC                                   精度
--------------------------------------------------------------
radar      ✅    12s    36 时次 [07-22 08:00]~[07-25 23:00]   Bias=0.12, RMSE=1.56
EC         ✅    15s    48 时次 [07-22 08:00]~[07-26 11:00]   无变化
WG         ✅    6s     36 时次 [07-22 08:00]~[07-25 23:00]
DL         ⚠️    9s     72 时次 [07-22 08:00]~[07-25 23:00]   (质量门控: 2 条警告)
caiyun     ❌    3s     文件不存在                               -

🏁 全部预处理器执行完成 — 状态: 4/5 成功

========== 失败诊断 ==========
caiyun:
  Error: 输入目录不存在: /path/to/caiyun
```

### 解读报告

| 状态 | 含义 | 后续动作 |
|---|---|---|
| ✅ | 正常完成，门控未触发或阈值内 | 无需处理 |
| ⚠️ | 完成但有门控警告（warn 模式） | 查看 logs/ 中具体违规内容 |
| ❌ | 预处理器失败 | 查看"失败诊断"部分，手动重跑 |
| 无变化 | 源无新增文件 | 无需处理 |

### 报告决策建议

```
Scenario A: 全部 ✅ → "管线处理完成，所有源正常"
Scenario B: 部分 ⚠️ → "处理完成，但有 N 个质量警告，建议查看日志确认"
Scenario C: 有 ❌ → "N 个源处理失败，失败原因: ...，需要重新处理吗？"
Scenario D: 全部无变化 → "所有源已是最新，无需处理"
```

---

## 检查点

### 🛑 门控触发后
```bash
# 查看最近日志中的门控记录
Select-String -Path (Get-ChildItem logs/*.log | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName -Pattern "质量门控|QualityViolation"
```

### 🛑 审查报告后
```bash
# 确认输出 NC 完整性
python -c "
from utils.state_tracker import get_existing_times
for name, path in [('radar', 'rr_forecast_1h_clipped.nc'), ('ec', 'ec_forecast_clipped.nc')]:
    times = get_existing_times(f'processed1/clipped_v2/{path}')
    print(f'{name}: {len(times)} times')
"
```

### 🛑 定期维护
```bash
# 检查本地磁盘用量，避免 NC 文件无限制增长
python -c "
import os; size = sum(os.path.getsize(f'processed1/clipped_v2/{f}') for f in os.listdir('processed1/clipped_v2/') if f.endswith('.nc')); print(f'{size/1024/1024:.0f} MB')
"
```

---

## 失败模式（门控相关）

| 现象 | 原因 | 处理 |
|---|---|---|
| 大量 ⚠️ NaN 比例过高 | 输入文件覆盖超出 SHP 裁切边界的区域 | 检查 SHP 裁切是否正常，加大 `NAN_RATIO_MAX` |
| 报告显示 ❌ + "写入被锁定" | 另一个进程正在读取同一个 NC 文件 | 等待或 kill 占用进程 |
| 精度指标列全为空 | 预处理器 stdout 中未输出 "Bias=" 格式 | 检查预处理器中的精度评价代码 |
| 报告输出为空表 | 所有源的 `dir_key` 在 config.py 中不存在 | 检查 config.py 中是否定义了 `DIR_RADAR` 等变量 |
| 报告缺失某个源 | 该源未在 `SOURCES` 中注册 | 检查 dispatch.py 的 SOURCES 列表 |
| quality_gate.py import 时报错 | Python 环境缺少依赖 | `pip install xarray numpy` |

## 测试 Prompt

```text
用户: "管线跑完了，结果怎么样？"

→ 触发 precip-quality
→ Agent 执行:
   1. 查找最近日志: Get-ChildItem logs/*.log | Sort-Object LastWriteTime | Select-Object -Last 1
   2. 搜索审查报告部分
   3. 按状态分类汇报:
    - ✅ 源: "雷达 12 时次，正常"
    - ❌ 源: "彩云失败，原因是..."
   4. 回复: 摘要 + 建议
```

```text
用户: "为什么有门控警告？是数据问题还是阈值太严？"

→ 触发 precip-quality
→ Agent 执行:
   1. 找出具体违规日志行
   2. 判断类型:
      - 值域超限 → 检查输入文件是否为极端天气
      - NaN 过高 → 检查裁切是否正常
      - 时间重复 → 检查是否为重复处理
   3. 回复: 原因 + 建议（调阈值 / 修数据 / 跳过该时次）
```

```text
用户: "帮我调成严格模式，有问题的数据不要写进去"

→ 触发 precip-quality
→ Agent 检查:
   1. 当前 GATE_MODE 是什么
   2. 如果是 warn → 修改 quality_config.py 为 reject
   3. 回复: "已改为 reject 模式，下次门控违规会阻断写入"
```
