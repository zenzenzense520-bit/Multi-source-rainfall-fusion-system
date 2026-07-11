---
name: precip-source
description: Process a single precipitation data source. Use when the user says 处理雷达/跑睿思/更新EC/单独处理XX源/XX源新文件，or when a pipeline step failed and a single source needs re-running.
---

# 单源预处理：6 种数据源的独立处理指南

## 生态位

**这不是批量脚本的文档页，而是让 Agent 能独立处理任意单个数据源的执行指南。**

当用户只关心一个源、或者管线中某个源失败需要重新处理时使用。
每个预处理器独立运行、自带增量检测、自带质量门控。

## 触发条件

### ✅ 激活
- "处理雷达数据" / "跑一下睿思" / "更新 EC 预报"
- "XX 源有新文件" / "水利部数据到了"
- "单独处理一下彩云"
- "上次管线中 DL 失败了，重新跑一下"

### ❌ 不激活
- "把全管线跑一遍" → 激活 `precip-pipeline`
- "所有源全部重新处理" → 使用 `scripts/run_preprocess_full.sh`
- "新增一个数据源" → 应参考本文末的注册表 + 在 config.py 中添加路径

## 数据源决策树

```
用户想处理哪个源？
├── 雷达 (radar)         → radar_preprocess.py
│   特点: 子小时→小时均值, 同一小时 ≥6 文件才生成
│   输出: rr_forecast_1h_clipped.nc
├── 睿思 (ruisi)         → ruisi_preprocess.py
│   特点: 标准 reproject→clip
│   输出: ruisi_aligned_clipped.nc
├── 水利部 (DL)          → DL_preprocess.py
│   特点: 标准 reproject→clip
│   输出: dl_forecast_clipped.nc
├── 智能网格 (WG)        → WG_preprocess.py
│   特点: 3h→1h 降尺度
│   输出: wg_forecast_1h_clipped.nc
├── EC                  → EC_preprocess.py
│   特点: 标准 reproject→clip
│   输出: ec_forecast_clipped.nc
└── 彩云 (caiyun)       → caiyun_preprocess.py
    特点: .nc 输入, 两个变量(1h/2h), 北京时→预报时效
    输出: caiyun_forecast_1h_clipped.nc (+ caiyun_forecast_2h_clipped.nc)
```

不确定用户说的源名 → 先跑 `uv run python -m utils.dispatch status` 看注册表。

## 使用方法

```bash
# 语法
uv run python codes2/step1_preprocesser/<script>.py

# 示例：处理雷达
uv run python codes2/step1_preprocesser/radar_preprocess.py

# 示例：处理彩云
uv run python codes2/step1_preprocesser/caiyun_preprocess.py
```

每个脚本运行时会：
1. 自动调用 `logger.setup_logger()` 写日志到 `logs/`
2. 扫描输入目录，提取 valid_time
3. 调用 `filter_new_tasks()` 只保留输出 NC 中不存在的时次
4. 并行重投影 → concat → clip → 质量门控 → 精度评价

## 各源特殊处理

### radar（雷达）
- **输入频率**：每 5-10 分钟一个 .tif
- **处理**：读全小时文件 → 累加 → 平均 → 小时级输出
- **阈值**：同一小时内文件数 < 6 → 跳过该小时
- **增量**：`get_existing_times()` 按小时级时间戳判断
- **输出目录**：`OUT_DIR_NC`（不同于其他源的 OUT_DIR_CLIP）

### WG（智能网格）
- **输入**：3 小时间隔 .tif
- **额外步骤**：`disaggregate_3h_to_1h()` 将 3h 降水线性插值为 1h
- **增量过滤**：基于原始 3h 文件过滤，输出 1h NC
- **注意**：输出来源字段标记为 `wg_disaggregated`

### caiyun（彩云）
- **输入**：.nc 文件，内有两个变量（`precip_1h`, `precip_2h`）
- **两个子任务**：分别处理 1h 预报和 2h 预报
- **时区**：文件名为北京时（UTC+8），转为预报时效 UTC
- **输出**：两个 NC 文件（1h / 2h）

### EC / DL / ruisi（标准流程）
- reproject 到 `grid_template_radar.nc`
- clip 到 `config.SHP_PATH`
- 通过质量门控后追加

### 验证 — 成功输出样例

处理完成后，日志末尾应看到：

```
[INFO] 质量门控通过: 新增 12 时次
[INFO] 精度评价: Bias=0.12, RMSE=1.56, Corr=0.92
[INFO] 预处理完成，共处理 12 个文件，新增 12 时次，跳过 0 个重复
```

## 检查点

### 🛑 CP-1: 运行前确认
```bash
# 输入目录是否存在？有新文件吗？
ls DATA/radar/*RR_FOR_BJ*.tif | head -5
```

### 🛑 CP-2: 运行后确认
```bash
# 输出 NC 是否正常写入
python -c "
from utils.state_tracker import get_existing_times
times = get_existing_times('processed1/clipped_v2/ec_forecast_clipped.nc')
print(f'Total times: {len(times)}')
if times:
    print(f'Range: {min(times)} ~ {max(times)}')
"
```

### 🛑 CP-3: 日志检查
```bash
Get-ChildItem logs/*.log | Sort-Object LastWriteTime -Descending | Select-Object -First 1 | % { Get-Content $_.FullName -Tail 10 }
```

## 失败模式

| 现象 | 原因 | 处理 |
|---|---|---|
| "Cannot reproject: grid mismatch" | 输入文件 CRS 与 TARGET_CRS 不一致 | 检查 `config.TARGET_CRS`（应为 4490 或 4326） |
| "No valid new tasks to process" | 所有输入文件的时间戳已在输出 NC 中 | 确认增量判断是否正确；如需重新处理，删除输出 NC 后重跑 |
| "Not enough files for hour: HH" | 雷达源该小时 < 6 个文件 | 等待更多文件到达，或调整阈值 |
| "QualityViolation: NaN ratio 0.97 > 0.95" | 该时次数据几乎全为 NaN | 检查输入文件是否损坏；或调高 `quality_config.NAN_RATIO_MAX` |
| "KeyError: 'time'" | 输入 NC 中维度名不是 "time" | 确认文件名匹配的 `time_pattern` 是否正确 |
| "FileNotFoundError: .tif" | `DIR_RADAR` 等目录路径不存在 | 检查 `config.py` 中的路径和 `TARGET_SHP` |
| OOM（内存耗尽） | ProcessPoolExecutor 并行数过多 | 减少 `config.MAX_WORKERS`，或临时改为串行 |

## 测试 Prompt

```text
用户: "跑一下雷达，看看有没有新数据"

→ 触发 precip-source (radar)
→ Agent 执行:
   1. ls DATA/radar/*RR_FOR_BJ*.tif | wc -l  → 看看有多少待处理文件
   2. uv run python codes2/step1_preprocesser/radar_preprocess.py
   3. 检查日志末尾输出
   4. 回复: "雷达预处理完成，新增 N 时次" 或 报告失败原因
```

```text
用户: "彩云数据好像有问题，帮我单独重跑一下"

→ 触发 precip-source (caiyun)
→ Agent 需先确认：
   1. 删除旧的输出 NC（`rm processed1/clipped_v2/caiyun_forecast_1h_clipped.nc`）
   2. 重新运行: uv run python codes2/step1_preprocesser/caiyun_preprocess.py
   3. 检查日志和输出 NC
```

## 新数据源接入

在 `dispatch.py` 的 `SOURCES` 列表中添加一条记录，格式：

```python
{
    "name": "new_source",
    "dir_key": "DIR_NEW",           # config.py 中的目录变量名
    "file_pattern": "*.tif",        # glob 匹配模式
    "script": "new_preprocess.py",  # 预处理器文件名（放在 step1_preprocesser/ 下）
    "output": "new_output.nc",      # 输出文件名（在 OUT_DIR_CLIP 下）
    "time_pattern": r"(\d{12})",    # 从文件名中提取 valid_time 的正则
    "time_group": -1,               # 提取哪个捕获组
}
```

然后在 `config.py` 中添加 `DIR_NEW` 的路径，并创建对应的预处理器脚本（参考已有源的模式）。
