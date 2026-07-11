# 降水预处理管线 — 领域语言

## 核心概念

**预处理器（Preprocessor）** — 处理单个降水数据源的脚本，位于 `step1_preprocesser/`。每个源一个。
_避免_: 脚本、模块（太泛）

**增量模式（Incremental Mode）** — 预处理器自动读取输出 NC 现有时间戳，只处理不在 NC 中的新时次。
_避免_: 增量更新、跳过已有

**质量门控（Quality Gate）** — 写入输出 NC 前执行的 4 项自动检查（值域/NaN/坐标/时间重复）。两种模式：warn（记录不阻断）和 reject（抛出异常阻断）。
_避免_: 质量检查、数据校验（太泛）

**审查报告（Review Report）** — 全部预处理器执行完后输出的汇总，包括状态/耗时/时次/精度。
_避免_: 结果汇总、运行报告

**并行调度（Parallel Dispatch）** — 用 ThreadPoolExecutor 同时启动多个预处理器子进程，相互隔离独立。
_避免_: 多线程运行、并行处理

## 数据源术语

**雷达** — 北京气象雷达，5-10min 频次 .tif，累加为小时均值。`radar_preprocess.py`
**睿思** — 睿思预报系统输出。`ruisi_preprocess.py`
**DL** — 水利部（Drainage/Liushui）预报。`DL_preprocess.py`
**EC** — 欧洲中心数值预报。`EC_preprocess.py`
**WG** — 智能网格预报，3h→1h 降尺度。`WG_preprocess.py`
**彩云** — 彩云天气 .nc 预报。`caiyun_preprocess.py`

## 文件

**输出 NC** — 预处理器追加写入的 NetCDF 文件，位于 `processed1/clipped_v2/`。文件名如 `rr_forecast_1h_clipped.nc`。
**模板 NC** — 标准网格模板 `grid_template_radar.nc`，所有源重投影的目标坐标系。

## 关系

- **预处理器** 运行在 **增量模式** 下，处理结果经过 **质量门控** 后追加到 **输出 NC**
- **并行调度** 同时启动多个 **预处理器**，全部完成后输出 **审查报告**
- **模板 NC** 是所有 **预处理器** 重投影时的目标网格

## 已解决的歧义

- "主文件" 之前既指 `main.py` 又指 `dispatch.py` → 已解决：`main.py` 是全量串行入口，`dispatch.py` 是增量并行调度入口
- "质量门控" 之前和 "质量检查" 混用 → 已解决：门控特指写入前的 4 项自动化校验
