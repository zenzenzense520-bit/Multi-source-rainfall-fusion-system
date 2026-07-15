### 端到端（E2E）本地 / 服务器测试指南

目的：验证管线在目标环境上的可运行性（从数据预处理到融合产物生成），使用最小化示例数据以快速完成全流程验证。

前提
1. Python 3.9+（或项目要求的 Python 版本）
2. 安装依赖：项目使用 uv 管理依赖（README 中已有 uv sync）。如果没有 uv，请使用 pip 安装 requirements（若 repo 提供 requirements.txt/pyproject.toml，请替换相应命令）。
   - uv sync
   或：
   - python -m venv .venv
   - source .venv/bin/activate  (Linux/macOS) 或 .venv\Scripts\activate (Windows)
   - pip install -r requirements.txt
3. 确认默认分支/运行分支（本仓库默认分支为 dev）：在运行前可以切换到 dev：
   - git checkout dev

快速 E2E 测试（最小化示例）
- 目的：在不依赖原始大数据的情况下，用合成小样本验证调度、质量门控与追加写入逻辑。

步骤 1：生成合成测试数据（示例脚本）
在仓库根目录下创建 tests/generate_test_data.py，内容如下（直接在终端运行下面命令也可）：

```bash
python - <<'PY'
import os
import numpy as np
import xarray as xr
import pandas as pd

os.makedirs("DATA/test_sources", exist_ok=True)
# 生成一个 2 时次、10x10 网格的降水场示例（units mm/h）
times = pd.date_range("2025-01-01T00", periods=2, freq="H")
lat = np.linspace(39.0, 40.0, 10)
lon = np.linspace(116.0, 117.0, 10)
data = np.random.rand(len(times), len(lat), len(lon)) * 5.0  # 小雨量
ds = xr.Dataset(
    {"precip": (("time","lat","lon"), data)},
    coords={"time": times, "lat": lat, "lon": lon}
)
ds.precip.attrs["units"] = "mm/h"
# 保存为示例 NC（模拟某一数据源的输出文件名）
ds.to_netcdf("DATA/test_sources/radar_example.nc")
print("合成数据已生成：DATA/test_sources/radar_example.nc")
PY
```

（说明：脚本会在 DATA/test_sources 下生成一个示例 netCDF；不同源只需仿照命名/路径生成相应文件。）

步骤 2：配置最小环境（可临时重用项目 config）
- 编辑 codes2/step1_preprocessor/config.py（或项目实际 config），把对应源路径指向 tests 生成的数据，例如把 DIR_RADAR 指向 DATA/test_sources，并把 OUT_DIR_CLIP 指向 processed1/clip_test（便于隔离测试产物）。
- 示例（临时）：
  - DIR_RADAR = os.path.abspath("DATA/test_sources")
  - OUT_DIR_CLIP = os.path.abspath("processed1/clip_test")

步骤 3：运行增量调度（并行）
- 先运行状态查看（确认没有冲突）：
  - uv run python -m utils.dispatch status
- 触发增量并行处理（会调用 step1_preprocessor 中对应脚本）：
  - uv run python -m utils.dispatch auto
- 或全量处理（会跑所有源的预处理脚本）：
  - uv run python -m utils.dispatch all

步骤 4：检查审查报告与输出
- 观察控制台日志，或查看 logs 目录（如果存在）
- 查看 processed1/clip_test 下的输出 NC 文件（或 README 中列明的输出目录）：
  - ls processed1/clip_test
- 使用 utils.state_tracker.get_existing_times 验证时间戳：
  - python -c "from utils.state_tracker import get_existing_times; print(get_existing_times('processed1/clip_test/rr_forecast_1h_clipped.nc'))"

步骤 5：跑后续流程（可选）
- 若预处理产物ok，可执行 BMA / ML 步骤的单次训练/预测（使用 config 指向同样的输出目录并限制到少量时次）：
  - uv run python codes2/step4_BMA/01_bma_train_combinatorial.py  # 训练（可能需调整脚本以只用少量样本）
  - uv run python codes2/step4_BMA/02_bma_predict_best.py       # 预测并生成 precip_bma_final.nc

测试期望结果
- 并行预处理执行成功（控制台表示“全部预处理器执行成功”，或输出审查表中状态为 ✅）
- processed1/clip_test 目录下存在对应的输出 NC（并且 get_existing_times 返回预期的 2 个时次）
- 质量门控未以 reject 模式阻断（若想测试 reject 行为，可切换 quality_config.GATE_MODE 并注入极端数据以触发）

疑难排查小贴士
- 若某个子脚本长时间无响应：查看其 stdout/stderr 日志（dispatch 会在审查报告中输出 stderr 的最后若干行），建议在 _run_one 中设置 timeout（参考 README 的调试建议或我可以为你提交修复）。
- 若遇 netCDF 写入失败或并发问题：先在单线程模式运行（uv run python -m utils.dispatch all 并把 max_workers=1），确认是否为并发写导致的问题。

（可选）Docker 化的快速验证（如果你偏好容器化）
- 提供一个 Dockerfile，安装依赖并挂载宿主 DATA/ 与 processed1/ 到容器，运行上述生成数据与 uv 命令进行验证。若需要，我可以为你生成一个基础 Dockerfile 示例并加入 README。
