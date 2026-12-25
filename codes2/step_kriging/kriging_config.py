"""kriging_config.py — 克里金插值模块配置

路径一律转发 codes2/config.py（唯一真相源），本模块只定义克里金专属参数。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODES2 = os.path.dirname(_HERE)
for _p in (_HERE, _CODES2):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import (  # noqa: E402
    MASTER_TEMPLATE_PATH,
    MAX_WORKERS,
    PROC,
    RAIN_THRESHOLD,
    STATION_PATH,
    TARGET_CRS,
)

from kriging_core import KrigingParams  # noqa: E402

# ================= 输入路径 =================
STATION_FILE: Path = Path(STATION_PATH)
TEMPLATE_PATH: Path = Path(MASTER_TEMPLATE_PATH)

# ================= 输出路径 =================
OUT_DIR: Path = Path(PROC) / "kriging"
OUT_NC: Path = OUT_DIR / "precip_kriging.nc"
VARIOGRAM_CSV: Path = OUT_DIR / "variogram_params.csv"
LOO_CSV: Path = OUT_DIR / "loo_validation.csv"

# ================= 变异函数拟合 =================
# "auto" 表示在 spherical/exponential/gaussian/linear 中按加权残差平方和自动选优
VARIOGRAM_MODEL: str = "auto"
N_LAGS: int = 12
# 最大滞后距离占站点包围盒对角线的比例
MAX_LAG_RATIO: float = 0.5

# ================= 求解与样本约束 =================
DEFAULT_PARAMS = KrigingParams(
    n_neighbors=16,
    max_distance_km=None,
    mode="auto",
    max_global_stations=600,
    jitter=1e-10,
    chunk_size=20000,
)
# 单时次参与插值的最低站点数，低于此值该时次输出 NaN
MIN_STATIONS: int = 8
# 留一交叉验证最多抽取的时次数（None 表示全部；全局矩阵求逆法下全量 LOO 只需数分钟）
LOO_MAX_TIMES: int | None = None
# 并行时次数量（引用全局并发配置，避免重复估算）
MAX_WORKERS: int = MAX_WORKERS

RAIN_THRESHOLD: float = RAIN_THRESHOLD
TARGET_CRS: str = TARGET_CRS


def ensure_dirs() -> None:
    """创建输出目录"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
