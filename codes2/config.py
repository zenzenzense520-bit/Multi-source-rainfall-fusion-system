"""codes2/config.py — 唯一配置真相源

所有路径和训练参数集中在此定义。其他 config 文件转发至此。
"""

import os
import sys
from pathlib import Path

_codes2 = os.path.dirname(os.path.abspath(__file__))
if _codes2 not in sys.path:
    sys.path.insert(0, _codes2)

from utils.memory import resolve_max_workers
from utils.shared_functions import get_base_dir

# ================= 根目录 =================
BASE_DIR = Path(get_base_dir())

# ================= 输入数据目录（预处理用）=================
DIR_RADAR  = BASE_DIR / "DATA" / "compressed" / "测雨雷达2025-07-22 08_00_00-2025-08-01 23_59_00" / "weather"
DIR_RUISI  = BASE_DIR / "DATA" / "compressed" / "睿思722-801数据" / "睿思722-801数据"
DIR_EC     = BASE_DIR / "DATA" / "compressed" / "欧洲 EC2025-07-22 08_00_00-2025-08-01 23_59_00" / "weather"
DIR_WG     = BASE_DIR / "DATA" / "compressed" / "智能网格2025-07-22 08_00_00-2025-08-01 23_59_00" / "weather"
DIR_DL     = BASE_DIR / "DATA" / "compressed" / "水利部短期预报2025-07-22 08_00_00-2025-08-01 23_59_00" / "weather"
DIR_CAIYUN = BASE_DIR / "DATA" / "compressed" / "his_data"

# ================= 辅助文件 =================
SHP_PATH     = BASE_DIR / "DATA" / "shp" / "beijing_cgcs2000.shp"
STATION_PATH = BASE_DIR / "DATA" / "卢亚静-257气象.xlsx"

# ================= DEM / 地形 =================
DEM_DIR = BASE_DIR / "DATA" / "DEM_related"
TERRAIN_FILES = [
    "elevation_aligned.tif", "slope_aligned.tif", "aspect_aligned.tif",
    "roughness_aligned.tif", "tpi_aligned.tif", "tri_aligned.tif",
]
TERRAIN_NAMES = ["elev", "slope", "rough", "tpi", "tri"]

# ================= 输出目录 =================
PROC             = BASE_DIR / "processed1"
OUT_DIR_CLIP     = PROC / "clipped_v2"
OUT_DIR_NC       = OUT_DIR_CLIP
OUT_DIR_ML       = PROC / "ml_model"

# ================= 模板 =================
MASTER_TEMPLATE_PATH = OUT_DIR_CLIP / "grid_template_radar.nc"

# ================= 项目版本与元数据 =================
VERSION = "1.3.0"
PROJECT_NAME = "Multi-source Precipitation Fusion System"
PROJECT_DOI = None

# ================= 系统配置 =================
TARGET_CRS     = "EPSG:4490"
GRID_SHAPE     = (358, 465)
RAIN_THRESHOLD = 0.1
# 并行 worker 数（单一真相源）：
# 优先环境变量 DACHUANG_MAX_WORKERS，其次基于可用内存动态估算，上限默认 4。
# 各脚本/模块一律引用 config.MAX_WORKERS，禁止重复 os.cpu_count()-2。
MAX_WORKERS = resolve_max_workers()
# 外层并行调度（dispatch.py 子进程并发）同样受内存约束
DISPATCH_MAX_WORKERS = MAX_WORKERS

# ================= 时序特征窗口（小时） =================
ACC_WINDOWS = [3, 6, 12]

# ================= 数据源定义（ML 用） =================
DATA_SOURCES = {
    "radar": {"file": "rr_forecast_1h_clipped.nc", "var": "rr_precip"},
    "dl":    {"file": "dl_forecast_clipped.nc",      "var": "dl_precip"},
    "ec":    {"file": "ec_forecast_clipped.nc",      "var": "ec_precip"},
    "wg":    {"file": "wg_forecast_1h_clipped.nc",   "var": "wg_precip"},
}

# ================= MB 向后兼容别名 =================
DATA       = BASE_DIR / "DATA"
SHP        = SHP_PATH
CLIP       = OUT_DIR_CLIP
STATION_FILE = STATION_PATH
OUT_DIR    = OUT_DIR_ML
EVENT_DIR  = DATA / "2025年多场次"
BASE       = BASE_DIR

# ================= ML 训练参数 =================
XGB_PARAMS_CLF = {
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
}

XGB_PARAMS_REG = {
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
}

# ================= 自动创建目录 =================
OUT_DIR_CLIP.mkdir(parents=True, exist_ok=True)
OUT_DIR_ML.mkdir(parents=True, exist_ok=True)
