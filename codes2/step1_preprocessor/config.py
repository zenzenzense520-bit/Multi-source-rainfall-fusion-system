# config.py
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "codes2"))
from utils.shared_functions import get_base_dir

# ================= 路径配置 =================
# 根目录 (优先读环境变量 DACHUANG_ROOT, 无则自动定位)
BASE_DIR = get_base_dir()

# 输入数据目录
DIR_RADAR = os.path.join(BASE_DIR, r"DATA\compressed\测雨雷达2025-07-22 08_00_00-2025-08-01 23_59_00\weather")
DIR_RUISI = os.path.join(BASE_DIR, r"DATA\compressed\睿思722-801数据\睿思722-801数据")
DIR_EC = os.path.join(BASE_DIR, r"DATA\compressed\欧洲 EC2025-07-22 08_00_00-2025-08-01 23_59_00\weather")
DIR_WG = os.path.join(BASE_DIR, r"DATA\compressed\智能网格2025-07-22 08_00_00-2025-08-01 23_59_00\weather")
DIR_DL = os.path.join(BASE_DIR, r"DATA\compressed\水利部短期预报2025-07-22 08_00_00-2025-08-01 23_59_00\weather")
DIR_CAIYUN = os.path.join(BASE_DIR, r"DATA\compressed\his_data")

# 辅助文件
SHP_PATH = os.path.join(BASE_DIR, r"DATA\shp\beijing_cgcs2000.shp")
STATION_PATH = os.path.join(BASE_DIR, r"DATA\卢亚静-257气象.xlsx")

# 输出目录
#OUT_DIR_NC = os.path.join(BASE_DIR, r"processed1\nc_v2")  # 建议用新目录避免覆盖
OUT_DIR_CLIP = os.path.join(BASE_DIR, r"processed1\clipped_v2")
OUT_DIR_NC = os.path.join(BASE_DIR, r"processed1\clipped_v2")  # 雷达数据和其他书保存到一个目录
# ================= 网格基准配置 =================
# 将生成的标准网格模板路径
MASTER_TEMPLATE_PATH = os.path.join(OUT_DIR_CLIP, "grid_template_radar.nc")
TARGET_CRS = "EPSG:4490"  # 统一坐标系  CGCS2000

# 自动创建目录
os.makedirs(OUT_DIR_NC, exist_ok=True)
os.makedirs(OUT_DIR_CLIP, exist_ok=True)
