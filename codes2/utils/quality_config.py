# quality_config.py — 质量门控阈值配置

from typing import Literal

# 门控模式：warn（仅警告，不阻止写入）| reject（阻止写入）
GATE_MODE: Literal["warn", "reject"] = "warn"

# 降水值下限（mm/h）
PRECIP_MIN: float = 0.0

# 降水值上限（mm/h），超过此值视为异常
PRECIP_MAX: float = 300.0

# 单时次允许的最大 NaN 比例（0~1），超过则标记异常
NAN_RATIO_MAX: float = 0.95

# 新数据允许的最大时间重复比例（0~1）
DUPLICATE_TIME_RATIO_MAX: float = 0.5

# 坐标偏差阈值（度）
COORD_TOLERANCE: float = 0.01
