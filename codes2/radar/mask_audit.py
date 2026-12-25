"""修改：检查选中雷达影像的 nodata 掩膜是否随时间大幅变化。"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio

from codes2.config import DIR_RADAR
from codes2.utils.logger import get_logger
from .index import hourEndFor, scanRadarFiles, selectLatestAvailable


logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="只读检查一小时的雷达原始掩膜")
    parser.add_argument("--source", type=Path, default=DIR_RADAR)
    parser.add_argument("--hour-end", required=True)
    parser.add_argument("--timestamp-role", choices=("start", "end"), required=True)
    args = parser.parse_args()
    hour = datetime.fromisoformat(args.hour_end)
    candidates, invalid = scanRadarFiles(args.source)
    selected, decisions = selectLatestAvailable(candidates)
    if invalid or any(item.status == "ambiguous_tie" for item in decisions):
        raise ValueError("索引含无效或歧义文件，停止掩膜分析")
    files = sorted((item for item in selected
                    if hourEndFor(item.validTime, args.timestamp_role) == hour),
                   key=lambda item: item.validTime)
    if len(files) != 12:
        raise ValueError(f"{hour} 仅有 {len(files)} 个选中时次，不足 12")
    masks: list[np.ndarray] = []
    for item in files:
        with rasterio.open(item.path) as raster:
            values = raster.read(1, masked=True)
            valid = ~np.ma.getmaskarray(values)
            observed = np.asarray(values.data[valid], dtype=np.float32)
            masks.append(valid)
            logger.info("%s lead=%d finite=%d/%d zero=%d min=%.4f p99=%.4f max=%.4f",
                        item.validTime, item.leadMinutes, observed.size, valid.size,
                        int(np.sum(observed == 0)), float(observed.min()) if observed.size else float("nan"),
                        float(np.quantile(observed, .99)) if observed.size else float("nan"),
                        float(observed.max()) if observed.size else float("nan"))
    logger.info("12 帧原始掩膜交集=%d、并集=%d、网格=%d",
                int(np.logical_and.reduce(masks).sum()),
                int(np.logical_or.reduce(masks).sum()), masks[0].size)


if __name__ == "__main__":
    main()
