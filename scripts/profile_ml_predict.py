#!/usr/bin/env python
"""对 ML 全网格推理做小样本 profiling，不写入生产输出。"""

import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "codes2"))

from step4_ml import predict


def main() -> None:
    profiler = cProfile.Profile()
    start = time.perf_counter()
    classifier, regressor = predict.load_models()
    static_features, _, _, (height, width) = predict.load_static_features()
    predict.H, predict.W = height, width
    sources = predict.load_sources()
    source_cumsum = {
        name: np.nancumsum(np.nan_to_num(data, 0), axis=0)
        for name, (data, _) in sources.items()
    }
    reference_times = predict.build_ref_timeline(sources)
    sample_times = reference_times[: min(3, len(reference_times))]

    # 修改说明：统一复用 predict.prepare_timestep_fields 与显式 grid_shape 参数，避免特征构造与生产推理漂移。
    profiler.enable()
    for reference_time in sample_times:
        src_fields, acc_fields, trend_fields = predict.prepare_timestep_fields(
            sources, source_cumsum, reference_time,
        )
        predict.infer_timestep(
            classifier,
            regressor,
            static_features,
            src_fields,
            acc_fields,
            trend_fields,
            pd.Timestamp(reference_time).hour,
            height * width,
            grid_shape=(height, width),
        )
    profiler.disable()

    elapsed = time.perf_counter() - start
    output = io.StringIO()
    pstats.Stats(profiler, stream=output).sort_stats("cumulative").print_stats(15)
    print(f"sample_steps={len(sample_times)} total_seconds={elapsed:.3f}")
    print(output.getvalue())


if __name__ == "__main__":
    main()