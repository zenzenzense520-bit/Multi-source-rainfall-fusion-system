"""main.py — 克里金插值模块入口（站点观测 → 1km 网格降水场）

用法：
    uv run python -m codes2.step_kriging.main                # 全量插值
    uv run python -m codes2.step_kriging.main --validate     # 同时做留一验证
    uv run python -m codes2.step_kriging.main --times 10     # 只处理前 10 个时次
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import kriging_config as cfg  # noqa: E402
from gridding import (  # noqa: E402
    build_dataset,
    fit_model_for_time,
    interpolate_one_time,
    is_constant_field,
    load_grid_template,
    lonlat_to_km,
)
from kriging_core import KrigingParams  # noqa: E402
from validate import run_loo_validation  # noqa: E402
from utils.logger import get_logger  # noqa: E402
from utils.shared_functions import load_station_data  # noqa: E402
from utils.state_tracker import append_ds_to_nc, get_existing_times  # noqa: E402

logger = get_logger("step_kriging")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="普通克里金站点插值")
    parser.add_argument("--times", type=int, default=None, help="只处理前 N 个时次")
    parser.add_argument("--model", default=cfg.VARIOGRAM_MODEL, help="变异函数模型或 auto")
    parser.add_argument("--neighbors", type=int, default=cfg.DEFAULT_PARAMS.n_neighbors)
    parser.add_argument("--validate", action="store_true", help="执行留一交叉验证")
    parser.add_argument("--no-write", action="store_true", help="只验证，不写 NC")
    return parser.parse_args(argv)


def build_params(args: argparse.Namespace) -> KrigingParams:
    base = cfg.DEFAULT_PARAMS
    return KrigingParams(
        n_neighbors=args.neighbors,
        max_distance_km=base.max_distance_km,
        mode=base.mode,
        max_global_stations=base.max_global_stations,
        jitter=base.jitter,
        chunk_size=base.chunk_size,
    )


def run_interpolation(
    df_stn: pd.DataFrame, grid, params: KrigingParams, args: argparse.Namespace
) -> pd.DataFrame:
    """逐时次插值并增量写入 NC"""
    targets_km = grid.targets_km()
    existing = get_existing_times(str(cfg.OUT_NC))
    times = np.sort(df_stn["time"].unique())
    if args.times:
        times = times[: args.times]

    records: list[dict] = []
    for t in tqdm(times, desc="克里金插值", unit="时次"):
        ts = pd.Timestamp(t)
        sub = df_stn[df_stn["time"] == t].dropna(subset=["lon", "lat", "obs"])
        if len(sub) < cfg.MIN_STATIONS:
            logger.warning("时次 %s 站点数 %d 不足 %d，跳过", ts, len(sub), cfg.MIN_STATIONS)
            continue
        if ts in existing:
            logger.info("时次 %s 已存在，恢复参数记录", ts)
            values = sub["obs"].to_numpy(dtype=np.float64)
            model = None
            if not is_constant_field(values):
                coords_km = lonlat_to_km(
                    sub["lon"].to_numpy(), sub["lat"].to_numpy(), grid.lon0, grid.lat0
                )
                model = fit_model_for_time(
                    coords_km,
                    values,
                    args.model,
                    cfg.N_LAGS,
                    cfg.MAX_LAG_RATIO,
                )
            try:
                with xr.open_dataset(cfg.OUT_NC, engine="h5netcdf") as output:
                    field = output["precip_kriging"].sel(time=ts).values
            except Exception as exc:
                raise RuntimeError(f"读取已存在时次 {ts} 的克里金输出失败") from exc
            records.append(
                {
                    "time": ts,
                    "n_station": len(sub),
                    "model": model.model if model else "constant",
                    "nugget": model.nugget if model else 0.0,
                    "sill": model.sill if model else 0.0,
                    "range_km": model.range_ if model else 0.0,
                    "mean": float(np.nanmean(field)),
                    "max": float(np.nanmax(field)),
                }
            )
            continue
        try:
            field, var, model, n_station = interpolate_one_time(
                sub, grid, targets_km, params, args.model, cfg.N_LAGS, cfg.MAX_LAG_RATIO
            )
        except Exception as exc:
            logger.error("时次 %s 插值失败: %s", ts, exc)
            continue

        records.append(
            {
                "time": ts,
                "n_station": n_station,
                "model": model.model if model else "constant",
                "nugget": model.nugget if model else 0.0,
                "sill": model.sill if model else 0.0,
                "range_km": model.range_ if model else 0.0,
                "mean": float(np.nanmean(field)),
                "max": float(np.nanmax(field)),
            }
        )
        if args.no_write:
            continue
        ds = build_dataset(ts, grid, field, var)
        append_ds_to_nc(ds, cfg.OUT_NC, dim="time")
    return pd.DataFrame(records)


def save_summary(summary: pd.DataFrame, path: str | os.PathLike) -> pd.DataFrame:
    """合并已有变异函数参数表并按时间排序，支持断点续跑不丢历史时次"""
    if summary.empty:
        return summary
    path = Path(path)
    merged = summary.copy()
    merged["time"] = pd.to_datetime(merged["time"])
    if path.exists():
        try:
            old = pd.read_csv(path, parse_dates=["time"])
        except Exception as exc:
            logger.warning("读取已有变异函数参数表失败，将覆盖重写: %s", exc)
            old = pd.DataFrame()
        if not old.empty:
            merged = pd.concat([old, merged], ignore_index=True)
    merged = (
        merged.drop_duplicates(subset="time", keep="last")
        .sort_values("time")
        .reset_index(drop=True)
    )
    merged.to_csv(path, index=False, encoding="utf-8")
    return merged


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg.ensure_dirs()
    logger.info("站点文件: %s", cfg.STATION_FILE)
    logger.info("网格模板: %s", cfg.TEMPLATE_PATH)
    logger.info("输出 NC : %s", cfg.OUT_NC)

    df_stn = load_station_data(str(cfg.STATION_FILE))
    if df_stn is None or df_stn.empty:
        logger.error("站点数据读取失败，终止")
        return 1

    grid = load_grid_template(cfg.TEMPLATE_PATH)
    logger.info("网格尺寸: %d x %d", *grid.shape)
    params = build_params(args)

    summary = run_interpolation(df_stn, grid, params, args)
    if not summary.empty:
        summary = save_summary(summary, cfg.VARIOGRAM_CSV)
        logger.info("变异函数参数已写入 %s（共 %d 个时次）", cfg.VARIOGRAM_CSV, len(summary))

    if args.validate:
        loo = run_loo_validation(
            df_stn,
            params,
            args.model,
            cfg.N_LAGS,
            cfg.MAX_LAG_RATIO,
            grid.lon0,
            grid.lat0,
            cfg.MIN_STATIONS,
            cfg.LOO_MAX_TIMES,
        )
        loo.to_csv(cfg.LOO_CSV, index=False, encoding="utf-8")
        logger.info(
            "留一验证: RMSE=%.4f Bias=%+.4f Corr=%.4f（%d 个时次）→ %s",
            loo["rmse"].mean(),
            loo["bias"].mean(),
            loo["corr"].mean(),
            len(loo),
            cfg.LOO_CSV,
        )
    logger.info("克里金插值完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
