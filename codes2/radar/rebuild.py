"""修改：按显式物理假设重建独立候选 NC；旧雷达产品永不覆盖。"""

import argparse
from collections import defaultdict
import csv
from datetime import datetime
import logging
import os
from pathlib import Path
import tempfile

import numpy as np
import rioxarray
from rasterio.enums import Resampling
import xarray as xr

from codes2.config import DIR_RADAR, MASTER_TEMPLATE_PATH, OUT_DIR_NC
from codes2.utils.logger import get_logger
from .index import RadarFile, hourEndFor, makeHourCoverage, scanRadarFiles, selectLatestAvailable


logger = get_logger(__name__)


def collectCompleteHours(
    selected: list[RadarFile], timestampRole: str,
) -> list[tuple[datetime, tuple[RadarFile, ...]]]:
    grouped: dict[datetime, list[RadarFile]] = defaultdict(list)
    for item in selected:
        grouped[hourEndFor(item.validTime, timestampRole)].append(item)
    complete = {item.hourEnd for item in makeHourCoverage(selected, timestampRole) if item.complete}
    return [
        (hour, tuple(sorted(grouped[hour], key=lambda item: item.validTime)))
        for hour in sorted(complete)
    ]


def loadGrid(
    path: Path, template: xr.DataArray, sourceCrs: str | None, nodataRole: str,
) -> np.ndarray:
    try:
        with rioxarray.open_rasterio(path, masked=True) as opened:
            source = opened.squeeze(drop=True)
            if source.rio.crs is None:
                if sourceCrs is None:
                    raise ValueError("原始 TIF 缺少 CRS，需显式提供 --source-crs")
                source = source.rio.write_crs(sourceCrs)
            elif sourceCrs is not None and str(source.rio.crs) != sourceCrs:
                raise ValueError(f"TIF 自带 CRS {source.rio.crs} 与显式参数 {sourceCrs} 不一致")
            matched = source.rio.reproject_match(template, resampling=Resampling.nearest)
            values = np.asarray(matched.values, dtype=np.float32).copy()
            nodata = matched.rio.nodata
            if nodata is not None and np.isfinite(nodata):
                values[values == nodata] = np.nan
            # 修改：原始 RR 的 nodata 为 -9999；保留重投影后的缺测掩膜。
            values[(values == -9999) | (values == -99999)] = np.nan
            if nodataRole == "zero":
                values[~np.isfinite(values)] = 0
            elif nodataRole != "missing":
                raise ValueError("nodataRole 必须显式为 zero 或 missing")
            if values.shape != template.shape:
                raise ValueError(f"重投影形状 {values.shape} 不等于模板 {template.shape}")
            if np.isfinite(values).any() and np.nanmin(values) < 0:
                raise ValueError("有效像元含负雨量")
            return values
    except Exception as error:
        raise RuntimeError(f"读取/重投影失败：{path}：{error}") from error


def aggregateHour(stack: np.ndarray, valueKind: str) -> np.ndarray:
    """NaN 像元在任何 5 分钟帧缺测时继续为 NaN。"""
    if stack.ndim != 3 or stack.shape[0] != 12:
        raise ValueError("一个完整小时必须恰有 12 张同网格影像")
    if valueKind == "interval_total_mm":
        factor = 1.0
    elif valueKind == "rate_mm_per_hour":
        factor = 1.0 / 12.0
    else:
        raise ValueError("必须显式指定原始数值口径")
    return np.sum(stack * factor, axis=0, dtype=np.float32)


def writeCandidate(
    output: Path, hours: list[datetime], arrays: list[np.ndarray],
    template: xr.DataArray, valueKind: str, timestampRole: str, timezone: str,
    sourceCrs: str | None, templateCrs: str | None, nodataRole: str,
) -> None:
    if output.exists():
        raise FileExistsError(f"候选输出已存在，拒绝覆盖：{output}")
    old = Path(OUT_DIR_NC) / "rr_forecast_1h_clipped.nc"
    if output.resolve() == old.resolve():
        raise ValueError("禁止覆盖原雷达 NC")
    if not hours or len(hours) != len(arrays):
        raise ValueError("没有可写入的完整小时")
    dataset = xr.Dataset({"rr_precip": xr.DataArray(
        np.stack(arrays), dims=("time", "lat", "lon"),
        coords={"time": hours, "lat": template["lat"].values,
                "lon": template["lon"].values},
    )})
    dataset["rr_precip"].attrs = {
        "units": "mm",
        "long_name": "hourly precipitation amount under explicit unverified assumptions",
    }
    dataset.attrs = {
        "status": "candidate_unverified",
        "source_value_kind_assumed": valueKind,
        "timestamp_role_assumed": timestampRole,
        "timezone_assumed": timezone,
        "source_crs_parameter": sourceCrs or "source_tif_metadata",
        "template_crs_parameter": templateCrs or "template_nc_metadata",
        "nodata_role_assumed": nodataRole,
        "selection_rule": "latest issueTime <= validTime per five-minute validTime",
        "coverage_rule": "twelve distinct consecutive five-minute timestamps per hour",
        "missing_pixel_rule": (
            "any missing input pixel remains missing" if nodataRole == "missing"
            else "raw nodata becomes zero before hourly aggregation"
        ),
    }
    dataset = dataset.rio.write_crs(str(template.rio.crs))
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, tempName = tempfile.mkstemp(dir=output.parent, suffix=".nc")
    os.close(descriptor)
    try:
        dataset.to_netcdf(tempName, engine="h5netcdf")
        os.replace(tempName, output)
    except BaseException:
        Path(tempName).unlink(missing_ok=True)
        raise
    finally:
        dataset.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="显式假设下的独立雷达候选产品重建")
    parser.add_argument("--source", type=Path, default=DIR_RADAR)
    parser.add_argument("--template", type=Path, default=MASTER_TEMPLATE_PATH)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--value-kind", choices=("interval_total_mm", "rate_mm_per_hour"), required=True)
    parser.add_argument("--timestamp-role", choices=("start", "end"), required=True)
    parser.add_argument("--timezone", required=True)
    parser.add_argument("--source-crs", help="原始 TIF 缺 CRS 时必须显式给出；作为未核实假设记录")
    parser.add_argument("--template-crs", help="模板缺 CRS 时必须显式给出；作为未核实假设记录")
    parser.add_argument("--nodata-role", choices=("missing", "zero"), required=True)
    parser.add_argument("--hour-end", help="只重建指定整点小时，例如 2025-07-24T17:00:00")
    parser.add_argument("--max-hours", type=int)
    args = parser.parse_args()
    if args.max_hours is not None and args.max_hours < 1:
        parser.error("--max-hours 必须为正数")
    if args.output.exists():
        parser.error(f"候选输出已存在，拒绝覆盖：{args.output}")
    candidates, invalid = scanRadarFiles(args.source)
    selected, decisions = selectLatestAvailable(candidates)
    if invalid or any(item.status == "ambiguous_tie" for item in decisions):
        raise ValueError("原始文件含无法解析的名称或并列最新起报，请先处理审计异常")
    hours = collectCompleteHours(selected, args.timestamp_role)
    if args.hour_end is not None:
        requested = datetime.fromisoformat(args.hour_end)
        if requested.minute or requested.second or requested.microsecond:
            parser.error("--hour-end 必须是整点")
        hours = [item for item in hours if item[0] == requested]
    if args.max_hours is not None:
        hours = hours[:args.max_hours]
    if not hours:
        raise ValueError("没有满足 12 个不同五分钟时次的小时")
    with xr.open_dataset(args.template, engine="h5netcdf") as templateDataset:
        template = templateDataset["template_grid"]
        if set(template.dims) != {"lat", "lon"}:
            raise ValueError("模板必须是 lat/lon 二维网格")
        if template.rio.crs is None:
            if args.template_crs is None:
                raise ValueError("模板缺 CRS，需显式提供 --template-crs")
            template = template.rio.write_crs(args.template_crs)
        elif args.template_crs is not None and str(template.rio.crs) != args.template_crs:
            raise ValueError(f"模板自带 CRS {template.rio.crs} 与显式参数 {args.template_crs} 不一致")
        template = template.transpose("lat", "lon").load()
    completedHours: list[datetime] = []
    outputs: list[np.ndarray] = []
    provenance: list[tuple[str, str, str, str, int]] = []
    for hour, files in hours:
        stack = np.stack([
            loadGrid(item.path, template, args.source_crs, args.nodata_role)
            for item in files
        ])
        value = aggregateHour(stack, args.value_kind)
        if not np.isfinite(value).any():
            raise ValueError(f"{hour} 的候选小时全部缺测，拒绝写入")
        completedHours.append(hour)
        outputs.append(value)
        provenance.extend((hour.isoformat(sep=" "), str(item.path),
                           item.issueTime.isoformat(sep=" "),
                           item.validTime.isoformat(sep=" "), item.leadMinutes)
                          for item in files)
        logger.info("候选小时 %s 完成：有限像元 %d/%d", hour,
                    np.isfinite(value).sum(), value.size)
    writeCandidate(args.output, completedHours, outputs, template,
                   args.value_kind, args.timestamp_role, args.timezone,
                   args.source_crs, args.template_crs, args.nodata_role)
    provenancePath = args.output.with_suffix(".sources.csv")
    with provenancePath.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(("hourEnd", "path", "issueTime", "validTime", "leadMinutes"))
        writer.writerows(provenance)
    logger.warning("候选产品已写入 %s；单位/时间戳/时区仍按参数假设，禁止作为最终产品", args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.getLogger(__name__).exception("雷达候选重建失败；旧产品未修改")
        raise SystemExit(1)
