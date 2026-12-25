# dispatch.py — 并行调度 + 合并审查

import os
import sys
import subprocess
import re
import logging
import time
from pathlib import Path
from typing import Literal
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

logger = logging.getLogger(__name__)

SourceInfo = dict[str, str | list[str]]

SOURCES: list[SourceInfo] = [
    {"name": "radar",  "dir_key": "DIR_RADAR",  "file_pattern": "*RR_FOR_BJ*.tif",   "script": "radar_preprocess.py",  "output": "rr_forecast_1h_clipped.nc",          "time_pattern": r"(\d{12})", "time_group": -1},
    {"name": "ruisi",  "dir_key": "DIR_RUISI",  "file_pattern": "*RS_FOR_BJ*.tif",   "script": "ruisi_preprocess.py",  "output": "ruisi_aligned_clipped.nc",            "time_pattern": r"(\d{12})", "time_group": 1},
    {"name": "DL",     "dir_key": "DIR_DL",     "file_pattern": "*.tif",              "script": "DL_preprocess.py",     "output": "dl_forecast_clipped.nc",              "time_pattern": r"(\d{12})", "time_group": 1},
    {"name": "EC",     "dir_key": "DIR_EC",     "file_pattern": "*.tif",              "script": "EC_preprocess.py",     "output": "ec_forecast_clipped.nc",              "time_pattern": r"(\d{12})", "time_group": -1},
    {"name": "WG",     "dir_key": "DIR_WG",     "file_pattern": "*.tif",              "script": "WG_preprocess.py",     "output": "wg_forecast_1h_clipped.nc",           "time_pattern": r"(\d{12})", "time_group": -1},
    {"name": "caiyun", "dir_key": "DIR_CAIYUN", "file_pattern": "cnmap_precp_*.nc", "script": "caiyun_preprocess.py", "output": "caiyun_forecast_1h_clipped.nc",     "time_pattern": r"(\d{12})", "time_group": -1},
]

SCRIPT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "step1_preprocessor")


# ============= 扫描 =============

def scan_source_new_files(source: SourceInfo, config_module) -> int:
    from utils.state_tracker import get_existing_times

    dir_path = getattr(config_module, source["dir_key"], None)
    if not dir_path or not os.path.exists(dir_path):
        return 0

    files = sorted(Path(dir_path).rglob(source["file_pattern"]))
    if not files:
        return 0

    out_dir = getattr(config_module, "OUT_DIR_CLIP", None)
    if not out_dir:
        return 0
    existing = get_existing_times(os.path.join(out_dir, source["output"]))

    pat = re.compile(source["time_pattern"])
    new_count = 0
    candidate_files = files
    if source["name"] == "caiyun":
        try:
            from step1_preprocessor.caiyun_preprocess import select_unique_caiyun_hourly_tasks
            candidate_files = select_unique_caiyun_hourly_tasks([str(p) for p in files])
        except Exception:
            candidate_files = files

    for fp in candidate_files:
        matches = pat.findall(fp if isinstance(fp, str) else fp.name)
        if not matches:
            continue
        ts = matches[source["time_group"]]
        for fmt in ("%Y%m%d%H%M", "%Y%m%d%H", "%Y%m%d"):
            try:
                vt = pd.to_datetime(ts, format=fmt)
                break
            except Exception:
                continue
        else:
            continue
        if source["name"] == "caiyun":
            vt = vt - pd.Timedelta(hours=8)
        if vt not in existing:
            new_count += 1

    logger.info("[DISPATCH] %s: 总文件 %d, 新增 %d", source["name"], len(files), new_count)
    return new_count


def scan_all_sources(config_module) -> list[SourceInfo]:
    return [s for s in SOURCES if scan_source_new_files(s, config_module) > 0]


# ============= 并行执行 =============

def _run_one(script: str, internal_workers: int | None = None) -> dict:
    name = script.replace("_preprocess.py", "")
    start = time.time()
    logger.info(">>> 并行运行: %s", script)
    # 注意：Windows 默认 locale 可能是 GBK，子进程中文输出会触发 UnicodeDecodeError
    # 因此显式强制 UTF-8 进行 stdout/stderr 解码，并在异常时用 replace 兜底。
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # 降级重试时显式限制子进程内部并发（config.MAX_WORKERS 会读取该环境变量）
    if internal_workers is not None:
        env["DACHUANG_MAX_WORKERS"] = str(internal_workers)
    venv_python = os.path.join(os.path.dirname(SCRIPT_DIR), ".venv", "Scripts", "python.exe")
    if not os.path.exists(venv_python):
        venv_python = sys.executable
    ret = subprocess.run(
        [venv_python, script],
        cwd=SCRIPT_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    elapsed = time.time() - start
    ok = ret.returncode == 0
    if ok:
        logger.info("<<< %s 完成 (%.1fs)", script, elapsed)
    else:
        logger.error("<<< %s 失败 (code=%d, %.1fs)", script, ret.returncode, elapsed)
    return {
        "script": script,
        "source": name,
        "ok": ok,
        "elapsed": elapsed,
        "stdout": ret.stdout,
        "stderr": ret.stderr,
        "returncode": ret.returncode,
        "attempt": 1,
    }


def _is_oom(r: dict) -> bool:
    """判断子进程失败是否由内存不足导致（进化.md #004 页面文件崩溃）。"""
    txt = (r.get("stderr") or "") + (r.get("stdout") or "")
    return ("WinError 1455" in txt) or ("MemoryError" in txt) or ("页面文件太小" in txt)


def run_preprocessors_parallel(
    scripts: list[str],
    max_workers: int | None = None,
    max_retries: int = 2,
) -> list[dict]:
    """并行运行预处理器，带 OOM 降级重试。

    - max_workers 为 None 时取脚本数（外层子进程并发上限较低，安全）
    - 某个子进程因内存不足失败时，workers 减半后重试，最多 max_retries 次
    - 非内存失败不重试（重跑无意义）
    """
    workers = max_workers if max_workers is not None else len(scripts)
    workers = max(1, workers)
    initial_workers = workers
    retries: dict[str, int] = {s: 0 for s in scripts}
    attempts: dict[str, int] = {s: 1 for s in scripts}
    results: dict[str, dict] = {}
    pending = list(scripts)

    while pending:
        batch: list[dict] = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(_run_one, s, workers): s for s in pending}
            for f in as_completed(futures):
                batch.append(f.result())
        for r in batch:
            r["attempt"] = attempts.get(r["script"], 1)
            results[r["script"]] = r

        retry_pending: list[str] = []
        for r in batch:
            if not r["ok"] and _is_oom(r):
                retry_pending.append(r["script"])

        if not retry_pending:
            break

        workers = max(1, workers // 2)
        next_pending: list[str] = []
        for s in retry_pending:
            r = results[s]
            if retries[s] >= max_retries:
                logger.warning("[DEGRADE] %s 重试次数已达上限，保持失败", s)
                continue
            retries[s] += 1
            attempts[s] += 1
            next_pending.append(s)
        logger.warning(
            "[DEGRADE] 检测到内存不足，并发 %d -> %d，重试: %s",
            initial_workers, workers, next_pending,
        )
        if not next_pending:
            break
        pending = next_pending

    ordered = [results.get(s, {"script": s, "source": s.replace("_preprocess.py", ""),
                               "ok": False, "elapsed": 0.0, "stdout": "", "stderr": "未运行",
                               "returncode": None, "attempt": 0, "retries": retries.get(s, 0)})
               for s in scripts]
    for r in ordered:
        r["retries"] = retries.get(r["script"], 0)
        r["workers"] = initial_workers
    ordered.sort(key=lambda r: r["source"])
    return ordered


# ============= 合并审查 =============

def extract_metrics(stdout: str | None) -> dict:
    metrics: dict[str, float] = {}
    text = stdout or ""
    for line in text.splitlines():
        if "Bias=" in line and "RMSE=" in line:
            for k in ("Bias", "RMSE", "Corr"):
                m = re.search(rf"{k}=([-+]?\d*\.?\d+)", line)
                if m:
                    metrics[k] = float(m.group(1))
    return metrics


def check_output_nc(source: SourceInfo, config_module) -> str:
    from utils.state_tracker import get_existing_times

    out_dir = getattr(config_module, "OUT_DIR_CLIP", None)
    if not out_dir:
        return "无输出目录"
    out_path = os.path.join(out_dir, source["output"])
    if not os.path.exists(out_path):
        return "❌ 文件不存在"
    try:
        times = get_existing_times(out_path)
        if not times:
            return "⚠️  空文件"
        sorted_t = sorted(times)
        return f"{len(times)} 时次 [{sorted_t[0]}] ~ [{sorted_t[-1]}]"
    except Exception as e:
        return f"❌ 读取失败: {e}"


def review_results(
    results: list[dict],
    config_module,
) -> None:
    from utils.logger import setup_logger
    from utils.metrics import log_metrics

    logger.info("")
    logger.info("=" * 50)
    logger.info("📋 并行预处理 — 审查报告")
    logger.info("=" * 50)

    all_ok = True
    table_rows: list[list[str]] = []
    for r in results:
        src_info = next((s for s in SOURCES if s["script"] == r["script"]), None)
        nc_status = check_output_nc(src_info, config_module) if src_info else ""
        status = "✅" if r["ok"] else "❌"
        if not r["ok"]:
            all_ok = False
        metrics = extract_metrics(r.get("stdout"))
        # 记录调度指标（进程数/耗时/重试次数）
        log_metrics(r["source"], "dispatch", metrics, extra={
            "ok": r["ok"], "elapsed": round(r["elapsed"], 1), "status": nc_status,
            "attempts": r.get("attempt", 1), "retries": r.get("retries", 0),
            "workers": r.get("workers"),
        })
        metrics_str = ", ".join(f"{k}={v:.3f}" for k, v in sorted(metrics.items())) if metrics else ""
        table_rows.append([
            r["source"],
            status,
            f"{r['elapsed']:.0f}s",
            nc_status,
            metrics_str,
        ])

    # 打印表格
    header = f"{'源':<10} {'状态':<6} {'耗时':<6} {'输出 NC':<40} {'精度'}"
    sep = "-" * len(header.expandtabs())
    logger.info(header)
    logger.info(sep)
    for row in table_rows:
        logger.info(f"{row[0]:<10} {row[1]:<6} {row[2]:<6} {row[3]:<40} {row[4]}")

    logger.info("")
    if all_ok:
        logger.info("🏁 全部预处理器执行成功")
    else:
        failed = [r["source"] for r in results if not r["ok"]]
        logger.warning("⚠️  以下源执行失败: %s", ", ".join(failed))
        for r in results:
            if not r["ok"] and r["stderr"]:
                logger.warning("  %s stderr:", r["script"])
                for line in r["stderr"].strip().splitlines()[-5:]:
                    logger.warning("    %s", line)

    logger.info("=" * 50)


# ============= 高层入口 =============

def dispatch_parallel(
    config_module,
    mode: Literal["auto", "all"] = "auto",
    max_workers: int | None = None,
) -> None:
    from utils.logger import setup_logger
    from utils.pathguard import verify_inputs
    setup_logger()

    # 前置校验：模板/站点/SHP 必须存在，输出目录必须可写
    verify_inputs(config_module)

    if max_workers is None:
        max_workers = getattr(config_module, "DISPATCH_MAX_WORKERS", 4)
    max_workers = max(1, int(max_workers))

    logger.info("========== 🔄 并行调度开始 (mode=%s, workers=%d) ==========", mode, max_workers)

    # 1. 模板（串行，必须先跑）
    tmpl = os.path.join(SCRIPT_DIR, "00_make_template.py")
    if os.path.exists(tmpl):
        logger.info(">>> 模板生成...")
        subprocess.run([sys.executable, tmpl], cwd=SCRIPT_DIR, env=os.environ.copy())

    # 2. 决定跑哪些
    if mode == "all":
        scripts = [s["script"] for s in SOURCES]
    else:
        scripts = [s["script"] for s in scan_all_sources(config_module)]

    if not scripts:
        logger.info("无新增数据，跳过。")
        return

    logger.info("并行执行 %d 个预处理器: %s", len(scripts), scripts)

    # 3. 并行运行
    results = run_preprocessors_parallel(scripts, max_workers=max_workers)

    # 4. 合并审查
    review_results(results, config_module)


def print_status(config_module) -> None:
    from utils.state_tracker import get_existing_times

    logger.info("========== 各数据源状态 ==========")
    out_dir = getattr(config_module, "OUT_DIR_CLIP", None)
    if not out_dir:
        return
    for src in SOURCES:
        out_path = os.path.join(out_dir, src["output"])
        times = get_existing_times(out_path)
        n_new = scan_source_new_files(src, config_module)
        time_range = ""
        if times:
            sorted_t = sorted(times)
            time_range = f"{sorted_t[0]} ~ {sorted_t[-1]} ({len(times)} 时次)"
        logger.info("  %-8s | 已有: %s | 新增待处理: %d", src["name"], time_range or "无", n_new)


if __name__ == "__main__":
    import importlib.util
    _cfg_path = os.path.join(os.path.dirname(SCRIPT_DIR), "config.py")
    _spec = importlib.util.spec_from_file_location("config", _cfg_path)
    _cfg = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_cfg)

    cmd = sys.argv[1] if len(sys.argv) > 1 else "auto"

    if cmd == "status":
        from utils.logger import setup_logger
        setup_logger()
        print_status(_cfg)
    elif cmd == "auto":
        dispatch_parallel(_cfg, mode="auto")
    elif cmd == "all":
        dispatch_parallel(_cfg, mode="all")
    else:
        print(f"用法: python -m utils.dispatch [auto|all|status]")
