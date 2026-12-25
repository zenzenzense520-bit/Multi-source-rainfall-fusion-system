# main_with_report_v2.py
import subprocess
import sys
import time
import re
import os
import glob
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import setup_logger, get_log_file  # 日志输出到 logs/
import config
from utils.pathguard import verify_inputs

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 定义脚本执行顺序
SCRIPTS = [
    "00_make_template.py",  # 1. 基准
    "radar_preprocess.py",  # 2. 雷达
    "ruisi_preprocess.py",  # 3. 睿思
    "DL_preprocess.py",  # 4. 水利部
    "WG_preprocess.py",  # 5. 智能网格
    "EC_preprocess.py",  # 6. EC
    "caiyun_preprocess.py",  # 7. 彩云 (包含 1h 和 2h)
]

OUTPUT_PATTERNS = [  # --full 时删除这些文件以触发全量重建
    "rr_forecast_1h_clipped.nc",
    "ruisi_aligned_clipped.nc",
    "dl_forecast_clipped.nc",
    "ec_forecast_clipped.nc",
    "wg_forecast_1h_clipped.nc",
    "caiyun_forecast_1h_clipped.nc",
    "caiyun_forecast_2h_clipped.nc",
]


def parse_multiple_metrics(output_text):
    """
    解析输出文本中所有出现的精度评价块。
    支持一个脚本输出多个变量的评价结果。
    """
    results = []

    # 将输出按行分割
    lines = output_text.splitlines()

    current_var = "unknown"

    # 临时存储当前变量的指标
    current_metrics = {}

    for line in lines:
        # 1. 捕捉变量名，例如: "[EVAL] 评价 precip_1h ..."
        # 不同的脚本可能打印格式略有不同，这里兼容你的脚本格式
        var_match = re.search(r"\[EVAL\]\s*(?:正在)?评价\s*([a-zA-Z0-9_]+)", line)
        if var_match:
            # 如果之前已经收集了一组指标，先保存
            if current_metrics:
                results.append((current_var, current_metrics))
                current_metrics = {}
            current_var = var_match.group(1)
            continue

        # 2. 捕捉指标行，例如: "Bias=0.1234, RMSE=1.5678, Corr=0.8901"
        if "Bias=" in line and "RMSE=" in line:
            bias_match = re.search(r"Bias=([-+]?\d*\.\d+|\d+)", line)
            rmse_match = re.search(r"RMSE=([-+]?\d*\.\d+|\d+)", line)
            corr_match = re.search(r"Corr=([-+]?\d*\.\d+|\d+)", line)

            if bias_match: current_metrics['Bias'] = float(bias_match.group(1))
            if rmse_match: current_metrics['RMSE'] = float(rmse_match.group(1))
            if corr_match: current_metrics['Corr'] = float(corr_match.group(1))

            # 找到指标后立即保存这一组（防止后续被覆盖）
            results.append((current_var, current_metrics))
            current_metrics = {}  # 重置

    return results


def run_script_and_capture(script_name):
    print(f"\n{'=' * 20} Running: {script_name} {'=' * 20}")
    start = time.time()
    script_path = os.path.join(SCRIPT_DIR, script_name)

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    process = subprocess.Popen(  # 使用 uv run 而非 sys.executable
        ["uv", "run", "python", script_path],
        cwd=SCRIPT_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf-8',
        errors='replace',
        env=env,
    )

    full_output = []
    while True:
        line = process.stdout.readline()
        if not line and process.poll() is not None:
            break
        if line:
            print(line.strip())
            full_output.append(line)

    return_code = process.poll()
    end = time.time()

    output_str = "".join(full_output)

    if return_code == 0:
        print(f"✅ {script_name} 完成 (耗时: {end - start:.1f}s)")
        # 使用新的解析函数
        multi_metrics = parse_multiple_metrics(output_str)
        return True, multi_metrics
    else:
        print(f"❌ {script_name} 失败 (Code: {return_code})")
        return False, []


def clean_all_outputs():
    """删除所有增量输出 NC，触发全量重建"""
    import config
    dirs = [getattr(config, 'OUT_DIR_CLIP', None), getattr(config, 'OUT_DIR_NC', None)]
    for d in dirs:
        if d and os.path.exists(d):
            for pat in OUTPUT_PATTERNS:
                fp = os.path.join(d, pat)
                if os.path.exists(fp):
                    os.remove(fp)
                    print(f"  删除: {fp}")

if __name__ == "__main__":
    setup_logger()
    # 全量/增量入口统一前置校验（模板、站点、SHP 必须存在）
    verify_inputs(config)
    force_full = "--full" in sys.argv
    mode = "FULL" if force_full else "INCREMENTAL"
    print(f"🚀 开始一键全流程预处理 (模式: {mode})")
    print(f"   日志文件: {get_log_file()}")

    if force_full:  # 全量模式：清除输出 NC 后重新处理所有文件
        print("🧹 清理所有已有输出 NC，触发全量重建...")
        clean_all_outputs()

    report_data = []

    for script in SCRIPTS:
        if "make_template" in script:
            template_path = os.path.join(SCRIPT_DIR, script)
            result = subprocess.run(
                ["uv", "run", "python", template_path],
                cwd=SCRIPT_DIR,
            )
            if result.returncode != 0:
                print(f"❌ {script} 失败 (Code: {result.returncode})")
                raise RuntimeError(f"模板生成失败: {script}")
            continue

        success, metrics_list = run_script_and_capture(script)

        if success and metrics_list:
            base_name = script.replace("_preprocess.py", "")

            # 遍历该脚本产生的所有评价结果
            for var_name, metrics in metrics_list:
                # 构造显示的 Source 名称
                # 如果脚本只产出一个结果（如 radar），直接用脚本名
                # 如果产出多个（如 caiyun），拼接变量名区分
                if len(metrics_list) == 1:
                    display_name = base_name
                else:
                    # 例如: caiyun_precip_1h
                    display_name = f"{base_name}_{var_name}"

                row = {"Source": display_name}
                row.update(metrics)
                report_data.append(row)
        elif not success:
            print(f"⚠️ {script} 运行失败。")

    # === 最终报告 ===
    print("\n" + "#" * 50)
    print("🏆 数据源精度评估汇总 (支持多变量)")
    print("#" * 50)

    if report_data:
        df = pd.DataFrame(report_data)
        cols = ["Source", "RMSE", "Corr", "Bias"]
        final_cols = [c for c in cols if c in df.columns]
        df = df[final_cols]

        print(df.to_string(index=False, float_format="%.4f"))

        if "RMSE" in df.columns and not df.empty:
            best_rmse = df.loc[df["RMSE"].idxmin()]
            print(f"\n🥇 RMSE 最小: {best_rmse['Source']} ({best_rmse['RMSE']:.4f})")
    else:
        print("未收集到有效精度数据。")