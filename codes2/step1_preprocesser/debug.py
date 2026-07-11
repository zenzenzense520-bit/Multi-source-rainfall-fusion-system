# debug_station.py
import pandas as pd
import config
import os


def check_station():
    print("=" * 30)
    print("🔍 站点数据诊断工具")
    print("=" * 30)

    # 1. 检查 Config 变量
    print(f"[Check 1] 检查 config.py 配置...")
    if hasattr(config, 'FILE_STATION'):
        path = config.FILE_STATION
        print(f"  config.FILE_STATION = {path}")
    elif hasattr(config, 'STATION_PATH'):
        path = config.STATION_PATH
        print(f"  config.STATION_PATH = {path}")
        print("  ⚠️ 注意：脚本中使用的是 config.FILE_STATION，请确保变量名一致！")
    else:
        print("  ❌ 错误：在 config.py 中未找到 FILE_STATION 或 STATION_PATH")
        return

    # 2. 检查文件是否存在
    print(f"\n[Check 2] 检查文件路径...")
    if os.path.exists(path):
        print("  ✅ 文件存在。")
    else:
        print("  ❌ 错误：文件不存在！请检查路径是否正确。")
        return

    # 3. 尝试读取 Excel
    print(f"\n[Check 3] 尝试读取 Excel (pandas)...")
    try:
        # 尝试读取，不拦截错误，让它直接爆出来
        df = pd.read_excel(path)
        print("  ✅ 读取成功！")
        print(f"  列名: {list(df.columns)}")
        print(f"  行数: {len(df)}")

        # 4. 检查时间范围
        print(f"\n[Check 4] 检查时间格式...")
        # 假设第5列开始是时间
        time_cols = df.columns[4:]
        try:
            sample_time = pd.to_datetime(time_cols[0], format=None)
            print(f"  ✅ 时间列解析正常。示例: {time_cols[0]} -> {sample_time}")
            print(f"  数据时间范围: {time_cols[0]} 到 {time_cols[-1]}")
        except Exception as e:
            print(f"  ❌ 时间解析失败: {e}")

    except ImportError:
        print("  ❌ 错误：缺少依赖库。请尝试运行: pip install openpyxl")
    except Exception as e:
        print(f"  ❌ 读取时发生未知错误: {e}")


if __name__ == "__main__":
    check_station()