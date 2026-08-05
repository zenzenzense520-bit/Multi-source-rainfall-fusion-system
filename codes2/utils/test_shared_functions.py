"""
test_shared_functions.py - shared_functions 单元测试

测试内容：
1. load_station_data — 站点数据加载
2. standardize_dims — 维度标准化
3. calculate_accuracy — 精度计算
4. get_common_times — 公共时间
5. match_station_to_grid — 站点匹配
"""

import os
import sys
import numpy as np
import pandas as pd
import xarray as xr
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.shared_functions import (
    load_station_data,
    standardize_dims,
    calculate_accuracy,
    get_common_times,
    match_station_to_grid,
    rolling_sum_exclusive,
    Config
)


class TestLoadStationData:
    """测试站点数据加载"""

    def test_config_path_exists(self):
        """测试配置文件路径是否存在"""
        assert os.path.exists(Config.STATION_PATH) or os.path.exists(Config.STATION_PATH_257)

    def test_load_257_station(self):
        """测试加载 257 站文件返回 DataFrame"""
        if not os.path.exists(Config.STATION_PATH_257):
            pytest.skip("257站文件不存在")
        df = load_station_data(Config.STATION_PATH_257, print_info=False)
        assert df is not None
        assert isinstance(df, pd.DataFrame)

    def test_load_station_columns(self):
        """测试加载后包含必需列"""
        if not os.path.exists(Config.STATION_PATH_257):
            pytest.skip("站点文件不存在")
        df = load_station_data(Config.STATION_PATH_257, print_info=False)
        assert df is not None
        for col in ["sid", "lon", "lat", "time", "obs"]:
            assert col in df.columns, f"缺少必需列: {col}"

    def test_load_station_time_type(self):
        """测试 time 列是 datetime 类型"""
        if not os.path.exists(Config.STATION_PATH_257):
            pytest.skip("站点文件不存在")
        df = load_station_data(Config.STATION_PATH_257, print_info=False)
        assert df is not None
        assert pd.api.types.is_datetime64_any_dtype(df["time"])

    def test_load_station_obs_type(self):
        """测试 obs 列是数值类型"""
        if not os.path.exists(Config.STATION_PATH_257):
            pytest.skip("站点文件不存在")
        df = load_station_data(Config.STATION_PATH_257, print_info=False)
        assert df is not None
        assert pd.api.types.is_numeric_dtype(df["obs"])


class TestStandardizeDims:
    """测试维度标准化"""

    def test_xy_to_lonlat(self):
        """测试 x/y -> lon/lat 转换"""
        da = xr.DataArray(np.random.rand(10, 10), dims=["x", "y"])
        result = standardize_dims(da, to_lonlat=True)
        assert "lon" in result.dims
        assert "lat" in result.dims
        assert "x" not in result.dims
        assert "y" not in result.dims

    def test_lonlat_to_xy(self):
        """测试 lon/lat -> x/y 转换"""
        da = xr.DataArray(np.random.rand(10, 10), dims=["lon", "lat"])
        result = standardize_dims(da, to_lonlat=False)
        assert "x" in result.dims
        assert "y" in result.dims
        assert "lon" not in result.dims
        assert "lat" not in result.dims

    def test_unchanged_dims(self):
        """测试已正确命名的维度不变"""
        da = xr.DataArray(np.random.rand(10, 10), dims=["lon", "lat"])
        result = standardize_dims(da, to_lonlat=True)
        assert result.dims == ("lon", "lat")


class TestCalculateAccuracy:
    """测试精度计算"""

    @pytest.fixture
    def sample_data(self):
        """创建测试数据"""
        times = pd.date_range("2025-07-22", periods=10, freq="h")
        da = xr.DataArray(
            np.random.rand(10, 5, 5) * 10,
            dims=["time", "lat", "lon"],
            coords={
                "time": times,
                "lat": np.linspace(39.9, 40.1, 5),
                "lon": np.linspace(116.3, 116.5, 5)
            }
        )
        df_stn = pd.DataFrame({
            "sid": ["st001"] * 10,
            "lon": [116.35] * 10,
            "lat": [40.0] * 10,
            "time": times,
            "obs": np.random.rand(10) * 10
        })
        return da, df_stn

    def test_returns_dict(self, sample_data):
        """测试返回字典"""
        da, df_stn = sample_data
        result = calculate_accuracy(da, df_stn, print_result=False)
        assert result is not None
        assert isinstance(result, dict)
        for key in ("RMSE", "Bias", "Corr"):
            assert key in result

    def test_rmse_non_negative(self, sample_data):
        """测试 RMSE >= 0"""
        da, df_stn = sample_data
        result = calculate_accuracy(da, df_stn, print_result=False)
        assert result is not None
        assert result["RMSE"] >= 0

    def test_empty_station(self):
        """测试空站点返回 None"""
        times = pd.date_range("2025-07-22", periods=10, freq="h")
        da = xr.DataArray(
            np.random.rand(10, 5, 5),
            dims=["time", "lat", "lon"],
            coords={"time": times, "lat": np.linspace(39.9, 40.1, 5),
                    "lon": np.linspace(116.3, 116.5, 5)}
        )
        df_stn = pd.DataFrame(columns=["sid", "lon", "lat", "time", "obs"])
        result = calculate_accuracy(da, df_stn, print_result=False)
        assert result is None


class TestGetCommonTimes:
    """测试公共时间获取"""

    def test_single_dataset(self):
        """测试单个数据集"""
        ds = xr.Dataset({"var": xr.DataArray([1, 2, 3], dims=["time"])})
        result = get_common_times(ds)
        assert result is not None
        assert len(result) == 3

    def test_multiple_datasets(self):
        """测试多个数据集"""
        times1 = pd.date_range("2025-07-22", periods=10, freq="h")
        times2 = pd.date_range("2025-07-23", periods=5, freq="h")
        ds1 = xr.Dataset({
            "var": xr.DataArray([1] * 10, dims=["time"], coords={"time": times1})
        })
        ds2 = xr.Dataset({
            "var": xr.DataArray([1] * 5, dims=["time"], coords={"time": times2})
        })
        result = get_common_times(ds1, ds2)
        assert result is not None


class TestMatchStationToGrid:
    """测试站点匹配到网格"""

    def test_match_station_to_grid(self):
        """测试站点匹配"""
        times = pd.date_range("2025-07-22", periods=5, freq="h")
        da = xr.DataArray(
            np.random.rand(5, 5, 5),
            dims=["time", "lat", "lon"],
            coords={
                "time": times,
                "lat": np.linspace(39.9, 40.1, 5),
                "lon": np.linspace(116.3, 116.5, 5)
            }
        )
        df_stn = pd.DataFrame({
            "sid": ["st001"] * 5,
            "lon": [116.35] * 5,
            "lat": [40.0] * 5,
            "time": times,
            "obs": np.random.rand(5)
        })
        model_vals, obs_vals = match_station_to_grid(df_stn, da)
        assert len(model_vals) == 5
        assert len(obs_vals) == 5


class TestRollingSumExclusive:
    """测试滚动和计算"""

    def test_empty_data(self):
        """测试空数组返回零"""
        data = np.array([])
        result = rolling_sum_exclusive(data, 3)
        assert result.shape == (0,)

    def test_single_element(self):
        """测试单元素数组"""
        data = np.array([5.0])
        result = rolling_sum_exclusive(data, 3)
        assert result[0] == 0.0

    def test_window_one(self):
        """测试窗口为 1"""
        data = np.array([1.0, 2.0, 3.0])
        result = rolling_sum_exclusive(data, 1)
        np.testing.assert_array_almost_equal(result, [0.0, 1.0, 2.0])

    def test_window_larger_than_data(self):
        """测试窗口大于数组长度"""
        data = np.array([1.0, 2.0, 3.0])
        result = rolling_sum_exclusive(data, 10)
        np.testing.assert_array_almost_equal(result, [0.0, 1.0, 3.0])

    def test_normal_case(self):
        """测试正常情况 window=3"""
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        result = rolling_sum_exclusive(data, 3)
        expected = np.array([0.0, 1.0, 3.0, 6.0, 9.0, 12.0])
        np.testing.assert_array_almost_equal(result, expected)

    def test_with_nan(self):
        """测试含 NaN 值（应视为 0）"""
        data = np.array([1.0, np.nan, 3.0, 4.0])
        result = rolling_sum_exclusive(data, 2)
        np.testing.assert_array_almost_equal(result, [0.0, 1.0, 1.0, 3.0])

    def test_2d_array_time_axis(self):
        """测试二维数组沿时间轴 (axis=0) 计算"""
        data = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
        result = rolling_sum_exclusive(data, 2)
        expected = np.array([[0.0, 0.0], [1.0, 10.0], [3.0, 30.0]])
        np.testing.assert_array_almost_equal(result, expected)

    def test_negative_or_zero_window(self):
        """测试非正窗口返回全零"""
        data = np.array([1.0, 2.0, 3.0])
        result = rolling_sum_exclusive(data, 0)
        np.testing.assert_array_almost_equal(result, [0.0, 0.0, 0.0])
        result2 = rolling_sum_exclusive(data, -1)
        np.testing.assert_array_almost_equal(result2, [0.0, 0.0, 0.0])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
