"""test_pathguard.py - 输入路径校验单元测试

覆盖：
1. verify_inputs 必检文件/目录缺失检测
2. strict 模式抛 MissingInputError
3. require_paths 通用路径校验
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from step4_ml.predict import build_prediction_matrix
from utils.pathguard import (
    verify_inputs,
    require_paths,
    MissingInputError,
)


def _cfg(**overrides) -> SimpleNamespace:
    """构造一个校验通过的假配置模块，缺省各必检路径指向真实文件/目录。"""
    base = {
        "MASTER_TEMPLATE_PATH": __file__,
        "SHP_PATH": __file__,
        "STATION_PATH": __file__,
        "OUT_DIR_CLIP": os.path.dirname(__file__),
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class TestVerifyInputs:
    """verify_inputs 必检项"""

    def test_all_present(self):
        assert verify_inputs(_cfg(), strict=False) == []

    def test_missing_file_detected(self, tmp_path):
        cfg = _cfg(MASTER_TEMPLATE_PATH=str(tmp_path / "not_exist.nc"))
        issues = verify_inputs(cfg, strict=False)
        assert len(issues) == 1
        assert "MASTER_TEMPLATE_PATH" in issues[0]

    def test_missing_dir_detected(self, tmp_path):
        cfg = _cfg(OUT_DIR_CLIP=str(tmp_path / "no_such_dir"))
        issues = verify_inputs(cfg, strict=False)
        assert any("OUT_DIR_CLIP" in i for i in issues)

    def test_all_missing_counts(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        cfg = _cfg(
            MASTER_TEMPLATE_PATH=str(tmp_path / "a.nc"),
            SHP_PATH=str(tmp_path / "b.shp"),
            STATION_PATH=str(tmp_path / "c.xlsx"),
            OUT_DIR_CLIP=str(tmp_path / "out"),
        )
        issues = verify_inputs(cfg, strict=False)
        # 3 个必检文件 + 1 个必检目录
        assert len(issues) == 4

    def test_strict_raises_on_missing(self, tmp_path):
        cfg = _cfg(STATION_PATH=str(tmp_path / "no.xlsx"))
        with pytest.raises(MissingInputError):
            verify_inputs(cfg, strict=True)

    def test_strict_passes_when_present(self):
        verify_inputs(_cfg(), strict=True)  # 不应抛异常


class TestRequirePaths:
    """require_paths 通用路径校验"""

    def test_existing_paths_ok(self):
        assert require_paths([__file__], strict=False) == []

    def test_missing_path_reported(self, tmp_path):
        issues = require_paths([str(tmp_path / "missing")], strict=False)
        assert len(issues) == 1

    def test_strict_raises(self, tmp_path):
        with pytest.raises(MissingInputError):
            require_paths([str(tmp_path / "missing")], strict=True)

    def test_multiple_missing(self, tmp_path):
        issues = require_paths(
            [str(tmp_path / "a"), str(tmp_path / "b"), __file__],
            strict=False,
        )
        assert len(issues) == 2


def test_build_prediction_matrix_layout():
    """修改说明：同步 build_prediction_matrix 新增的 trend_fields 与周期 hour_sin/hour_cos 特征列布局断言。"""
    src_fields = [
        np.array([1.0, 2.0], dtype=np.float32),
        np.array([3.0, 4.0], dtype=np.float32),
    ]
    acc_fields = [
        np.array([0.5, 1.5], dtype=np.float32),
    ]
    trend_fields = [
        np.array([0.2, -0.2], dtype=np.float32),
        np.array([0.4, -0.4], dtype=np.float32),
    ]
    static_feat = np.array(
        [
            [10.0, 20.0, 30.0],
            [40.0, 50.0, 60.0],
        ],
        dtype=np.float32,
    )

    matrix = build_prediction_matrix(src_fields, acc_fields, trend_fields, static_feat, 6, 2)

    assert matrix.shape == (2, 2 + 1 + 2 + 3 + 2)
    assert np.allclose(matrix[:, 0], [1.0, 2.0])
    assert np.allclose(matrix[:, 1], [3.0, 4.0])
    assert np.allclose(matrix[:, 2], [0.5, 1.5])
    assert np.allclose(matrix[:, 3], [0.2, -0.2])
    assert np.allclose(matrix[:, 4], [0.4, -0.4])
    assert np.allclose(matrix[:, 5:8], static_feat)
    # hour=6 -> sin(pi/2)=1, cos(pi/2)=0
    assert np.allclose(matrix[:, -2], 1.0, atol=1e-6)
    assert np.allclose(matrix[:, -1], 0.0, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])