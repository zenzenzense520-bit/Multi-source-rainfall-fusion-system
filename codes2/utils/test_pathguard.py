"""test_pathguard.py - 输入路径校验单元测试

覆盖：
1. verify_inputs 必检文件/目录缺失检测
2. strict 模式抛 MissingInputError
3. require_paths 通用路径校验
"""

import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])