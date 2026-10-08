import os
from pathlib import Path

import pytest

import caiyun_preprocess as mod


@pytest.mark.parametrize(
    "files, expected",
    [
        (
            [
                "cnmap_precp_202307240045_202307240100_aaa.nc",
                "cnmap_precp_202307240055_202307240100_bbb.nc",
                "cnmap_precp_202307240100_202307240200_ccc.nc",
            ],
            [
                "cnmap_precp_202307240055_202307240100_bbb.nc",
                "cnmap_precp_202307240100_202307240200_ccc.nc",
            ],
        )
    ],
)
def test_select_unique_caiyun_hourly_tasks(files, expected):
    selected = mod.select_unique_caiyun_hourly_tasks(files)
    assert [Path(p).name for p in selected] == expected
