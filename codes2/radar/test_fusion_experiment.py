"""去重雷达严格无泄露融合实验单元测试。

修改说明：验证折内订正与融合的零测试折泄露不变性（篡改测试折 obs 绝不改变测试折预测），
并验证自由/归一化 NNLS 与物理特征矩阵维度及非负输出约束。
"""

import numpy as np
import pandas as pd

from codes2.evaluation.protocol import makeFolds
from codes2.radar.fusion_experiment import (
    buildPhysicsFeatures,
    fitApplyQmInfold,
    fitPredictNnls,
    runFoldModels,
)


def test_infold_qm_and_models_do_not_leak_test_obs():
    rng = np.random.default_rng(7)
    nHours, nStations = 10, 15
    times = np.repeat(pd.date_range("2025-07-23 00:00", periods=nHours, freq="1h"), nStations)
    sids = np.tile(np.arange(nStations), nHours)
    radar = rng.exponential(2.0, size=len(times))
    dl = rng.exponential(1.5, size=len(times))
    ec = rng.exponential(1.5, size=len(times))
    wg = rng.exponential(1.5, size=len(times))
    obs = np.clip(0.8 * radar + 0.3 * ec + rng.normal(0.0, 0.2, size=len(times)), 0.0, None)

    frame = pd.DataFrame({
        "sid": sids,
        "time": times,
        "lon": np.tile(np.linspace(115.5, 117.0, nStations), nHours),
        "lat": np.tile(np.linspace(39.5, 40.5, nStations), nHours),
        "hour": pd.DatetimeIndex(times).hour,
        "radar": radar,
        "dl": dl,
        "ec": ec,
        "wg": wg,
        "obs": obs,
    })
    folds = makeFolds(frame, "time", 5)

    # 篡改最后测试折的观测真值，若严格无泄露则最后测试折的所有模型预测必须逐位一致
    lastTestIdx = folds[-1].test
    mutated = frame.copy()
    mutated.loc[lastTestIdx, "obs"] = 999.0

    predsClean, _ = runFoldModels(frame, folds, "end_sum")
    predsMutated, _ = runFoldModels(mutated, folds, "end_sum")

    tailLen = len(lastTestIdx)
    for modelName in predsClean:
        np.testing.assert_allclose(
            predsClean[modelName][-tailLen:],
            predsMutated[modelName][-tailLen:],
            atol=0.0,
            rtol=0.0,
            err_msg=f"模型 {modelName} 在篡改测试折 obs 后预测发生变化，存在泄露！",
        )
        assert np.all(predsClean[modelName] >= 0.0)


def test_nnls_and_physics_features_contract():
    x = np.array([[2.0, 1.0, 0.0, 0.5], [4.0, 2.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    y = np.array([3.5, 7.5, 0.0])
    predFree, wFree = fitPredictNnls(x, y, x, normalize=False)
    np.testing.assert_allclose(predFree, y, atol=1e-6)
    assert np.all(wFree >= 0.0)

    predNorm, wNorm = fitPredictNnls(x, y, x, normalize=True)
    np.testing.assert_allclose(wNorm.sum(), 1.0, atol=1e-6)
    assert np.all(predNorm >= 0.0)

    phys = buildPhysicsFeatures(x)
    assert phys.shape == (3, 9)

    trQm, teQm = fitApplyQmInfold(np.linspace(0.2, 10.0, 60), np.linspace(0.4, 20.0, 60), np.array([0.0, 5.0]))
    assert trQm.shape == (60,)
    assert teQm[0] == 0.0
    assert teQm[1] > 5.0
