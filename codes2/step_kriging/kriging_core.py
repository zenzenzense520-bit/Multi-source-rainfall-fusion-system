"""kriging_core.py — 普通克里金（Ordinary Kriging）求解器

求解的线性系统（半变异函数形式）：

    [ Γ  1 ] [ w ]   [ γ0 ]
    [ 1ᵀ 0 ] [ μ ] = [ 1  ]

其中 Γ_ij = γ(|x_i - x_j|)，γ0_i = γ(|x_0 - x_i|)，μ 为拉格朗日乘子。
预测值 z0 = Σ w_i z_i，预测方差 σ² = Σ w_i γ0_i + μ。

两种求解模式：
- global：一次性分解 (n+1)×(n+1) 矩阵，逐块回代，站点数不大时最快；
- local ：每个目标点只用最近 k 个站点建小系统，站点数很大时内存可控。
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from variogram import VariogramModel  # noqa: E402

KrigingMode = Literal["auto", "global", "local"]


class KrigingError(RuntimeError):
    """克里金求解失败（矩阵奇异、样本不足等）"""


@dataclass(frozen=True)
class KrigingParams:
    """克里金求解参数"""

    n_neighbors: int = 16
    max_distance_km: float | None = None
    mode: KrigingMode = "auto"
    max_global_stations: int = 600
    jitter: float = 1e-10
    chunk_size: int = 20000


@dataclass(frozen=True)
class KrigingResult:
    """预测结果"""

    values: np.ndarray
    variance: np.ndarray
    n_used: np.ndarray


class OrdinaryKriging:
    """普通克里金插值器"""

    def __init__(
        self,
        coords_km: np.ndarray,
        values: np.ndarray,
        model: VariogramModel,
        params: KrigingParams | None = None,
    ) -> None:
        self.coords = np.asarray(coords_km, dtype=np.float64)
        self.values = np.asarray(values, dtype=np.float64)
        self.model = model
        self.params = params or KrigingParams()
        if self.coords.ndim != 2 or self.coords.shape[1] != 2:
            raise KrigingError("coords_km 形状必须为 (n, 2)")
        if len(self.values) != len(self.coords):
            raise KrigingError("coords_km 与 values 长度不一致")
        if len(self.values) < 2:
            raise KrigingError(f"站点数不足: {len(self.values)}")
        if not np.all(np.isfinite(self.values)):
            raise KrigingError("观测值含 NaN/Inf，需先清洗")

    # ---------- 内部工具 ----------

    def _resolve_mode(self) -> str:
        mode = self.params.mode
        if mode == "auto":
            return "global" if len(self.values) <= self.params.max_global_stations else "local"
        if mode not in ("global", "local"):
            raise KrigingError(f"未知的求解模式: {mode}")
        return mode

    def _jitter(self, gamma_max: float) -> float:
        return self.params.jitter * max(gamma_max, 1.0)

    def _global_system(self) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.values)
        gamma = self.model.gamma(cdist(self.coords, self.coords))
        a = np.ones((n + 1, n + 1), dtype=np.float64)
        a[:n, :n] = gamma
        a[n, n] = 0.0
        diag = np.arange(n)
        a[diag, diag] += self._jitter(float(gamma.max()))
        try:
            return lu_factor(a)
        except Exception as exc:  # scipy 抛出 LinAlgError / ValueError
            raise KrigingError(f"全局克里金矩阵分解失败: {exc}") from exc

    # ---------- 预测 ----------

    def predict(self, targets_km: np.ndarray) -> KrigingResult:
        """对目标点批量预测

        Args:
            targets_km: 目标坐标 (m, 2)，单位 km

        Returns:
            KrigingResult：预测值、预测方差、参与站点数
        """
        targets = np.asarray(targets_km, dtype=np.float64)
        if targets.ndim != 2 or targets.shape[1] != 2:
            raise KrigingError("targets_km 形状必须为 (m, 2)")
        m = len(targets)

        # 常数场：普通克里金权重和为 1，预测值恒等于该常数，直接短路
        if float(np.ptp(self.values)) == 0.0:
            const = np.full(m, float(self.values[0]), dtype=np.float64)
            return KrigingResult(
                values=const,
                variance=np.zeros(m, dtype=np.float64),
                n_used=np.full(m, len(self.values), dtype=np.int64),
            )

        if self._resolve_mode() == "global":
            return self._predict_global(targets)
        return self._predict_local(targets)

    def _predict_global(self, targets: np.ndarray) -> KrigingResult:
        n = len(self.values)
        lu_piv = self._global_system()
        m = len(targets)
        out = np.empty(m, dtype=np.float64)
        var = np.empty(m, dtype=np.float64)
        step = max(int(self.params.chunk_size), 1)

        for start in range(0, m, step):
            chunk = targets[start : start + step]
            g0 = self.model.gamma(cdist(chunk, self.coords))
            rhs = np.ones((n + 1, len(chunk)), dtype=np.float64)
            rhs[:n] = g0.T
            try:
                sol = lu_solve(lu_piv, rhs)
            except Exception as exc:
                raise KrigingError(f"全局克里金回代失败: {exc}") from exc
            w = sol[:n]
            mu = sol[n]
            out[start : start + len(chunk)] = w.T @ self.values
            var[start : start + len(chunk)] = np.einsum("mn,mn->m", w.T, g0) + mu

        return KrigingResult(
            values=out,
            variance=np.clip(var, 0.0, None),
            n_used=np.full(m, n, dtype=np.int64),
        )

    def _predict_local(self, targets: np.ndarray) -> KrigingResult:
        n = len(self.values)
        m = len(targets)
        k = int(min(max(self.params.n_neighbors, 2), n))
        tree = cKDTree(self.coords)
        query_kwargs: dict[str, float | int] = {"k": k}
        if self.params.max_distance_km is not None:
            query_kwargs["distance_upper_bound"] = float(self.params.max_distance_km)
        dists, idxs = tree.query(targets, **query_kwargs)
        if k == 1:  # k=1 时 scipy 返回一维数组，统一成二维
            dists = dists[:, None]
            idxs = idxs[:, None]

        out = np.full(m, np.nan, dtype=np.float64)
        var = np.full(m, np.nan, dtype=np.float64)
        used = np.zeros(m, dtype=np.int64)

        for j in range(m):
            valid = np.isfinite(dists[j]) & (idxs[j] < n)
            nb = idxs[j][valid]
            d_nb = dists[j][valid]
            if len(nb) < 2:
                continue
            nb_coords = self.coords[nb]
            gamma = self.model.gamma(cdist(nb_coords, nb_coords))
            size = len(nb)
            a = np.ones((size + 1, size + 1), dtype=np.float64)
            a[:size, :size] = gamma
            a[size, size] = 0.0
            diag = np.arange(size)
            a[diag, diag] += self._jitter(float(gamma.max()))
            rhs = np.ones(size + 1, dtype=np.float64)
            rhs[:size] = self.model.gamma(d_nb)
            try:
                sol = np.linalg.solve(a, rhs)
            except np.linalg.LinAlgError as exc:
                raise KrigingError(f"局部克里金矩阵奇异（目标点序号 {j}）: {exc}") from exc
            out[j] = float(sol[:size] @ self.values[nb])
            var[j] = float(sol[:size] @ rhs[:size] + sol[size])
            used[j] = size

        return KrigingResult(
            values=out,
            variance=np.where(np.isfinite(var), np.clip(var, 0.0, None), np.nan),
            n_used=used,
        )
