"""Référence saisonnière naïve : λ̂_{t+k} = λ_{t+k-P}, plus les quantiles
empiriques des résidus (par horizon), dans l'espace log1p."""
from __future__ import annotations

import numpy as np

from agent.forecast.base import Forecaster


class SeasonalNaive(Forecaster):
    name = "naive"

    def __init__(self, period: int | None = None, **kw):
        super().__init__(**kw)
        self.period = int(period or self.season_steps)
        self.resq: np.ndarray | None = None

    def _point(self, z: np.ndarray, origins: np.ndarray) -> np.ndarray:
        ks = np.arange(1, self.horizon + 1)
        idx = origins[:, None] + ks[None, :] - self.period
        persist = np.repeat(z[origins][:, None], self.horizon, axis=1)
        ok = idx >= 0
        out = persist.copy()
        out[ok] = z[np.clip(idx, 0, None)][ok]
        return out

    def _train(self, z, origins):
        truth = z[origins[:, None] + np.arange(1, self.horizon + 1)[None, :]]
        res = truth - self._point(z, origins)
        self.resq = np.quantile(res, self.quantiles, axis=0).T     # (H, Q)

    def _predict_z(self, z, origins, abs_steps):
        return self._point(z, origins)[:, :, None] + self.resq[None, :, :]
