"""Calibration conforme des quantiles (CQR unilatérale, Romano et al. 2019).

Pour chaque horizon k et niveau q :
    scores  E_i = y_i - q̂(x_i)            (sur un jeu de calibration)
    Q_{k,q} = Quantile_{⌈(n+1)q⌉/n}(E)
    q̃      = q̂ + Q_{k,q}
Garantie de couverture marginale >= q sous échangeabilité. En ligne, les
nouveaux scores remplacent les plus anciens (fenêtre glissante) : c'est la
recalibration adaptative utilisée en cas de dérive.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np


class ConformalCalibrator:
    def __init__(self, horizon: int, quantiles: list[float], window: int | None = 960):
        self.horizon = horizon
        self.quantiles = list(quantiles)
        self.window = window
        self.scores = [[deque(maxlen=window) for _ in self.quantiles] for _ in range(horizon)]
        self._cache: np.ndarray | None = None

    def fit(self, scores: np.ndarray) -> None:
        """scores : tableau (n, H, Q)."""
        scores = np.asarray(scores, dtype=float)
        for k in range(self.horizon):
            for j in range(len(self.quantiles)):
                col = scores[:, k, j]
                self.scores[k][j].clear()
                self.scores[k][j].extend(col[np.isfinite(col)][-(self.window or len(col)):])
        self._cache = None

    def update(self, k: int, scores_q: np.ndarray) -> None:
        """Ajoute les scores observés pour l'horizon k (1..H), un par quantile."""
        for j, s in enumerate(scores_q):
            if math.isfinite(s):
                self.scores[k - 1][j].append(float(s))
        self._cache = None

    def correction(self) -> np.ndarray:
        if self._cache is not None:
            return self._cache
        out = np.zeros((self.horizon, len(self.quantiles)))
        for k in range(self.horizon):
            for j, q in enumerate(self.quantiles):
                e = np.fromiter(self.scores[k][j], dtype=float)
                n = len(e)
                if n == 0:
                    continue
                rank = min(math.ceil((n + 1) * q), n)        # statistique d'ordre E_(⌈(n+1)q⌉)
                out[k, j] = np.partition(e, rank - 1)[rank - 1]
        self._cache = out
        return out

    def n_scores(self) -> int:
        return len(self.scores[0][0])


class RollingCoverage:
    """Couverture empirique glissante par quantile (champ coverage_last_24h)."""

    def __init__(self, quantiles: list[float], window: int = 5760):
        self.quantiles = list(quantiles)
        self.hits = [deque(maxlen=window) for _ in self.quantiles]

    def update(self, y: float, qvals: np.ndarray) -> None:
        for j, v in enumerate(qvals):
            self.hits[j].append(1.0 if y <= v else 0.0)

    def as_dict(self) -> dict[str, float]:
        return {f"{q:g}": round(float(np.mean(h)), 4) for q, h in zip(self.quantiles, self.hits) if len(h)}
