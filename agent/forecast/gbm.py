"""Gradient boosting quantile (scikit-learn HistGradientBoostingRegressor, perte pinball).

Stratégie « direct » (livrable) : un modèle par couple (horizon k, quantile q).
Stratégie « shared » : un modèle par quantile, l'horizon k étant une variable
(plus rapide à entraîner ; utile pour les démonstrations courtes).
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from agent.forecast.base import Forecaster
from agent.forecast.features import build_features


class QuantileGBM(Forecaster):
    name = "gbm"

    def __init__(self, strategy: str = "direct", max_iter: int = 120, learning_rate: float = 0.06,
                 max_leaf_nodes: int = 15, random_state: int = 0, **kw):
        super().__init__(**kw)
        self.strategy = strategy
        self.params = dict(max_iter=max_iter, learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
                           min_samples_leaf=20, l2_regularization=1.0, random_state=random_state)
        self.models: dict = {}

    def _model(self, q):
        return HistGradientBoostingRegressor(loss="quantile", quantile=q, **self.params)

    def _train(self, z, origins):
        X, lvl = build_features(z, origins, origins, self.lags, self.season_steps)
        ks = np.arange(1, self.horizon + 1)
        Y = z[origins[:, None] + ks[None, :]] - lvl[:, None]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.strategy == "direct":
                for k in ks:
                    for q in self.quantiles:
                        self.models[(int(k), q)] = self._model(q).fit(X, Y[:, k - 1])
            else:
                Xs = np.vstack([np.hstack([X, np.full((len(X), 1), k)]) for k in ks])
                Ys = np.concatenate([Y[:, k - 1] for k in ks])
                for q in self.quantiles:
                    self.models[q] = self._model(q).fit(Xs, Ys)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_fast", None)                 # reconstruit à la demande : pickles inchangés
        return state

    def _fast_forest(self):
        """Parcours vectorisé des 80 modèles pour une ligne (≈ 1 ms au lieu de ≈ 200 ms)."""
        fast = getattr(self, "_fast", None)
        if fast is None:
            from agent.forecast.fast_trees import FastForest

            keys = [(k, q) for k in range(1, self.horizon + 1) for q in self.quantiles]
            try:
                fast = FastForest([self.models[key] for key in keys])
            except (ValueError, AttributeError, KeyError):
                fast = False                     # repli : chemin scikit-learn
            self._fast = fast
        return fast

    def _predict_z(self, z, origins, abs_steps):
        X, lvl = build_features(z, origins, abs_steps, self.lags, self.season_steps)
        if len(X) == 1:          # en ligne (ENF-01)
            fast = self._fast_forest() if self.strategy == "direct" else False
            if fast:
                out = fast.predict_row(X[0]).reshape(1, self.horizon, len(self.quantiles))
                return out + lvl[:, None, None]
            with threadpool_limits(1):           # un seul thread : évite le coût de démarrage OpenMP
                return self._predict_raw(X, lvl)
        return self._predict_raw(X, lvl)

    def _predict_raw(self, X, lvl):
        n = len(X)
        out = np.empty((n, self.horizon, len(self.quantiles)))
        if self.strategy == "direct":
            for k in range(1, self.horizon + 1):
                for j, q in enumerate(self.quantiles):
                    out[:, k - 1, j] = self.models[(k, q)].predict(X)
        else:
            Xs = np.vstack([np.hstack([X, np.full((n, 1), k)]) for k in range(1, self.horizon + 1)])
            for j, q in enumerate(self.quantiles):
                out[:, :, j] = self.models[q].predict(Xs).reshape(self.horizon, n).T
        return out + lvl[:, None, None]
