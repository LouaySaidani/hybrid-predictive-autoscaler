"""Classe abstraite des prévisionnistes (M3) : apprentissage, calibration
conforme, recalibration en ligne et production de l'objet Forecast (I2)."""
from __future__ import annotations

import copy
import time
from abc import ABC, abstractmethod
from collections import deque

import numpy as np

from agent.contracts import Forecast, MetricSnapshot
from agent.forecast.conformal import ConformalCalibrator, RollingCoverage
from agent.forecast.features import lookback, pad_history


class Forecaster(ABC):
    name = "base"

    def __init__(self, horizon: int = 20, quantiles=(0.5, 0.9, 0.95, 0.99), step_s: int = 15,
                 season_steps: int = 96, lags: int = 40, calibrate: bool = True, online: bool = True,
                 calib_frac: float = 0.25, online_window: int = 960, **_):
        self.horizon = int(horizon)
        self.quantiles = [float(q) for q in quantiles]
        self.step_s = int(step_s)
        self.season_steps = int(season_steps)
        self.lags = int(lags)
        self.calibrate = bool(calibrate)
        self.online = bool(online)
        self.calib_frac = float(calib_frac)
        self.calibrator = ConformalCalibrator(self.horizon, self.quantiles, online_window) if calibrate else None
        self.coverage = RollingCoverage(self.quantiles)
        self.fitted = False
        self._pending: deque = deque(maxlen=self.horizon + 1)
        self._last_obs_step: int | None = None

    # ------------------------------------------------------------------ hooks
    @property
    def lookback(self) -> int:
        return lookback(self.lags)

    @abstractmethod
    def _train(self, z: np.ndarray, origins: np.ndarray) -> None:
        """Apprend le modèle sur la série z (log1p) pour les origines données."""

    @abstractmethod
    def _predict_z(self, z: np.ndarray, origins: np.ndarray, abs_steps: np.ndarray) -> np.ndarray:
        """Quantiles bruts (non calibrés) dans l'espace z : tableau (n, H, Q)."""

    # ------------------------------------------------------------- apprentissage
    def fit(self, series: np.ndarray) -> "Forecaster":
        z = np.log1p(np.clip(np.asarray(series, dtype=float), 0, None))
        origins = np.arange(self.lookback - 1, len(z) - self.horizon)
        if len(origins) < 50:
            raise ValueError("série d'entraînement trop courte")
        n_cal = int(len(origins) * self.calib_frac) if self.calibrate else 0
        train, cal = origins[: len(origins) - n_cal], origins[len(origins) - n_cal:]
        self._train(z, train)
        if self.calibrate and len(cal):
            pred = self._predict_z(z, cal, cal)
            truth = z[cal[:, None] + np.arange(1, self.horizon + 1)[None, :]]
            self.calibrator.fit(truth[:, :, None] - pred)
        self.fitted = True
        return self

    def _apply_calibration(self, zp: np.ndarray) -> np.ndarray:
        if self.calibrator is not None and self.calibrator.n_scores() > 0:
            zp = zp + self.calibrator.correction()[None, :, :]
        return np.sort(zp, axis=-1)            # monotonie : pas de croisement de quantiles

    def predict_series(self, series: np.ndarray, origins: np.ndarray | None = None,
                       calibrated: bool = True) -> np.ndarray:
        """Prévisions hors ligne sur une série complète (évaluation, simulateur RL).
        Retourne (n, H, Q) en req/s ; origines = indices de la série."""
        z = np.log1p(np.clip(np.asarray(series, dtype=float), 0, None))
        if origins is None:
            origins = np.arange(self.lookback - 1, len(z))
        zp = self._predict_z(z, np.asarray(origins), np.asarray(origins))
        if calibrated:
            zp = self._apply_calibration(zp)
        else:
            zp = np.sort(zp, axis=-1)
        return np.clip(np.expm1(zp), 0, None)

    # ----------------------------------------------------------------- en ligne
    def _observe(self, z_hist: np.ndarray, step: int) -> None:
        """Met à jour les scores de calibration avec les valeurs devenues connues."""
        if self._last_obs_step is not None and step <= self._last_obs_step:
            return
        self._last_obs_step = step
        y = z_hist[-1]
        for origin, zraw, zcal in self._pending:
            k = step - origin
            if 1 <= k <= self.horizon:
                if self.online and self.calibrator is not None:
                    self.calibrator.update(k, y - zraw[k - 1])
                if k == 1:
                    self.coverage.update(y, zcal[0])

    def predict(self, snap: MetricSnapshot) -> Forecast:
        if not self.fitted:
            raise RuntimeError("prévisionniste non entraîné")
        if snap.load_rps is None and not snap.load_history:
            raise ValueError("charge entrante indisponible")
        t0 = time.perf_counter()
        hist = list(snap.load_history) or [snap.load_rps]
        z = pad_history(np.log1p(np.clip(np.asarray(hist, dtype=float), 0, None)), self.lookback)
        step = int(round(snap.t / snap.step_s))
        self._observe(z, step)
        zraw = self._predict_z(z, np.array([len(z) - 1]), np.array([step]))
        zcal = self._apply_calibration(zraw)
        self._pending.append((step, zraw[0], zcal[0]))
        vals = np.clip(np.expm1(zcal[0]), 0, None)
        vals = np.maximum.accumulate(vals, axis=1)
        return Forecast(
            t_origin=snap.t,
            step_s=snap.step_s,
            horizon_steps=self.horizon,
            quantiles=self.quantiles,
            values=vals.round(4).tolist(),
            calibrated=self.calibrator is not None and self.calibrator.n_scores() > 0,
            coverage_last_24h=self.coverage.as_dict(),
            model_id=f"{self.name}-H{self.horizon}",
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    def warmup(self) -> None:
        """Premier appel de prédiction hors chronomètre (caches, structures rapides), sans
        toucher à l'état en ligne (calibration, couverture)."""
        if not self.fitted:
            return
        z = np.full(self.lookback, np.log1p(10.0))
        self._predict_z(z, np.array([len(z) - 1]), np.array([0]))

    def fresh_copy(self) -> "Forecaster":
        """Copie indépendante (état en ligne réinitialisé) pour une nouvelle exécution."""
        clone = copy.deepcopy(self)
        clone._pending.clear()
        clone._last_obs_step = None
        clone.coverage = RollingCoverage(self.quantiles)
        return clone
