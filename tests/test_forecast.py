"""Prévision (M3) : perte pinball, calibration conforme (couverture sur données
synthétiques), monotonie des quantiles, contrat I2."""
import numpy as np
import pytest
from pydantic import ValidationError

from agent.contracts import Forecast, MetricSnapshot, ServiceMetrics
from agent.forecast import QuantileGBM, SeasonalNaive
from agent.forecast.conformal import ConformalCalibrator
from agent.forecast.features import pinball_loss


def synthetic(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 40 + 25 * np.sin(2 * np.pi * t / 96) + rng.gamma(2.0, 3.0, n)


def test_pinball_loss():
    assert pinball_loss([10], [8], 0.9) == pytest.approx(0.9 * 2)
    assert pinball_loss([10], [12], 0.9) == pytest.approx(0.1 * 2)


def test_conformal_correction_level():
    cal = ConformalCalibrator(1, [0.9], window=None)
    scores = np.arange(1, 100, dtype=float).reshape(-1, 1, 1)   # 99 scores 1..99
    cal.fit(scores)
    # ⌈(n+1)·0,9⌉ / n = 90/99 -> quantile « higher » = 90
    assert cal.correction()[0, 0] == 90


@pytest.mark.parametrize("model_cls", [SeasonalNaive, QuantileGBM])
def test_calibrated_coverage(model_cls):
    kw = dict(horizon=4, quantiles=[0.5, 0.9], season_steps=96, lags=40, calibrate=True)
    if model_cls is QuantileGBM:
        kw.update(strategy="shared", max_iter=60)
    m = model_cls(**kw).fit(synthetic(3000, 0))
    test = synthetic(1500, 1)
    origins = np.arange(m.lookback - 1, len(test) - m.horizon)
    truth = test[origins[:, None] + np.arange(1, m.horizon + 1)[None, :]]
    cal = m.predict_series(test, origins)
    for j, q in enumerate(m.quantiles):
        cov = (truth <= cal[:, :, j]).mean()
        assert abs(cov - q) < 0.05, (q, cov)                # couverture visée ± quelques points
    assert np.all(np.diff(cal, axis=-1) >= -1e-9)           # pas de croisement de quantiles


def test_online_predict_produces_valid_contract():
    m = SeasonalNaive(horizon=20, quantiles=[0.5, 0.9, 0.95, 0.99], lags=40).fit(synthetic(2000))
    hist = list(synthetic(200, 3))
    s = MetricSnapshot(t=3000.0, load_rps=hist[-1], load_history=hist, services={
        "frontend": ServiceMetrics(name="frontend", cpu_m=10, cpu_request_m=100, replicas_ready=1,
                                   replicas_desired=1)})
    fc = m.predict(s)
    assert fc.horizon_steps == 20 and len(fc.values) == 20 and fc.schema_version == "1.0"
    assert not fc.is_stale(3015.0) and fc.is_stale(3031.0)
    assert len(fc.quantile(0.95)) == 20 and np.all(fc.quantile(0.92) >= fc.quantile(0.9) - 1e-9)


def test_contract_rejects_invalid():
    base = dict(t_origin=0, step_s=15, horizon_steps=2, quantiles=[0.5, 0.9], calibrated=True, model_id="x")
    Forecast(values=[[1, 2], [1, 3]], **base)
    with pytest.raises(ValidationError):
        Forecast(values=[[2, 1], [1, 3]], **base)            # quantiles croisés
    with pytest.raises(ValidationError):
        Forecast(values=[[1, 2]], **base)                    # mauvais nombre de lignes
    with pytest.raises(ValidationError):
        Forecast(values=[[-1, 2], [1, 3]], **base)           # valeur négative
    with pytest.raises(ValidationError):
        Forecast(values=[[1, 2], [1, 3]], **{**base, "quantiles": [0.9, 0.5]})
