"""Profils de charge (M1) et indicateurs de l'évaluateur (M8)."""
import numpy as np
import pandas as pd

from eval.metrics import inversions, slo_windows, weighted_quantiles
from eval.stats import bootstrap_ci, paired_vs_reference
from loadgen.profiles import SCENARIOS, scenario_profile, scenario_spec, training_series


def test_all_profiles_generate(cfg):
    for name in SCENARIOS:
        spec = scenario_spec(cfg, name)
        lam = scenario_profile(spec, seed=1, prefix_s=60, total_s=600)
        assert len(lam) == 660 and np.all(lam >= 0) and np.isfinite(lam).all()


def test_profiles_are_seeded(cfg):
    spec = scenario_spec(cfg, "S2")
    a = scenario_profile(spec, 3, 0, 600)
    b = scenario_profile(spec, 3, 0, 600)
    c = scenario_profile(spec, 4, 0, 600)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_bursts_reach_amplitude(cfg):
    spec = scenario_spec(cfg, "S3")
    lam = scenario_profile(spec, 1, 0, 2400)
    assert lam.max() > 5 * spec["base"]                     # rafale ×8 présente


def test_training_series_step(cfg):
    s = training_series(scenario_spec(cfg, "S1"), 3600, 15)
    assert len(s) == 240


def test_weighted_quantiles():
    v = np.arange(1, 101, dtype=float)
    assert weighted_quantiles(v, np.ones(100), (0.95,))[0] == 95


def test_inversions():
    assert inversions([1, 2, 3, 2, 2, 3, 1]) == 3
    assert inversions([1, 1, 1]) == 0


def test_slo_windows_violation():
    ts = np.repeat(np.arange(120), 10).astype(float)
    lat = np.where(ts < 60, 100.0, 900.0)
    df = slo_windows(ts, lat, np.zeros_like(ts, dtype=bool), np.ones_like(ts), 0, 120, 60,
                     {"p95_ms": 300, "p99_ms": 600, "error_rate": 0.01})
    assert df.violation.tolist() == [0, 1]


def test_bootstrap_and_paired():
    med, lo, hi = bootstrap_ci([1, 2, 3, 4, 5])
    assert lo <= med <= hi
    df = pd.DataFrame(dict(scenario="S3", arm=["hpa"] * 3 + ["hybride"] * 3, seed=[1, 2, 3] * 2,
                           violations=[10, 12, 8, 2, 3, 1]))
    r = paired_vs_reference(df, "violations")
    assert r.ecart_relatif.iloc[0] < -0.5
