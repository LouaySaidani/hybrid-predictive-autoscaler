"""Robustesse de la campagne sur cluster : prédiction rapide du GBM (identique au bit
près à scikit-learn), délai de décision du cluster, critères de validité d'une
exécution et mise à l'écart des exécutions non exploitables."""
import pickle
from pathlib import Path

import numpy as np
import pytest

from agent.config import ROOT, load_config
from agent.forecast import QuantileGBM
from agent.forecast.fast_trees import FastForest
from agent.journal import Journal


def _series(n=2500, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 30 + 15 * np.sin(2 * np.pi * t / 96) + rng.gamma(2.0, 2.0, n)


@pytest.fixture(scope="module")
def gbm():
    return QuantileGBM(strategy="direct", horizon=3, quantiles=[0.5, 0.9], lags=40, season_steps=96,
                       max_iter=40).fit(_series())


def test_fast_forest_matches_sklearn_bit_for_bit(gbm):
    keys = [(k, q) for k in range(1, gbm.horizon + 1) for q in gbm.quantiles]
    ff = FastForest([gbm.models[k] for k in keys])
    from agent.forecast.features import build_features

    z = np.log1p(_series(600, 3))
    rng = np.random.default_rng(1)
    for trial in range(30):
        o = np.array([len(z) - 1 - int(rng.integers(0, 100))])
        X, _ = build_features(z, o, o + int(rng.integers(0, 10_000)), gbm.lags, gbm.season_steps)
        if trial % 5 == 0:                                   # valeurs manquantes
            X = X.copy()
            X[0, rng.integers(0, X.shape[1], 4)] = np.nan
        ref = np.array([gbm.models[k].predict(X)[0] for k in keys])
        assert np.array_equal(ff.predict_row(X[0]), ref)


def test_online_predict_uses_fast_path_and_matches(gbm):
    from agent.forecast.features import build_features

    z = np.log1p(_series(600, 4))
    o = np.array([len(z) - 1])
    fast = gbm._predict_z(z, o, o)
    assert gbm._fast                                       # chemin rapide actif
    X, lvl = build_features(z, o, o, gbm.lags, gbm.season_steps)
    slow = gbm._predict_raw(X, lvl)
    assert np.array_equal(fast, slow)


def test_fast_cache_not_pickled_and_copy_safe(gbm):
    gbm._fast_forest()
    clone = pickle.loads(pickle.dumps(gbm))
    assert getattr(clone, "_fast", None) is None
    fresh = gbm.fresh_copy()
    fresh.warmup()
    assert fresh._fast                                     # reconstruit par le préchauffage
    assert len(fresh._pending) == 0 and fresh._last_obs_step is None   # état en ligne intact


def test_cluster_decision_timeout_is_enf01_bound():
    cfg = load_config(ROOT / "configs" / "campaign_k8s_linkerd.yaml")
    assert cfg["control"]["decision_timeout_ms"] == 1000
    assert cfg["k8s"]["mesh"] == "linkerd"
    base = load_config(ROOT / "configs" / "base.yaml", {"capacity_file": None})
    assert base["control"]["decision_timeout_ms"] == 500     # simulateur inchangé


class _Loop:
    def __init__(self):
        self.journal = Journal()


def _loop_with(modes, events=()):
    loop = _Loop()
    for i, m in enumerate(modes, 1):
        loop.journal.decisions.append(dict(ts=15.0 * i, service="frontend", mode=m))
    for ts, kind in events:
        loop.journal.events.append(dict(ts=ts, type=kind, message=""))
    return loop


def test_validity_ok():
    from agent.orchestrator import check_run_validity

    loop = _loop_with(["NOMINAL"] * 100, [(15.0, "HORS_DELAI"), (30.0, "ECHEC_IA")])   # échauffement ignoré
    assert check_run_validity(loop, "hybride", 120, 15, 10_000, 12_000) == []


def test_validity_detects_timeouts_metrics_loss_and_missing_load():
    from agent.orchestrator import check_run_validity

    loop = _loop_with(["DEGRADE"] * 20 + ["NOMINAL"] * 80, [(150.0 + 15 * i, "HORS_DELAI") for i in range(20)])
    r = check_run_validity(loop, "ia", 120, 15, 10_000, 12_000)
    assert any("hors délai" in x for x in r)
    assert check_run_validity(loop, "hpa", 120, 15, 10_000, 12_000) == []    # le HPA ne dépend pas du délai
    loop2 = _loop_with(["NOMINAL"] * 10 + ["SECURITE"] * 10 + ["NOMINAL"] * 80)    # après l'échauffement
    assert any("SÉCURITÉ" in x for x in check_run_validity(loop2, "hybride", 120, 15, 10_000, 12_000))
    loop3 = _loop_with(["NOMINAL"] * 100)
    assert any("charge" in x for x in check_run_validity(loop3, "hybride", 120, 15, 1_000, 12_000))
    assert any("erreur" in x for x in check_run_validity(loop3, "hpa", 120, 15, 10_000, 12_000, 0.9))
    assert check_run_validity(loop3, "hpa", 120, 15, 10_000, 12_000, 0.05) == []    # rafales : quelques %


def test_set_aside_moves_run_out_of_report(tmp_path: Path):
    from agent.orchestrator import _set_aside

    run = tmp_path / "ablation__S3__ia__s1"
    run.mkdir()
    (run / "run.json").write_text("{}", encoding="utf-8")
    (run / "summary.json").write_text("{}", encoding="utf-8")
    dest = _set_aside(run, tmp_path, "INVALIDE : test")
    assert dest is not None and not run.exists()
    assert (dest / "raison.txt").read_text(encoding="utf-8").startswith("INVALIDE")
    assert list(tmp_path.glob("*/run.json")) == []          # le rapport ne la voit plus


def test_keep_awake_is_reentrant_and_harmless():
    from agent.power import keep_awake, on_battery

    with keep_awake():
        with keep_awake():
            pass
    assert on_battery() in (True, False, None)
