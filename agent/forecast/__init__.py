"""Module M3 — prévision probabiliste multi-horizon."""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

from agent.config import MODELS_DIR
from agent.forecast.base import Forecaster
from agent.forecast.gbm import QuantileGBM
from agent.forecast.naive import SeasonalNaive

__all__ = ["Forecaster", "SeasonalNaive", "QuantileGBM", "make_forecaster", "load_or_train"]


def make_forecaster(cfg: dict) -> Forecaster:
    fc = cfg["forecast"]
    kw = dict(horizon=fc["horizon"], quantiles=fc["quantiles"], step_s=cfg["control"]["dt_s"],
              season_steps=fc["season_steps"], lags=fc["lags"], calibrate=fc.get("calibrate", True),
              online=fc.get("online_recalibration", True), calib_frac=fc.get("calib_frac", 0.25),
              online_window=fc.get("online_window", 960))
    model = fc["model"]
    if model == "naive":
        return SeasonalNaive(**kw)
    if model == "gbm":
        return QuantileGBM(strategy=fc.get("strategy", "direct"), max_iter=fc.get("max_iter", 120), **kw)
    if model == "lstm":
        from agent.forecast.lstm import QuantileLSTM

        return QuantileLSTM(**kw)
    raise ValueError(f"modèle de prévision inconnu : {model}")


def _cache_key(cfg: dict, scenario_key: str) -> str:
    blob = json.dumps({"forecast": cfg["forecast"], "dt": cfg["control"]["dt_s"], "scenario": scenario_key},
                      sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def model_path(cfg: dict, scenario_key: str) -> Path:
    return MODELS_DIR / f"forecaster_{cfg['forecast']['model']}_{_cache_key(cfg, scenario_key)}.pkl"


def load_or_train(cfg: dict, scenario_key: str, train_series: np.ndarray | None = None,
                  verbose: bool = True) -> Forecaster:
    """Charge le prévisionniste depuis models/ ou l'entraîne puis le sauvegarde."""
    path = model_path(cfg, scenario_key)
    if path.exists():
        with path.open("rb") as fh:
            return pickle.load(fh)
    if train_series is None:
        raise FileNotFoundError(f"aucun modèle en cache ({path}) et aucune série d'entraînement")
    if verbose:
        print(f"[M3] entraînement {cfg['forecast']['model']} pour {scenario_key} ({len(train_series)} pas)...",
              flush=True)
    model = make_forecaster(cfg).fit(train_series)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(model, fh)
    tmp.replace(path)
    return model
