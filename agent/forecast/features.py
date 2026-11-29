"""Variables explicatives de la prévision (section 4.3.1 du livrable).

On travaille dans l'espace z = log1p(λ) : les quantiles sont équivariants par
transformation monotone, et ce changement d'échelle rend les modèles robustes
au facteur d'échelle de la charge. Toutes les variables sont exprimées
relativement au niveau courant (moyenne des 4 derniers pas).
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ROLL_WINDOWS = (4, 20, 60)   # 1, 5 et 15 min à 15 s
SLOPE_STEPS = 4


def lookback(lags: int) -> int:
    """Nombre de points d'historique nécessaires pour une origine."""
    return max(lags, max(ROLL_WINDOWS), SLOPE_STEPS + 1)


def pad_history(z: np.ndarray, needed: int) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    if len(z) == 0:
        z = np.zeros(1)
    if len(z) < needed:
        z = np.concatenate([np.full(needed - len(z), z[0]), z])
    return z


def level(z: np.ndarray, origins: np.ndarray) -> np.ndarray:
    win = sliding_window_view(z, 4)[origins - 3]
    return win.mean(axis=1)


def build_features(z: np.ndarray, origins: np.ndarray, abs_steps: np.ndarray, lags: int,
                   season_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Retourne (X, niveau). ``origins`` : indices dans z ; ``abs_steps`` : pas absolus (phase)."""
    origins = np.asarray(origins, dtype=int)
    lb = lookback(lags)
    if origins.min() < lb - 1:
        raise ValueError("historique insuffisant pour construire les variables")
    win = sliding_window_view(z, lb)[origins - lb + 1]          # (n, lb), dernier = origine
    lvl = win[:, -4:].mean(axis=1)
    cols = [win[:, -lags:][:, ::-1] - lvl[:, None]]               # retards λ_t..λ_{t-L+1}
    for w in ROLL_WINDOWS:
        seg = win[:, -w:]
        cols.append((seg.mean(axis=1) - lvl)[:, None])
        cols.append(seg.std(axis=1)[:, None])
    phase = 2 * np.pi * (np.asarray(abs_steps) % season_steps) / season_steps
    cols.append(np.sin(phase)[:, None])
    cols.append(np.cos(phase)[:, None])
    cols.append(((win[:, -1] - win[:, -1 - SLOPE_STEPS]) / SLOPE_STEPS)[:, None])
    cols.append(lvl[:, None])
    return np.hstack(cols), lvl


def pinball_loss(y: np.ndarray, yhat: np.ndarray, q: float) -> float:
    diff = np.asarray(y) - np.asarray(yhat)
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))
