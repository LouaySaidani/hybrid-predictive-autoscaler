"""Profils de charge (scénarios S1 à S6 du livrable, section 5.2).

Chaque profil est une fonction du temps τ (secondes, τ=0 = début de
l'échauffement) échantillonnée à la seconde. Si des traces réelles ont été
téléchargées (``python -m loadgen.fetch_traces``) dans loadgen/traces/, elles
sont utilisées ; sinon un générateur synthétique reproduisant leurs
caractéristiques (cycle diurne, rafales à queue lourde) est employé.

  S1  Diurne (Wikimedia)  : 1 h compressée en 1 min, mise à l'échelle sur [5 ; 120] req/s
  S2  Azure Functions     : invocations par minute, compression ×4, variations rapides
  S3  Rafales             : charge de base + rafales ×2, ×4, ×8 pendant 60 s
  S4  Goulot aval         : S1 + limite CPU réduite sur currencyservice
  S5  Goulot amont        : S1 + latence injectée sur productcatalogservice
  S6  Rampe               : montée linéaire jusqu'à saturation (profilage)
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

TRACES_DIR = Path(__file__).resolve().parent / "traces"

SCENARIOS: dict[str, dict] = {
    "S1": {"kind": "diurnal", "duration_s": 2880, "lo": 5, "hi": 120, "phase_h": 6, "source": "wikimedia",
           "description": "Diurne (Wikimedia), 1 h -> 1 min"},
    "S2": {"kind": "azure", "duration_s": 2880, "mean": 40, "compression": 4, "source": "azure",
           "description": "Azure Functions, compression x4"},
    "S3": {"kind": "bursts", "duration_s": 2400, "base": 20, "amplitudes": [2, 4, 8], "burst_s": 60,
           "interval_s": 360, "first_s": 360, "source": "synthetique", "description": "Rafales x2, x4, x8 (60 s)"},
    "S4": {"kind": "diurnal", "duration_s": 2880, "lo": 5, "hi": 120, "phase_h": 6, "source": "wikimedia",
           "modifiers": {"currencyservice": {"burst_factor": 0.6}},
           "description": "S1 + limite CPU réduite sur currencyservice"},
    "S5": {"kind": "diurnal", "duration_s": 2880, "lo": 5, "hi": 120, "phase_h": 6, "source": "wikimedia",
           "modifiers": {"productcatalogservice": {"extra_latency_ms": 40}},
           "description": "S1 + latence injectée sur productcatalogservice"},
    "S6": {"kind": "ramp", "duration_s": 1200, "lo": 5, "hi": 150, "source": "synthetique",
           "description": "Rampe 5 -> 150 req/s (profilage)"},
}


def scenario_spec(cfg: dict | None, name: str) -> dict:
    spec = copy.deepcopy(SCENARIOS[name])
    if cfg and name in (cfg.get("scenarios") or {}):
        spec.update(cfg["scenarios"][name])
    spec["name"] = name
    return spec


def load_key(spec: dict) -> str:
    """Identifie le processus de charge (S4/S5 partagent le prévisionniste de S1)."""
    keep = {k: v for k, v in spec.items() if k not in ("modifiers", "description", "name", "duration_s")}
    return f"{spec['kind']}-{hashlib.sha1(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:8]}"


# --------------------------------------------------------------------- générateurs
def _ar_noise(rng, n, phi=0.95, sigma=0.03):
    e = rng.standard_normal(n) * sigma * np.sqrt(1 - phi ** 2)
    out = np.zeros(n)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + e[i]
    return out


def _real_trace(name: str) -> np.ndarray | None:
    path = TRACES_DIR / f"{name}.csv"
    if not path.exists():
        return None
    vals = np.loadtxt(path, delimiter=",", skiprows=1, usecols=1)
    return vals if len(vals) > 24 else None


def _diurnal(tau, spec, rng):
    h = tau / 60.0 + spec.get("phase_h", 0)                  # 1 h compressée en 1 min
    h0, h1 = int(np.floor(h.min())) - 1, int(np.ceil(h.max())) + 2
    hours = np.arange(h0, h1)
    real = _real_trace("wikimedia_hourly")
    if real is not None:
        off = int(rng.integers(len(real)))
        v = real[(hours + off) % len(real)].astype(float)
        v = (v - real.min()) / max(real.max() - real.min(), 1e-9)
    else:
        hod = hours % 24
        dow = (hours // 24) % 7
        shape = 0.55 + 0.4 * np.sin(2 * np.pi * (hod - 9) / 24) + 0.1 * np.sin(4 * np.pi * (hod - 3) / 24)
        shape *= np.where(dow >= 5, 0.85, 1.0)
        shape *= np.exp(rng.normal(0, 0.06, len(hours)))
        v = np.clip((shape - 0.1) / 0.95, 0, 1.15)
    hourly = np.interp(h, hours, v)
    lam = spec["lo"] + (spec["hi"] - spec["lo"]) * hourly
    return lam * np.exp(_ar_noise(rng, len(tau), 0.97, 0.04))


def _azure(tau, spec, rng):
    step = 60.0 / spec.get("compression", 4)                 # 1 min de trace = 15 s
    m = np.floor(tau / step).astype(int)
    m0, m1 = m.min(), m.max() + 1
    minutes = np.arange(m0, m1)
    real = _real_trace("azure_minutely")
    if real is not None:
        off = int(rng.integers(len(real)))
        v = real[(minutes + off) % len(real)].astype(float)
        v = v / max(v.mean(), 1e-9)
    else:
        n = len(minutes)
        slow = 1 + 0.3 * np.sin(2 * np.pi * minutes / 1440) + 0.15 * np.sin(2 * np.pi * minutes / 97)
        ar = _ar_noise(rng, n, 0.9, 0.25)
        spikes = np.zeros(n)
        for i in np.flatnonzero(rng.random(n) < 1 / 40):
            amp = min(rng.pareto(2.0) + 1.0, 6.0) - 1.0
            dur = int(rng.integers(2, 6))
            spikes[i:i + dur] += amp * np.exp(-np.arange(min(dur, n - i)) / 2.0)
        v = slow * np.exp(ar) * (1 + spikes)
    lam = spec["mean"] * v[m - m0]
    lam = np.convolve(lam, np.ones(5) / 5, mode="same")      # lissage (pas d'escalier brutal)
    return lam * np.exp(_ar_noise(rng, len(tau), 0.9, 0.05))


def _bursts(tau, spec, rng):
    base = spec["base"] * (1 + 0.2 * np.sin(2 * np.pi * tau / 600)) * np.exp(_ar_noise(rng, len(tau), 0.97, 0.05))
    mult = np.ones(len(tau))
    t_end = tau.max()
    start, i = spec.get("first_s", 360), 0
    amps, dur = spec["amplitudes"], spec["burst_s"]
    while start < t_end:
        s0 = start + rng.uniform(-60, 60)
        amp = amps[i % len(amps)]
        up = np.clip((tau - s0) / 5.0, 0, 1)                  # montée en 5 s
        down = np.clip(1 - (tau - (s0 + dur)) / 10.0, 0, 1)   # descente en 10 s
        mult += (amp - 1) * np.minimum(up, down) * (tau >= s0)
        start += spec["interval_s"] * rng.uniform(0.7, 1.3)  # instants non périodiques
        i += 1
    return base * mult


def _ramp(tau, spec, rng):
    frac = np.clip(tau / spec["duration_s"], 0, 1)
    return (spec["lo"] + (spec["hi"] - spec["lo"]) * frac) * np.exp(_ar_noise(rng, len(tau), 0.9, 0.03))


GENERATORS = {"diurnal": _diurnal, "azure": _azure, "bursts": _bursts, "ramp": _ramp}


def generate(spec: dict, seed: int, t_start: float, n_seconds: int, scale: float = 1.0) -> np.ndarray:
    """λ(τ) pour τ = t_start, t_start+1, ... (n_seconds valeurs)."""
    rng = np.random.default_rng(seed)
    tau = t_start + np.arange(n_seconds, dtype=float)
    lam = GENERATORS[spec["kind"]](tau, spec, rng) * scale * spec.get("scale", 1.0)
    return np.clip(lam, 0.0, None)


def scenario_profile(spec: dict, seed: int, prefix_s: int, total_s: int) -> np.ndarray:
    """Profil d'une exécution : index 0 = τ = -prefix_s."""
    return generate(spec, seed, -prefix_s, prefix_s + total_s)


def training_series(spec: dict, duration_s: int, step_s: int, seed: int = 10_000) -> np.ndarray:
    """Série d'entraînement du prévisionniste (graine distincte des expériences),
    agrégée au pas de contrôle avec bruit de comptage de Poisson."""
    lam = generate(spec, seed, 0, duration_s)
    rng = np.random.default_rng(seed + 1)
    counts = rng.poisson(lam)
    n = len(counts) // step_s
    return counts[: n * step_s].reshape(n, step_s).mean(axis=1)


def write_profile_csv(path: str | Path, lam: np.ndarray) -> None:
    """Profil à la seconde pour k6 (colonnes t_s, rps)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write("t_s,rps\n")
        for t, v in enumerate(lam):
            fh.write(f"{t},{v:.3f}\n")
