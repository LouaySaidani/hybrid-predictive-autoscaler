"""Modèle de capacité et propagation des dépendances (M4, section 4.3.2).

    n_s(λ) = ⌈ (a_s λ + b_s) / (ρ_s c_s) ⌉

a_s intègre le fan-out du graphe d'appels (appels aval par requête frontend).
Les coefficients sont estimés par régression robuste (Huber) sur une rampe de
profilage (scénario S6) où tous les services sont sur-provisionnés.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class CapacityModel:
    params: dict[str, dict] = field(default_factory=dict)
    step_s: int = 15

    @classmethod
    def from_config(cls, cfg: dict) -> "CapacityModel":
        rho = cfg["guard"]["target_util"]
        params = {}
        for s in cfg["services"]:
            if not s.get("controlled", True):
                continue
            params[s["name"]] = dict(a=float(s["a"]), b=float(s.get("b", 0.0)), c=float(s["cpu_request_m"]),
                                     rho=float(s.get("target_util", rho)), delay_s=float(s.get("start_delay_s", 30)),
                                     r_min=int(s["r_min"]), r_max=int(s["r_max"]))
        return cls(params, int(cfg["control"]["dt_s"]))

    def required(self, service: str, lam: float) -> int:
        p = self.params[service]
        need = (p["a"] * max(lam, 0.0) + p["b"]) / (p["rho"] * p["c"])
        return max(1, math.ceil(need - 1e-9))

    def d_steps(self, service: str) -> int:
        return int(math.ceil(self.params[service]["delay_s"] / self.step_s))

    def lam_capacity(self, service: str, replicas: int) -> float:
        """Charge maximale (req/s) supportée à l'utilisation cible avec r réplicas."""
        p = self.params[service]
        return max((replicas * p["rho"] * p["c"] - p["b"]) / max(p["a"], 1e-9), 0.0)

    @property
    def services(self) -> list[str]:
        return list(self.params)


def fit_linear_huber(lam: np.ndarray, cpu: np.ndarray) -> tuple[float, float]:
    """Estime (a, b) dans cpu ≈ a λ + b par régression de Huber."""
    from sklearn.linear_model import HuberRegressor

    lam = np.asarray(lam, dtype=float)
    cpu = np.asarray(cpu, dtype=float)
    ok = np.isfinite(lam) & np.isfinite(cpu)
    reg = HuberRegressor(epsilon=1.35, max_iter=500).fit(lam[ok].reshape(-1, 1), cpu[ok])
    return float(max(reg.coef_[0], 1e-6)), float(max(reg.intercept_, 0.0))
