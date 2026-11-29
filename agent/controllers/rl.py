"""Agent par renforcement (section 4.3.4) — politique PPO entraînée sur le simulateur.

État (normalisé, partagé par tous les services) :
  ( r/r_max, util, p95/SLO, λ̃0.5_{t+d}, λ̃0.9_{t+d}, λ̃0.9_{t+H}, τ_dernière action )
les charges étant rapportées à la capacité maximale du service (r_max réplicas
à l'utilisation cible). Action : Δr ∈ {-2,-1,0,+1,+2}, actions hors bornes masquées.
"""
from __future__ import annotations

import time

import numpy as np

from agent.capacity import CapacityModel
from agent.config import resolve_path
from agent.contracts import Forecast, MetricSnapshot, Proposal
from agent.controllers.base import Controller

ACTIONS = np.array([-2, -1, 0, 1, 2])
OBS_DIM = 7


def rl_state(r: int, r_max: int, util: float, p95_ratio: float, lam_rel: tuple[float, float, float],
             tau_steps: int) -> np.ndarray:
    return np.array([r / r_max, min(util, 3.0) / 3.0 * 2, min(p95_ratio, 5.0) / 5.0,
                     min(lam_rel[0], 3.0), min(lam_rel[1], 3.0), min(lam_rel[2], 3.0),
                     min(tau_steps, 20) / 20.0], dtype=np.float32)


def action_mask(r: int, r_min: int, r_max: int) -> np.ndarray:
    nxt = r + ACTIONS
    return (nxt >= r_min) & (nxt <= r_max)


class RLController(Controller):
    name = "rl"

    def __init__(self, capacity: CapacityModel, policy_path: str, slo_p95_ms: float = 300.0):
        from sim.ppo import load_policy

        self.capacity = capacity
        self.policy = load_policy(resolve_path(policy_path))
        self.slo = slo_p95_ms
        self.last_action_t: dict[str, float] = {}

    @classmethod
    def from_config(cls, cfg: dict, capacity: CapacityModel) -> "RLController":
        return cls(capacity, cfg["controller"]["rl_policy"], cfg["slo"]["p95_ms"])

    def propose(self, snap: MetricSnapshot, fc: Forecast) -> Proposal:
        t0 = time.perf_counter()
        q50, q90 = fc.quantile(0.5), fc.quantile(0.9)
        replicas = {}
        for s in self.capacity.services:
            p = self.capacity.params[s]
            sm = snap.services[s]
            r = sm.replicas_desired
            d = min(max(self.capacity.d_steps(s), 1), fc.horizon_steps)
            cap_max = max(self.capacity.lam_capacity(s, p["r_max"]), 1e-6)
            util = (sm.cpu_m or 0.0) / max(sm.replicas_ready * p["c"], 1e-6)
            tau = int((snap.t - self.last_action_t.get(s, -1e9)) / snap.step_s)
            obs = rl_state(r, p["r_max"], util, (snap.p95_ms or 0.0) / self.slo,
                           (q50[d - 1] / cap_max, q90[d - 1] / cap_max, q90[-1] / cap_max), tau)
            a = self.policy.act(obs, action_mask(r, p["r_min"], p["r_max"]))
            new_r = int(np.clip(r + ACTIONS[a], p["r_min"], p["r_max"]))
            if new_r != r:
                self.last_action_t[s] = snap.t
            replicas[s] = new_r
        return Proposal(t=snap.t, controller="rl", replicas=replicas, latency_ms=(time.perf_counter() - t0) * 1000)
