"""Environnement d'apprentissage par renforcement (sim-to-real, section 4.3.4).

Modèle fluide d'un service au pas de contrôle Δt :
  file    b_{t+1} = max(0, b_t + (a_s λ_t - ρmax c_s r^prêts) Δt)
  latence p95 ≈ 3 · t_appel / (1 - util), réplicas prêts après d_s pas.
Récompense : R_t = -(w_c r + w_v 1[violation] + w_d |Δr|) / 10.
Compatible Gymnasium (reset/step, masque d'actions) sans en dépendre.
"""
from __future__ import annotations

import math

import numpy as np

from agent.controllers.rl import ACTIONS, OBS_DIM, action_mask, rl_state


class ServiceEnv:
    def __init__(self, cfg: dict, traces: list[tuple[np.ndarray, np.ndarray]], seed: int = 0,
                 episode_steps: int = 240):
        self.cfg = cfg
        self.traces = traces                  # [(λ par pas (n,), prévisions (n, H, Q))]
        self.rng = np.random.default_rng(seed)
        self.episode_steps = episode_steps
        self.dt = cfg["control"]["dt_s"]
        self.qs = list(cfg["forecast"]["quantiles"])
        self.H = cfg["forecast"]["horizon"]
        c = cfg["controller"]
        self.w_c, self.w_v, self.w_d = c["w_c"], c["w_v"], c["w_d"]
        self.rho = cfg["guard"]["target_util"]
        self.slo = cfg["slo"]["p95_ms"]
        self.services = [s for s in cfg["services"] if s.get("controlled", True)]
        self.observation_dim, self.n_actions = OBS_DIM, len(ACTIONS)

    def _q(self, q):
        return self.qs.index(q) if q in self.qs else int(np.argmin(np.abs(np.array(self.qs) - q)))

    def _obs(self):
        s = self.svc
        fc = self.fc[self.i]
        d = min(max(self.d, 1), self.H)
        cap_max = max((s["r_max"] * self.rho * s["cpu_request_m"] - s["b"]) / s["a"], 1e-6)
        i50, i90 = self._q(0.5), self._q(0.9)
        return rl_state(self.r, s["r_max"], self.util, self.p95 / self.slo,
                        (fc[d - 1, i50] / cap_max, fc[d - 1, i90] / cap_max, fc[-1, i90] / cap_max), self.tau)

    def action_masks(self) -> np.ndarray:
        return action_mask(self.r, self.svc["r_min"], self.svc["r_max"])

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.svc = self.services[self.rng.integers(len(self.services))]
        sim = self.svc["sim"]
        self.cost_call = sim["calls"] * sim["cpu_per_call_m"]
        self.t_call = sim["cpu_per_call_m"] / (self.svc["cpu_request_m"] * sim.get("burst_factor", 1.25)) * 1000
        self.d = int(math.ceil(sim["start_delay_s"] / self.dt))
        lam, fc = self.traces[self.rng.integers(len(self.traces))]
        self.lam, self.fc = lam, fc
        self.i = int(self.rng.integers(0, len(lam) - self.episode_steps - 1))
        need = (self.svc["a"] * lam[self.i] + self.svc["b"]) / (self.rho * self.svc["cpu_request_m"])
        self.r = self.ready = int(np.clip(math.ceil(need), self.svc["r_min"], self.svc["r_max"]))
        self.pending: list[int] = []
        self.backlog, self.util, self.p95, self.tau, self.k = 0.0, 0.5, 0.0, 10, 0
        return self._obs(), {"action_mask": self.action_masks()}

    def step(self, action: int):
        delta = int(ACTIONS[action])
        new_r = int(np.clip(self.r + delta, self.svc["r_min"], self.svc["r_max"]))
        if new_r > self.r:
            self.pending += [self.k + self.d] * (new_r - self.r)
        elif new_r < self.r:
            rm = self.r - new_r
            while rm and self.pending:
                self.pending.pop()
                rm -= 1
            self.ready = max(self.ready - rm, 0)
        self.tau = 0 if new_r != self.r else self.tau + 1
        self.r = new_r
        self.k += 1
        self.i += 1
        arrived = [p for p in self.pending if p <= self.k]
        self.ready += len(arrived)
        self.pending = [p for p in self.pending if p > self.k]
        sim = self.svc["sim"]
        demand = self.cost_call * self.lam[self.i]
        cap = self.ready * self.svc["cpu_request_m"] * sim.get("burst_factor", 1.25)
        self.backlog = max(0.0, self.backlog + (demand - cap) * self.dt)
        rho = min(demand / cap, 0.97) if cap > 0 else 0.97
        self.util = demand / max(self.ready * self.svc["cpu_request_m"], 1e-6)
        self.p95 = 3 * self.t_call / (1 - rho) + (self.backlog / cap * 1000 if cap > 0 else 5000)
        viol = self.backlog > 0 or rho > 0.85
        reward = -(self.w_c * self.r + self.w_v * viol + self.w_d * abs(delta)) / 10.0
        done = self.k >= self.episode_steps
        return self._obs(), reward, False, done, {"action_mask": self.action_masks(), "violation": viol}
