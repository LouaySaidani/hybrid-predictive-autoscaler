"""Contrôle prédictif (MPC) avec marge d'incertitude (section 4.3.3, algorithme 1).

Pour chaque service s, à l'instant t (une décision prise en t+k ne prend effet
qu'en t+k+d_s) :

  min  Σ_{k=0}^{H-1-d}  w_c r_k + w_v (D_k - r_k)_+ + w_d (r_k - r_{k-1})²
  s.c. r_min <= r_k <= r_max,  |r_k - r_{k-1}| <= Δmax,  r_k entier
  avec D_k = n_s( λ̃^{(α)}_{t+k+d} )

Résolution exacte par programmation dynamique, O(K · R · (2Δmax+1)).
Avec une contrainte de budget CPU global, le problème couplé est résolu en
programme linéaire en nombres entiers (scipy.optimize.milp).
Seule la première décision est appliquée (horizon glissant).
"""
from __future__ import annotations

import time

import numpy as np

from agent.capacity import CapacityModel
from agent.contracts import Forecast, MetricSnapshot, Proposal
from agent.controllers.base import Controller


def stage_cost(r, r_prev, demand, w_c, w_v, w_d):
    return w_c * r + w_v * np.maximum(demand - r, 0) + w_d * (r - r_prev) ** 2


def solve_dp(r_cur: int, demands, r_min: int, r_max: int, dmax: int, w_c: float, w_v: float,
             w_d: float) -> tuple[list[int], float]:
    """Plan optimal (r_0..r_{K-1}) et son coût, par programmation dynamique arrière."""
    demands = np.asarray(demands, dtype=float)
    R = np.arange(r_min, r_max + 1)
    n, K = len(R), len(demands)
    if K == 0:
        return [], 0.0
    V = np.zeros(n)
    policy = np.zeros((K, n), dtype=int)
    move = np.abs(R[None, :] - R[:, None])                 # move[i, j] = |r_j - r_i|
    allowed = move <= dmax
    for k in range(K - 1, -1, -1):
        cost = (w_c * R + w_v * np.maximum(demands[k] - R, 0))[None, :] \
            + w_d * (R[None, :] - R[:, None]) ** 2 + V[None, :]
        cost = np.where(allowed, cost, np.inf)
        policy[k] = np.argmin(cost, axis=1)
        V = cost[np.arange(n), policy[k]]
    i = int(np.clip(r_cur, r_min, r_max) - r_min)
    total = float(V[i])
    plan = []
    for k in range(K):
        i = int(policy[k, i])
        plan.append(int(R[i]))
    return plan, total


def plan_cost(plan, r_cur, demands, w_c, w_v, w_d) -> float:
    total, prev = 0.0, r_cur
    for r, d in zip(plan, demands):
        total += float(stage_cost(r, prev, d, w_c, w_v, w_d))
        prev = r
    return total


def solve_milp(problems: dict[str, dict], budget_m: float, dmax: int, w_c: float, w_v: float,
               w_d: float) -> dict[str, list[int]]:
    """MPC couplé avec budget CPU global Σ_s c_s r_{s,k} <= B (terme quadratique linéarisé |Δr|).

    problems[s] = {r_cur, demands (K,), r_min, r_max, c}
    """
    from scipy.optimize import Bounds, LinearConstraint, milp

    names = list(problems)
    K = min(len(p["demands"]) for p in problems.values())
    S = len(names)
    nv = 4 * S * K                                           # r, u (déficit), p (+Δ), m (-Δ)

    def idx(kind, s, k):
        return ((kind * S) + s) * K + k

    c = np.zeros(nv)
    lb, ub = np.zeros(nv), np.full(nv, np.inf)
    integrality = np.zeros(nv)
    rows, lo, hi = [], [], []
    for si, name in enumerate(names):
        p = problems[name]
        for k in range(K):
            r, u, pp, mm = idx(0, si, k), idx(1, si, k), idx(2, si, k), idx(3, si, k)
            c[r], c[u], c[pp], c[mm] = w_c, w_v, w_d, w_d
            lb[r], ub[r], integrality[r] = p["r_min"], p["r_max"], 1
            ub[pp] = ub[mm] = dmax
            row = np.zeros(nv)                                # u + r >= D
            row[u], row[r] = 1, 1
            rows.append(row), lo.append(p["demands"][k]), hi.append(np.inf)
            row = np.zeros(nv)                                # r_k - r_{k-1} - p + m = 0
            row[r], row[pp], row[mm] = 1, -1, 1
            if k > 0:
                row[idx(0, si, k - 1)] = -1
                rows.append(row), lo.append(0), hi.append(0)
            else:
                rows.append(row), lo.append(p["r_cur"]), hi.append(p["r_cur"])
    for k in range(K):                                        # budget global
        row = np.zeros(nv)
        for si, name in enumerate(names):
            row[idx(0, si, k)] = problems[name]["c"]
        rows.append(row), lo.append(-np.inf), hi.append(budget_m)
    res = milp(c, constraints=LinearConstraint(np.array(rows), lo, hi), bounds=Bounds(lb, ub),
               integrality=integrality, options={"time_limit": 0.3})
    if res.x is None:
        raise RuntimeError(f"MILP infaisable : {res.message}")
    x = np.round(res.x).astype(int)
    return {name: [int(x[idx(0, si, k)]) for k in range(K)] for si, name in enumerate(names)}


class MPCController(Controller):
    name = "mpc"

    def __init__(self, capacity: CapacityModel, alpha: float = 0.95, w_c: float = 1.0, w_v: float = 20.0,
                 w_d: float = 0.5, dmax: int = 3, budget_m: float | None = None):
        self.capacity = capacity
        self.alpha, self.w_c, self.w_v, self.w_d = alpha, w_c, w_v, w_d
        self.dmax, self.budget_m = int(dmax), budget_m

    @classmethod
    def from_config(cls, cfg: dict, capacity: CapacityModel) -> "MPCController":
        c = cfg["controller"]
        return cls(capacity, c["alpha"], c["w_c"], c["w_v"], c["w_d"], c.get("dmax", 3), c.get("budget_m"))

    def demands(self, service: str, fc: Forecast, lam_now: float) -> list[float]:
        lam = fc.quantile(self.alpha)                        # lam[i] = λ̃ en t+i+1
        d = self.capacity.d_steps(service)
        K = max(fc.horizon_steps - d, 1)
        out = []
        for k in range(K):
            j = k + d                                        # effet en t+k+d
            lam_j = lam_now if j == 0 else lam[min(j, fc.horizon_steps) - 1]
            out.append(self.capacity.required(service, lam_j))
        return out

    def propose(self, snap: MetricSnapshot, fc: Forecast) -> Proposal:
        t0 = time.perf_counter()
        lam_now = snap.load_rps if snap.load_rps is not None else float(fc.quantile(0.5)[0])
        problems = {}
        for s in self.capacity.services:
            p = self.capacity.params[s]
            problems[s] = dict(r_cur=snap.services[s].replicas_desired, demands=self.demands(s, fc, lam_now),
                               r_min=p["r_min"], r_max=p["r_max"], c=p["c"])
        plans, cost = {}, 0.0
        if self.budget_m:
            plans = solve_milp(problems, self.budget_m, self.dmax, self.w_c, self.w_v, self.w_d)
        else:
            for s, pb in problems.items():
                plans[s], c = solve_dp(pb["r_cur"], pb["demands"], pb["r_min"], pb["r_max"], self.dmax,
                                       self.w_c, self.w_v, self.w_d)
                cost += c
        return Proposal(t=snap.t, controller="mpc", alpha=self.alpha,
                        replicas={s: plan[0] for s, plan in plans.items()}, plan=plans, cost=cost,
                        latency_ms=(time.perf_counter() - t0) * 1000)
