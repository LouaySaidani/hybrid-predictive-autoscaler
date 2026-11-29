"""MPC (M4) : la programmation dynamique est comparée à une énumération exhaustive
sur de petits cas ; MILP avec budget ; modèle de capacité."""
import itertools

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from agent.capacity import CapacityModel, fit_linear_huber
from agent.controllers.mpc import plan_cost, solve_dp, solve_milp


def exhaustive(r_cur, demands, r_min, r_max, dmax, w):
    best = (np.inf, None)
    for plan in itertools.product(range(r_min, r_max + 1), repeat=len(demands)):
        prev, ok = r_cur, True
        for r in plan:
            if abs(r - prev) > dmax:
                ok = False
                break
            prev = r
        if ok:
            c = plan_cost(plan, r_cur, demands, *w)
            if c < best[0] - 1e-9:
                best = (c, list(plan))
    return best


@settings(max_examples=150, deadline=None)
@given(r_cur=st.integers(1, 5), demands=st.lists(st.integers(0, 7), min_size=1, max_size=4),
       dmax=st.integers(1, 3), w_v=st.sampled_from([1.0, 5.0, 20.0]), w_d=st.sampled_from([0.0, 0.5, 2.0]))
def test_dp_matches_exhaustive(r_cur, demands, dmax, w_v, w_d):
    w = (1.0, w_v, w_d)
    plan, cost = solve_dp(r_cur, demands, 1, 5, dmax, *w)
    best_cost, _ = exhaustive(r_cur, demands, 1, 5, dmax, w)
    assert abs(cost - best_cost) < 1e-6
    assert abs(plan_cost(plan, r_cur, demands, *w) - cost) < 1e-6


def test_dp_anticipates_delay():
    # demande qui monte à 6 dans 3 pas, Δmax = 2 : il faut commencer à monter maintenant
    plan, _ = solve_dp(1, [1, 1, 6, 6], 1, 8, 2, 1.0, 20.0, 0.5)
    assert plan[0] >= 2 and plan[2] >= 5


def test_milp_respects_budget():
    problems = {"a": dict(r_cur=2, demands=[4, 4, 4], r_min=1, r_max=8, c=100.0),
                "b": dict(r_cur=2, demands=[4, 4, 4], r_min=1, r_max=8, c=100.0)}
    plans = solve_milp(problems, budget_m=600, dmax=3, w_c=1, w_v=20, w_d=0.5)
    for k in range(3):
        assert 100 * plans["a"][k] + 100 * plans["b"][k] <= 600
    unconstrained = solve_milp(problems, budget_m=10_000, dmax=3, w_c=1, w_v=20, w_d=0.5)
    assert unconstrained["a"][0] == 4 and unconstrained["b"][0] == 4


def test_capacity_required(cfg):
    cap = CapacityModel.from_config(cfg)
    # frontend : a = 3, b = 4, c = 100, ρ = 0,6 -> ⌈(3·100 + 4) / 60⌉ = 6
    assert cap.required("frontend", 100) == 6
    assert cap.required("frontend", 0) == 1
    assert cap.d_steps("frontend") == 2


def test_huber_recovers_coefficients():
    rng = np.random.default_rng(0)
    lam = rng.uniform(5, 150, 300)
    cpu = 2.5 * lam + 10 + rng.normal(0, 3, 300)
    cpu[::25] += 400                                         # valeurs aberrantes
    a, b = fit_linear_huber(lam, cpu)
    assert abs(a - 2.5) < 0.1 and abs(b - 10) < 5
