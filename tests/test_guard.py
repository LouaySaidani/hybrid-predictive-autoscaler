"""Garde-fou (M5) : formule HPA, invariant r_final >= r_HPA (ENF-04) par tests de
propriétés, refroidissement, bornes, fonction totale."""
from hypothesis import given, settings
from hypothesis import strategies as st

from agent.contracts import MetricSnapshot, Proposal, ServiceMetrics
from agent.guard import Guard, hpa_recommendation


def snap(t, cpu, desired, ready=None, name="frontend", req=100.0):
    return MetricSnapshot(t=t, load_rps=10.0, services={name: ServiceMetrics(
        name=name, cpu_m=cpu, cpu_request_m=req, replicas_ready=desired if ready is None else ready,
        replicas_desired=desired)})


def one_service(cfg, **guard):
    from agent.config import deep_merge

    c = deep_merge(cfg, {"guard": guard})
    c["services"] = [s for s in c["services"] if s["name"] == "frontend"]
    return c


# ------------------------------------------------------------- formule HPA
def test_hpa_formula_basic():
    # U = 300 m, c = 100 m, ρ = 0,6 -> ⌈300 / 60⌉ = 5
    assert hpa_recommendation(300, 2, 100, 0.6, 0.1, 1, 8) == 5
    assert hpa_recommendation(300, 4, 100, 0.6, 0.1, 1, 8) == 5


def test_hpa_scale_up_policy():
    # ⌈1000 / 60⌉ = 17, mais la hausse est limitée à r + max(4, r) = 6, puis r_max = 8
    assert hpa_recommendation(1000, 2, 100, 0.6, 0.1, 1, 20) == 6
    assert hpa_recommendation(1000, 6, 100, 0.6, 0.1, 1, 8) == 8


def test_hpa_tolerance_keeps_current():
    # ratio = 250 / (4 × 0,6 × 100) = 1,04 : dans la tolérance de 10 %
    assert hpa_recommendation(250, 4, 100, 0.6, 0.1, 1, 8) == 4


def test_hpa_bounds_and_missing_cpu():
    assert hpa_recommendation(10_000, 8, 100, 0.6, 0.1, 1, 8) == 8
    assert hpa_recommendation(0, 3, 100, 0.6, 0.1, 1, 8) == 1
    assert hpa_recommendation(None, 3, 100, 0.6, 0.1, 1, 8) == 3


# --------------------------------------------------- invariant (propriétés)
@settings(max_examples=300, deadline=None)
@given(steps=st.lists(st.tuples(st.floats(0, 2000), st.one_of(st.none(), st.integers(0, 12))), min_size=1,
                      max_size=40),
       r0=st.integers(1, 8), cooldown=st.sampled_from([0, 60, 120]), hyst=st.integers(0, 2),
       dmax_up=st.integers(1, 6), window_on=st.sampled_from(["candidat", "hpa"]),
       after=st.sampled_from(["down", "up", "any"]))
def test_invariant_final_ge_floor(cfg, steps, r0, cooldown, hyst, dmax_up, window_on, after):
    c = one_service(cfg, cooldown_s=cooldown, hysteresis=hyst, dmax_up=dmax_up, window_on=window_on,
                    cooldown_after=after)
    g = Guard(c, "hybride")
    r = r0
    for i, (cpu, prop) in enumerate(steps):
        s = snap(15.0 * i, cpu, r)
        p = None if prop is None else Proposal(t=s.t, controller="mpc", replicas={"frontend": prop})
        d = g.validate(p, s)[0]
        assert d.r_final >= d.r_hpa, d                       # ENF-04
        assert 1 <= d.r_final <= 8                           # bornes
        g.commit([d])
        r = d.r_final


@settings(max_examples=200, deadline=None)
@given(cpu=st.floats(0, 1500), r=st.integers(1, 8), prop=st.integers(0, 8))
def test_ia_arm_only_bounds(cfg, cpu, r, prop):
    g = Guard(one_service(cfg), "ia")
    d = g.validate(Proposal(t=0, controller="mpc", replicas={"frontend": prop}), snap(0, cpu, r))[0]
    assert d.r_final == min(max(prop, 1), 8)


def test_no_decrease_during_cooldown(cfg):
    c = one_service(cfg, cooldown_s=120, cooldown_after="down", window_s=0, hysteresis=0)
    g = Guard(c, "hybride")
    d = g.validate(Proposal(t=0, controller="mpc", replicas={"frontend": 3}), snap(0, 60, 5))[0]
    assert d.r_final == 4                                    # baisse limitée à Δmax = 1
    g.commit([d])
    d2 = g.validate(Proposal(t=15, controller="mpc", replicas={"frontend": 1}), snap(15, 30, 4))[0]
    assert d2.r_final == 4 and d2.rule == "REFROID"
    g.commit([d2])
    d3 = g.validate(Proposal(t=150, controller="mpc", replicas={"frontend": 1}), snap(150, 30, 4))[0]
    assert d3.r_final == 3                                   # après T_cool : baisse autorisée


def test_stabilization_window_blocks_flapping(cfg):
    c = one_service(cfg, cooldown_s=0, window_s=180, window_on="candidat", hysteresis=0)
    g = Guard(c, "hybride")
    d = g.validate(Proposal(t=0, controller="mpc", replicas={"frontend": 5}), snap(0, 60, 3))[0]
    assert d.r_final == 5
    g.commit([d])
    d = g.validate(Proposal(t=15, controller="mpc", replicas={"frontend": 3}), snap(15, 60, 5))[0]
    assert d.r_final == 5                                    # proposition de baisse ignorée dans la fenêtre
    g.commit([d])
    d = g.validate(Proposal(t=200, controller="mpc", replicas={"frontend": 3}), snap(200, 60, 5))[0]
    assert d.r_final == 4                                    # fenêtre écoulée : baisse progressive


def test_floor_and_degraded(cfg):
    g = Guard(one_service(cfg), "hybride")
    d = g.validate(Proposal(t=0, controller="mpc", replicas={"frontend": 1}), snap(0, 400, 2))[0]
    assert d.rule == "PLANCHER" and d.r_final == d.r_hpa == 6   # ⌈400/60⌉ = 7 limité à 2 + 4
    d = Guard(one_service(cfg), "hybride").validate(None, snap(0, 400, 2))[0]
    assert d.rule == "DEGRADE" and d.r_final == d.r_hpa


def test_freeze_when_cpu_missing(cfg):
    d = Guard(one_service(cfg), "hybride").validate(None, snap(0, None, 3))[0]
    assert d.rule == "GEL" and d.r_final == 3 and d.mode == "SECURITE"


def test_validate_is_total(cfg):
    """Un instantané incohérent ne fait jamais lever d'exception."""
    g = Guard(one_service(cfg), "hybride")
    out = g.validate(None, MetricSnapshot(t=0, services={}))  # service absent
    assert len(out) == 1 and out[0].rule == "GEL"
