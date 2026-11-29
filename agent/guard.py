"""Module M5 — garde-fou (section 4.3.5, algorithme 2).

« L'IA propose, le garde-fou dispose. » Le garde-fou est le seul module qui
transmet une décision à l'actuateur. Il ne peut qu'augmenter une proposition
(jamais sous le plancher réactif = HPA fantôme) ou en freiner la baisse
(refroidissement, hystérésis, fenêtre de stabilisation, variation maximale).

Invariant garanti (ENF-04) : en mode hybride, r_final >= r_HPA à chaque pas.
``validate`` est une fonction totale : elle produit toujours une décision.
"""
from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field

from agent.contracts import Decision, MetricSnapshot, Proposal

log = logging.getLogger("agent.guard")


def hpa_scale_up_limit(r_cur: int, pods: int = 4) -> int:
    """Politique de hausse par défaut du HPA : max(4 pods, 100 %) par période."""
    return r_cur + max(pods, r_cur)


def hpa_recommendation(cpu_m: float | None, r_cur: int, cpu_request_m: float, target: float, tolerance: float,
                       r_min: int, r_max: int, rate_limit: bool = True) -> int:
    """Règle du HPA Kubernetes : r* = ⌈U / (ρ c)⌉ avec tolérance de 10 %."""
    if cpu_m is None:
        return max(min(r_cur, r_max), r_min)
    if r_cur > 0 and abs(cpu_m / (r_cur * target * cpu_request_m) - 1.0) <= tolerance:
        rec = r_cur
    else:
        rec = math.ceil(cpu_m / (target * cpu_request_m) - 1e-9)
    if rate_limit:
        rec = min(rec, hpa_scale_up_limit(max(r_cur, 1)))
    return int(min(max(rec, r_min), r_max))


@dataclass
class ServiceState:
    last_change_t: float = -math.inf
    last_down_t: float = -math.inf
    last_up_t: float = -math.inf
    hpa_hist: deque = field(default_factory=deque)       # (t, r_hpa)
    cand_hist: deque = field(default_factory=deque)      # (t, max(r_prop, r_hpa))


@dataclass
class RuleContext:
    t: float
    service: str
    r_cur: int
    r_prop: int | None
    r_hpa: int
    hpa_window_max: int
    state: ServiceState
    r_min: int
    r_max: int


class GuardRule(ABC):
    name = "regle"

    @abstractmethod
    def apply(self, r: int, rule: str, ctx: RuleContext) -> tuple[int, str]:
        ...


class HPAFloor(GuardRule):
    """r = max(r_prop, r_HPA) ; proposition absente -> plancher seul (DEGRADE)."""
    name = "HPAFloor"

    def apply(self, r, rule, ctx):
        if ctx.r_prop is None:
            return ctx.r_hpa, "DEGRADE"
        if ctx.r_hpa > ctx.r_prop:
            return ctx.r_hpa, "PLANCHER"
        return ctx.r_prop, "IA"


class Cooldown(GuardRule):
    """Aucune baisse pendant T_cool après la dernière baisse (« down », livrable),
    la dernière hausse (« up ») ou toute modification (« any »)."""
    name = "Cooldown"

    def __init__(self, cooldown_s: float, after: str = "any"):
        self.cooldown_s, self.after = cooldown_s, after

    def apply(self, r, rule, ctx):
        ref = {"any": ctx.state.last_change_t, "down": ctx.state.last_down_t,
               "up": ctx.state.last_up_t}[self.after]
        if r < ctx.r_cur and ctx.t - ref < self.cooldown_s:
            return ctx.r_cur, "REFROID"
        return r, rule


class Hysteresis(GuardRule):
    """Bande morte : pas de baisse pour un écart inférieur à h."""
    name = "Hysteresis"

    def __init__(self, band: int):
        self.band = band

    def apply(self, r, rule, ctx):
        if r < ctx.r_cur and ctx.r_cur - r < self.band:
            return ctx.r_cur, "HYSTERESIS"
        return r, rule


class StabilizationWindow(GuardRule):
    """À la baisse, ne pas descendre sous le max, sur la fenêtre W, des planchers HPA
    (« hpa », livrable) ou des candidats max(r_prop, r_HPA) (« candidat »,
    comme la fenêtre de stabilisation du HPA : supprime les oscillations)."""
    name = "StabilizationWindow"

    def apply(self, r, rule, ctx):
        if r < ctx.r_cur:
            target = max(r, ctx.hpa_window_max)
            if target >= ctx.r_cur and rule in ("IA", "PLANCHER"):
                rule = "HYSTERESIS"                           # baisse refusée par la fenêtre
            return target, rule
        return r, rule


class RateLimit(GuardRule):
    """Hausse rapide, baisse lente : r ∈ [r_cur - Δmax, r_cur + Δ↑max]."""
    name = "RateLimit"

    def __init__(self, dmax_down: int, dmax_up: int):
        self.dmax_down, self.dmax_up = dmax_down, dmax_up

    def apply(self, r, rule, ctx):
        hi = max(ctx.r_cur + max(self.dmax_up, ctx.r_cur), ctx.r_hpa)   # jamais sous le plancher
        lo = ctx.r_cur - self.dmax_down
        return int(min(max(r, lo), hi)), rule


class Guard:
    def __init__(self, cfg: dict, arm: str = "hybride"):
        g = cfg["guard"]
        self.arm = arm
        self.target, self.tolerance = g["target_util"], g["tolerance"]
        self.window_s = g["window_s"]
        self.window_on = g.get("window_on", "candidat")
        self.services = {s["name"]: s for s in cfg["services"] if s.get("controlled", True)}
        self.rules: list[GuardRule] = [
            HPAFloor(),
            Cooldown(g["cooldown_s"], g.get("cooldown_after", "any")),
            Hysteresis(g["hysteresis"]),
            StabilizationWindow(),
            RateLimit(g["dmax_down"], g["dmax_up"]),
        ]
        self.state = {name: ServiceState() for name in self.services}

    # ------------------------------------------------------------------
    def phantom_hpa(self, name: str, snap: MetricSnapshot) -> int:
        spec, sm = self.services[name], snap.services[name]
        return hpa_recommendation(sm.cpu_m, sm.replicas_desired, sm.cpu_request_m,
                                  spec.get("target_util", self.target), self.tolerance, spec["r_min"], spec["r_max"])

    def _window_max(self, hist: deque, t: float, value: int) -> int:
        hist.append((t, value))
        while hist and hist[0][0] < t - self.window_s:
            hist.popleft()
        return max(v for _, v in hist)

    def _decide(self, name: str, proposal: Proposal | None, snap: MetricSnapshot, mode: str,
                latency_ms: float) -> Decision:
        spec, sm, st = self.services[name], snap.services[name], self.state[name]
        r_cur = sm.replicas_desired
        r_prop = proposal.replicas.get(name) if proposal is not None else None
        t_fc = proposal.t if proposal is not None else None
        if sm.cpu_m is None:                                   # métriques CPU indisponibles : gel
            return Decision(t=snap.t, service=name, r_current=r_cur, r_proposed=r_prop, r_hpa=r_cur,
                            r_final=r_cur, rule="GEL", mode="SECURITE", latency_ms=latency_ms, t_forecast=t_fc)
        r_hpa = self.phantom_hpa(name, snap)
        wmax = self._window_max(st.hpa_hist, snap.t, r_hpa)
        cand = r_hpa if r_prop is None else max(r_prop, r_hpa)
        wcand = self._window_max(st.cand_hist, snap.t, cand)
        if self.window_on == "candidat":
            wmax = wcand
        if self.arm == "ia":                                   # IA seule : bornes seules
            r = r_prop if r_prop is not None else r_cur
            rule = "IA" if r_prop is not None else "DEGRADE"
        else:
            ctx = RuleContext(snap.t, name, r_cur, r_prop, r_hpa, wmax, st, spec["r_min"], spec["r_max"])
            r, rule = r_cur, "IA"
            for gr in self.rules:
                r, rule = gr.apply(r, rule, ctx)
        r_final = int(min(max(r, spec["r_min"]), spec["r_max"]))
        need = math.ceil(sm.cpu_m / (spec.get("target_util", self.target) * sm.cpu_request_m) - 1e-9)
        if r_final == spec["r_max"] and need > spec["r_max"]:   # saturation : r_max atteint
            rule = "LIMITE"
        return Decision(t=snap.t, service=name, r_current=r_cur, r_proposed=r_prop, r_hpa=r_hpa,
                        r_final=r_final, rule=rule, mode=mode, latency_ms=latency_ms, t_forecast=t_fc)

    def validate(self, proposal: Proposal | None, snap: MetricSnapshot, mode: str = "NOMINAL",
                 latency_ms: float = 0.0) -> list[Decision]:
        out = []
        for name in self.services:
            try:
                d = self._decide(name, proposal, snap, mode, latency_ms)
            except Exception:  # noqa: BLE001 - fonction totale : aucune erreur ne sort
                log.exception("garde-fou : erreur inattendue pour %s, gel", name)
                r_cur = snap.services[name].replicas_desired if name in snap.services else 1
                d = Decision(t=snap.t, service=name, r_current=r_cur, r_hpa=r_cur, r_final=max(r_cur, 1),
                             rule="GEL", mode="SECURITE", latency_ms=latency_ms)
            out.append(d)
        return out

    def commit(self, decisions: list[Decision]) -> None:
        """Met à jour l'état (refroidissement) après application des décisions."""
        for d in decisions:
            st = self.state.get(d.service)
            if st is None or d.r_final == d.r_current:
                continue
            st.last_change_t = d.t
            if d.r_final < d.r_current:
                st.last_down_t = d.t
            else:
                st.last_up_t = d.t
