"""Module M7 — boucle de contrôle temporisée et diagramme d'états de l'agent.

Un cycle (toutes les Δt = 15 s, diagramme de séquence du livrable) :
  1. collecteur.snapshot(t)
  2. [délai 500 ms] prévision.predict -> contrôleur.propose ; sinon proposition = ⊥
  3. garde-fou.validate -> décisions
  4. actuateur.apply si r_final != r_courant
  5. journalisation

Modes : NOMINAL --(échec/hors délai)--> DEGRADE --(3 cycles OK)--> NOMINAL
        DEGRADE --(métriques CPU indisponibles)--> SECURITE --(métriques rétablies)--> NOMINAL
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

from agent.actuator import Actuator
from agent.collector import Collector
from agent.contracts import Decision, Forecast, Proposal
from agent.controllers.base import Controller
from agent.faults import FaultInjector
from agent.forecast.base import Forecaster
from agent.guard import Guard
from agent.journal import Journal
from agent.telemetry import Telemetry

log = logging.getLogger("agent.loop")
RECOVERY_STEPS = 3


class ControlLoop:
    def __init__(self, cfg: dict, arm: str, collector: Collector, actuator: Actuator, guard: Guard,
                 forecaster: Forecaster | None = None, controller: Controller | None = None,
                 faults: FaultInjector | None = None, telemetry: Telemetry | None = None,
                 journal: Journal | None = None, enforce_timeout: bool = True):
        self.cfg, self.arm = cfg, arm
        self.collector, self.actuator, self.guard = collector, actuator, guard
        self.forecaster, self.controller = forecaster, controller
        self.faults = faults or FaultInjector()
        self.telemetry = telemetry or Telemetry(enabled=False)
        self.journal = journal or Journal()
        self.timeout_s = cfg["control"]["decision_timeout_ms"] / 1000.0
        self.enforce_timeout = enforce_timeout          # True sur cluster réel (temps réel), False en simulation
        self.mode = "NOMINAL"
        self.ok_streak = RECOVERY_STEPS
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ia") if enforce_timeout else None
        self._busy = None
        self.timings: dict[str, float] = {}

    # ------------------------------------------------------------------ IA
    def _ai(self, snap, t) -> tuple[Forecast, Proposal]:
        t0 = time.perf_counter()
        if self.faults.active("forecaster_error", t):
            raise RuntimeError("panne injectée : prévisionniste")
        fc = self.forecaster.predict(snap)
        if fc.is_stale(snap.t):
            raise RuntimeError("prévision périmée")
        t1 = time.perf_counter()
        if self.faults.active("controller_error", t):
            raise RuntimeError("panne injectée : contrôleur")
        prop = self.controller.propose(snap, fc)
        if self.enforce_timeout and self.faults.active("forecaster_slow", t):
            time.sleep(self.timeout_s * 1.5)
        self.timings["predict"] = t1 - t0
        self.timings["propose"] = time.perf_counter() - t1
        return fc, prop

    def _run_ai(self, snap, t) -> tuple[Forecast | None, Proposal | None]:
        if self.forecaster is None or self.controller is None:
            return None, None
        try:
            if not self.enforce_timeout:
                # simulateur : temps virtuel, résultat déterministe ; le dépassement de délai
                # n'est provoqué que par la panne injectée « forecaster_slow »
                if self.faults.active("forecaster_slow", t):
                    raise FutureTimeout()
                return self._ai(snap, t)
            if self._busy is not None and not self._busy.done():
                raise FutureTimeout()                        # calcul précédent toujours en cours
            self._busy = self._pool.submit(self._ai, snap, t)
            return self._busy.result(timeout=self.timeout_s)
        except FutureTimeout:
            self.journal.log_event(t, "HORS_DELAI", f"prévision/contrôle > {self.timeout_s * 1000:.0f} ms")
        except Exception as exc:  # noqa: BLE001 - toute erreur -> proposition vide
            self.journal.log_event(t, "ECHEC_IA", str(exc))
        return None, None

    # --------------------------------------------------------------- cycle
    def _transition(self, new_mode: str, t: float) -> None:
        if new_mode != self.mode:
            self.journal.log_event(t, "MODE", f"{self.mode} -> {new_mode}")
            log.info("t=%.0f mode %s -> %s", t, self.mode, new_mode)
            self.mode = new_mode

    def step(self, t: float) -> list[Decision]:
        self.timings = {}
        t_start = time.perf_counter()
        try:
            snap = self.collector.snapshot(t)
        except Exception as exc:  # noqa: BLE001
            self.journal.log_event(t, "ECHEC_COLLECTE", str(exc))
            self._transition("SECURITE", t)
            self.journal.log_step(None, None, [])
            return []
        self.timings["collect"] = time.perf_counter() - t_start
        t_dec = time.perf_counter()

        if self.arm == "hpa":                                 # le vrai HPA décide ; on journalise le fantôme
            decisions = []
            for d in self.guard.validate(None, snap, "HPA"):
                hist = self.guard.state[d.service].hpa_hist
                wmax = max((v for _, v in hist), default=d.r_hpa)
                stab = d.r_hpa if d.r_hpa >= d.r_current else min(d.r_current, wmax)   # stabilisation HPA
                decisions.append(Decision(t=t, service=d.service, r_current=d.r_current, r_hpa=stab,
                                          r_final=d.r_current, rule="GEL" if d.rule == "GEL" else "PLANCHER",
                                          mode="HPA"))
            self.journal.log_step(snap, None, decisions)
            return decisions

        fc, prop = (None, None)
        if snap.cpu_available or self.arm == "ia":
            fc, prop = self._run_ai(snap, t)
        if not snap.cpu_available:
            self._transition("SECURITE", t)
            self.ok_streak = 0
        elif prop is None:
            self._transition("DEGRADE", t)
            self.ok_streak = 0
        else:
            self.ok_streak += 1
            if self.mode == "SECURITE" or (self.mode == "DEGRADE" and self.ok_streak >= RECOVERY_STEPS):
                self._transition("NOMINAL", t)
        use = prop if self.mode == "NOMINAL" else None
        if self.arm == "ia":
            use = prop
        t_val = time.perf_counter()
        latency_ms = (t_val - t_dec) * 1000
        decisions = self.guard.validate(use, snap, self.mode, latency_ms)
        self.timings["validate"] = time.perf_counter() - t_val
        t_app = time.perf_counter()
        applied = []
        for d in decisions:
            if d.r_final != d.r_current and self.actuator.apply(d):
                applied.append(d)
            elif d.r_final == d.r_current:
                applied.append(d)
        self.guard.commit(applied)
        self.timings["apply"] = time.perf_counter() - t_app
        self.timings["total"] = time.perf_counter() - t_start
        self.telemetry.observe_step(self.timings)
        self.telemetry.observe_decisions(decisions, self.mode)
        self.journal.log_step(snap, fc, decisions)
        return decisions

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
