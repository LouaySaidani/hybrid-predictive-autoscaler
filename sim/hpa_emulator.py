"""Émulateur du HPA Kubernetes (bras « classique » dans le simulateur).

Comportement par défaut de autoscaling/v2 :
  * boucle toutes les 15 s, r* = ⌈U / (ρ c)⌉ avec tolérance de 10 % ;
  * hausse limitée à max(4 pods, 100 %) par période ;
  * baisse stabilisée : max des recommandations sur 300 s.
"""
from __future__ import annotations

from collections import deque

from agent.guard import hpa_recommendation
from sim.cluster import SimCluster


class HPAEmulator:
    def __init__(self, cfg: dict, cluster: SimCluster):
        h = cfg["hpa"]
        self.cluster = cluster
        self.period = int(h["period_s"])
        self.target, self.tol = h["target_util"], h["tolerance"]
        self.window = int(h["downscale_window_s"])
        self.cpu_window = int(cfg["control"]["cpu_window_s"])
        self.controlled = {s["name"] for s in cfg["services"] if s.get("controlled", True)}
        self.recs = {n: deque() for n in self.controlled}

    def __call__(self, t: int) -> None:
        if t % self.period:
            return
        for svc in self.cluster.services:
            if svc.name not in self.controlled:
                continue
            u = self.cluster.cpu_avg(svc.name, self.cpu_window)
            rec = hpa_recommendation(u, svc.desired, svc.c, self.target, self.tol, svc.r_min, svc.r_max)
            hist = self.recs[svc.name]
            hist.append((t, rec))
            while hist and hist[0][0] < t - self.window:
                hist.popleft()
            final = rec if rec >= svc.desired else min(svc.desired, max(v for _, v in hist))
            if final != svc.desired:
                self.cluster.set_replicas(svc.name, final)
