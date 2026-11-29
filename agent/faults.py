"""Injection de pannes (tests d'injection de pannes, ENF-05)."""
from __future__ import annotations


class FaultInjector:
    def __init__(self, faults: list[dict] | None = None):
        self.faults = list(faults or [])

    def active(self, kind: str, t: float) -> bool:
        return any(f["type"] == kind and f.get("start_s", 0) <= t < f.get("end_s", float("inf"))
                   for f in self.faults)
