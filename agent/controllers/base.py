"""Interface commune des contrôleurs (M4) : ``propose(snapshot, forecast) -> Proposal``."""
from __future__ import annotations

from abc import ABC, abstractmethod

from agent.contracts import Forecast, MetricSnapshot, Proposal


class Controller(ABC):
    name = "base"

    @abstractmethod
    def propose(self, snap: MetricSnapshot, fc: Forecast) -> Proposal:
        """Nombre de réplicas proposé pour chaque service piloté."""
