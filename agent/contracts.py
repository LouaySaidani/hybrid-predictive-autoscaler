"""Contrats d'échange entre modules (interfaces I1 à I4 du livrable 1).

Objets immuables validés par pydantic v2 :
  I1  MetricSnapshot  M2 Collecteur   -> M3, M5
  I2  Forecast        M3 Prévision    -> M4   (contrat figé, version 1.0)
  I3  Proposal        M4 Contrôleur   -> M5
  I4  Decision        M5 Garde-fou    -> M6, journal
"""
from __future__ import annotations

import math
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0"
RULES = ("IA", "PLANCHER", "REFROID", "HYSTERESIS", "LIMITE", "DEGRADE", "GEL")
MODES = ("NOMINAL", "DEGRADE", "SECURITE", "HPA")
Rule = Literal["IA", "PLANCHER", "REFROID", "HYSTERESIS", "LIMITE", "DEGRADE", "GEL"]
Mode = Literal["NOMINAL", "DEGRADE", "SECURITE", "HPA"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------- I1
class ServiceMetrics(_Frozen):
    name: str
    cpu_m: Optional[float] = None          # CPU consommé total (millicœurs), None si indisponible
    cpu_request_m: float = Field(gt=0)
    replicas_ready: int = Field(ge=0)
    replicas_desired: int = Field(ge=0)


class MetricSnapshot(_Frozen):
    t: float                                # secondes depuis le début de l'expérience
    step_s: int = 15
    load_rps: Optional[float] = None        # charge entrante au frontend (dernier pas)
    load_history: list[float] = Field(default_factory=list)  # historique au pas step_s, du plus ancien au plus récent
    p95_ms: Optional[float] = None
    p99_ms: Optional[float] = None
    error_rate: Optional[float] = None
    services: dict[str, ServiceMetrics]
    stale: bool = False
    source: str = "prometheus"

    @property
    def cpu_available(self) -> bool:
        return all(s.cpu_m is not None for s in self.services.values())


# --------------------------------------------------------------------------- I2
class Forecast(_Frozen):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    target: str = "frontend_rps"
    t_origin: float
    step_s: int = Field(gt=0)
    horizon_steps: int = Field(gt=0)
    quantiles: list[float]
    values: list[list[float]]               # values[k][j] = quantile j au pas k+1
    calibrated: bool
    coverage_last_24h: dict[str, float] = Field(default_factory=dict)
    model_id: str
    latency_ms: float = 0.0

    @field_validator("quantiles")
    @classmethod
    def _check_quantiles(cls, v: list[float]) -> list[float]:
        if not v:
            raise ValueError("au moins un quantile")
        if any(not 0.0 < q < 1.0 for q in v):
            raise ValueError("quantiles dans ]0,1[")
        if any(b <= a for a, b in zip(v, v[1:])):
            raise ValueError("quantiles strictement croissants")
        return v

    @model_validator(mode="after")
    def _check_values(self) -> "Forecast":
        if len(self.values) != self.horizon_steps:
            raise ValueError("nombre de lignes != horizon_steps")
        for row in self.values:
            if len(row) != len(self.quantiles):
                raise ValueError("chaque ligne doit contenir une valeur par quantile")
            if any((not math.isfinite(x)) or x < 0 for x in row):
                raise ValueError("valeurs finies et >= 0 exigées")
            if any(b < a - 1e-9 for a, b in zip(row, row[1:])):
                raise ValueError("valeurs croissantes sur chaque ligne exigées")
        return self

    def quantile(self, q: float) -> np.ndarray:
        """Trajectoire du quantile q sur l'horizon (interpolée si q n'est pas fourni)."""
        vals = np.asarray(self.values, dtype=float)
        qs = np.asarray(self.quantiles)
        if q in self.quantiles:
            return vals[:, self.quantiles.index(q)]
        return np.array([np.interp(q, qs, row) for row in vals])

    def is_stale(self, now: float, max_age_steps: int = 2) -> bool:
        return now - self.t_origin > max_age_steps * self.step_s


# --------------------------------------------------------------------------- I3
class Proposal(_Frozen):
    t: float
    controller: Literal["mpc", "rl"]
    alpha: Optional[float] = None
    replicas: dict[str, int]
    plan: dict[str, list[int]] = Field(default_factory=dict)
    cost: float = 0.0
    latency_ms: float = 0.0

    @field_validator("replicas")
    @classmethod
    def _positive(cls, v: dict[str, int]) -> dict[str, int]:
        if any(r < 0 for r in v.values()):
            raise ValueError("nombre de réplicas négatif")
        return v


# --------------------------------------------------------------------------- I4
class Decision(_Frozen):
    t: float
    service: str
    r_current: int = Field(ge=0)
    r_proposed: Optional[int] = None
    r_hpa: int = Field(ge=0)
    r_final: int = Field(ge=0)
    rule: Rule
    mode: Mode
    latency_ms: float = 0.0
    t_forecast: Optional[float] = None


def export_schemas(out_dir) -> list[str]:
    """Écrit les schémas JSON des contrats (validation de contrat, ENF-12)."""
    import json
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for model in (MetricSnapshot, Forecast, Proposal, Decision):
        path = out / f"{model.__name__}.schema.json"
        path.write_text(json.dumps(model.model_json_schema(), indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(str(path))
    return written
