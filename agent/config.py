"""Chargement, fusion et validation de la configuration (module M7).

Un fichier de configuration peut hériter d'un autre avec la clé ``extends``.
Les surcharges en ligne de commande s'écrivent ``--set controller.alpha=0.9``.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
MODELS_DIR = ROOT / "models"
RUNS_DIR = ROOT / "runs"

ARMS = ("hpa", "ia", "hybride")


class ConfigError(ValueError):
    """Configuration invalide (détectée au chargement)."""


def deep_merge(base: dict, override: dict | None) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    return ROOT / p


def _read_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = data.pop("extends", None)
    if parent:
        data = deep_merge(_read_yaml(path.parent / parent), data)
    return data


def parse_override(expr: str) -> dict:
    """``"a.b.c=1"`` -> ``{"a": {"b": {"c": 1}}}`` (valeur interprétée en YAML)."""
    if "=" not in expr:
        raise ConfigError(f"surcharge invalide (attendu clé=valeur) : {expr}")
    key, raw = expr.split("=", 1)
    value = yaml.safe_load(raw)
    out: dict[str, Any] = {}
    cur = out
    parts = key.strip().split(".")
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value
    return out


def set_dotted(cfg: dict, dotted: str, value: Any) -> dict:
    return deep_merge(cfg, parse_override(f"{dotted}={json.dumps(value)}"))


def load_config(path: str | Path = "configs/base.yaml", overrides: list[str] | dict | None = None) -> dict:
    cfg = _read_yaml(resolve_path(path))
    if isinstance(overrides, dict):
        cfg = deep_merge(cfg, overrides)
    else:
        for expr in overrides or []:
            cfg = deep_merge(cfg, parse_override(expr))
    cfg = apply_capacity_file(cfg)
    validate_config(cfg)
    return cfg


def mesh_of(cfg: dict) -> str:
    """Service mesh du cluster réel (``linkerd`` ou ``none``) ; toujours ``none`` en simulation."""
    if cfg.get("backend") != "k8s":
        return "none"
    return str(cfg.get("k8s", {}).get("mesh", "none") or "none")


def capacity_path(cfg: dict) -> Path | None:
    """Chemin du modèle de capacité : ``{backend}`` et ``{mesh}`` (``_mesh`` avec Linkerd) sont substitués."""
    pattern = cfg.get("capacity_file")
    if not pattern:
        return None
    suffix = "_mesh" if mesh_of(cfg) != "none" else ""
    return resolve_path(pattern.format(backend=cfg.get("backend", "sim"), mesh=suffix))


def apply_capacity_file(cfg: dict) -> dict:
    """Fusionne le modèle de capacité estimé par profilage, s'il existe."""
    path = capacity_path(cfg)
    if path is None:
        return cfg
    if not path.exists():
        return cfg
    est = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    by_name = {s["name"]: s for s in est.get("services", [])}
    cfg = copy.deepcopy(cfg)
    for svc in cfg.get("services", []):
        if svc["name"] in by_name:
            for key in ("a", "b", "start_delay_s"):
                if key in by_name[svc["name"]]:
                    svc[key] = by_name[svc["name"]][key]
    return cfg


def validate_config(cfg: dict) -> None:
    err: list[str] = []
    ctl = cfg.get("control", {})
    if ctl.get("dt_s", 0) <= 0:
        err.append("control.dt_s doit être > 0")
    fc = cfg.get("forecast", {})
    qs = fc.get("quantiles", [])
    if not qs or any(not 0 < q < 1 for q in qs) or any(b <= a for a, b in zip(qs, qs[1:])):
        err.append("forecast.quantiles : niveaux dans ]0,1[ strictement croissants")
    if fc.get("horizon", 0) < 1:
        err.append("forecast.horizon doit être >= 1")
    if fc.get("model") not in ("naive", "gbm", "lstm"):
        err.append("forecast.model ∈ {naive, gbm, lstm}")
    c = cfg.get("controller", {})
    if not 0 < c.get("alpha", 0) < 1:
        err.append("controller.alpha doit être dans ]0,1[")
    if c.get("type") not in ("mpc", "rl"):
        err.append("controller.type ∈ {mpc, rl}")
    g = cfg.get("guard", {})
    if not 0 < g.get("target_util", 0) <= 1:
        err.append("guard.target_util doit être dans ]0,1]")
    if g.get("dmax_down", 1) < 1 or g.get("dmax_up", 1) < 1:
        err.append("guard.dmax_down et guard.dmax_up doivent être >= 1")
    if g.get("window_on", "candidat") not in ("candidat", "hpa"):
        err.append("guard.window_on ∈ {candidat, hpa}")
    if g.get("cooldown_after", "down") not in ("any", "down", "up"):
        err.append("guard.cooldown_after ∈ {any, down, up}")
    names = set()
    for s in cfg.get("services", []):
        n = s.get("name")
        if not n:
            err.append("service sans nom")
            continue
        if n in names:
            err.append(f"service en double : {n}")
        names.add(n)
        if not 1 <= s.get("r_min", 1) <= s.get("r_max", 1):
            err.append(f"{n} : contrainte 1 <= r_min <= r_max violée")
        if s.get("cpu_request_m", 0) <= 0:
            err.append(f"{n} : cpu_request_m doit être > 0")
    if not names:
        err.append("aucun service déclaré")
    if cfg.get("backend") not in ("sim", "k8s"):
        err.append("backend ∈ {sim, k8s}")
    if cfg.get("k8s", {}).get("mesh", "none") not in ("linkerd", "none"):
        err.append("k8s.mesh ∈ {linkerd, none}")
    for f in cfg.get("faults", []) or []:
        if f.get("type") not in ("prometheus_down", "metrics_server_down", "forecaster_error",
                                 "forecaster_slow", "controller_error"):
            err.append(f"panne inconnue : {f}")
    if err:
        raise ConfigError("Configuration invalide :\n  - " + "\n  - ".join(err))


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:10]


def services_of(cfg: dict) -> list[dict]:
    return [s for s in cfg["services"] if s.get("controlled", True)]


def git_version() -> str:
    import subprocess

    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, timeout=5)
        return out.stdout.strip() or "inconnu"
    except Exception:  # noqa: BLE001 - git absent : non bloquant
        return "inconnu"
