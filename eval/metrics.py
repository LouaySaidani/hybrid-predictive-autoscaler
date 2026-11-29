"""Module M8 — indicateurs d'une exécution (EF-18).

Fichiers lus dans le répertoire d'une exécution (mêmes formats en simulation et
sur cluster réel) : run.json, requests.*, samples.*, decisions.*, events.*.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from agent.journal import read_table, write_table


def weighted_quantiles(values: np.ndarray, weights: np.ndarray, qs) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if len(values) == 0:
        return np.full(len(qs), np.nan)
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return np.full(len(qs), np.nan)
    cw /= cw[-1]
    return np.array([v[min(np.searchsorted(cw, q, side="left"), len(v) - 1)] for q in qs])


def slo_windows(ts, lat, err, w, start: float, end: float, window_s: int, slo: dict) -> pd.DataFrame:
    """Fenêtres d'une minute : p50/p95/p99, taux d'erreur, violation (définition section 2.3)."""
    ts, lat, err, w = map(np.asarray, (ts, lat, err, w))
    rows = []
    for a in np.arange(start, end - window_s + 1e-9, window_s):
        m = (ts >= a) & (ts < a + window_s)
        n = float(w[m].sum())
        if n <= 0:
            rows.append(dict(debut=a, p50_ms=np.nan, p95_ms=np.nan, p99_ms=np.nan, taux_erreur=0.0, violation=0,
                             n_requetes=0.0))
            continue
        p50, p95, p99 = weighted_quantiles(lat[m], w[m], (0.5, 0.95, 0.99))
        er = float(np.average(err[m], weights=w[m]))
        viol = int(p95 > slo["p95_ms"] or p99 > slo["p99_ms"] or er > slo["error_rate"])
        rows.append(dict(debut=a, p50_ms=p50, p95_ms=p95, p99_ms=p99, taux_erreur=er, violation=viol, n_requetes=n))
    return pd.DataFrame(rows)


def latency_trace(ts, lat, w, step_s: int, end: float) -> pd.DataFrame:
    """p95 par pas de contrôle (figures de réponse aux rafales)."""
    ts, lat, w = map(np.asarray, (ts, lat, w))
    rows = []
    for a in np.arange(0, end, step_s):
        m = (ts >= a) & (ts < a + step_s)
        p95 = weighted_quantiles(lat[m], w[m], (0.95,))[0] if m.any() else np.nan
        rows.append(dict(ts=a + step_s, p95_ms=p95, rps=float(w[m].sum()) / step_s))
    return pd.DataFrame(rows)


def inversions(series: np.ndarray) -> int:
    """Inversions de sens de la commande (hausse puis baisse ou l'inverse)."""
    d = np.diff(np.asarray(series, dtype=int))
    signs = np.sign(d[d != 0])
    return int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0


def summarize_run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    warm, end, dt = meta["warmup_s"], meta["total_s"], meta["dt_s"]
    services = meta["services"]
    req = read_table(run_dir / "requests")
    slo = read_table(run_dir / "slo_windows")
    smp = read_table(run_dir / "samples")
    dec = read_table(run_dir / "decisions")
    out = dict(run_id=meta["run_id"], label=meta.get("label", ""), scenario=meta["scenario"], arm=meta["arm"],
               seed=meta["seed"], status=meta["status"], alpha=meta.get("alpha"))
    hours = (end - warm) / 3600.0
    if len(req):
        m = req["ts"].to_numpy() >= warm
        p95, p99 = weighted_quantiles(req["lat_ms"].to_numpy()[m], req["w"].to_numpy()[m], (0.95, 0.99))
        out.update(p95_ms=float(p95), p99_ms=float(p99),
                   error_rate=float(np.average(req["err"].to_numpy()[m], weights=req["w"].to_numpy()[m])))
    if len(slo):
        out.update(violations=int(slo["violation"].sum()), windows=int(len(slo)),
                   violation_rate=float(slo["violation"].mean()))
    if len(smp):
        s = smp[(smp["ts"] > warm) & (smp["service"].isin(services))]
        req_m = meta["cpu_requests"]
        out["replica_hours"] = float(s["replicas_demandes"].sum() * dt / 3600.0)
        out["cpu_hours"] = float((s["replicas_demandes"] * s["service"].map(req_m)).sum() / 1000 * dt / 3600.0)
        inv = [inversions(g.sort_values("ts")["replicas_demandes"].to_numpy()) for _, g in s.groupby("service")]
        out["inversions_per_hour"] = float(np.mean(inv) / hours) if inv and hours > 0 else 0.0
    if len(dec):
        d = dec[dec["ts"] > warm]
        if meta["arm"] != "hpa" and len(d):
            out["decision_ms_p50"] = float(np.percentile(d["latence_ms"], 50))
            out["decision_ms_p99"] = float(np.percentile(d["latence_ms"], 99))
            out["invariant_violations"] = int((d["r_final"] < d["r_plancher"]).sum()) if meta["arm"] == "hybride" \
                else None
            for rule, n in d["regle"].value_counts().items():
                out[f"rule_{rule}"] = int(n)
    out["mode_changes"] = int(meta.get("mode_changes", 0))
    return out


def write_slo_tables(run_dir: Path, ts, lat, err, w, meta: dict, slo_cfg: dict) -> pd.DataFrame:
    """Écrit requests.*, slo_windows.* et latency_trace.* d'une exécution."""
    write_table(pd.DataFrame({"ts": ts, "lat_ms": lat, "err": np.asarray(err, dtype=bool), "w": w}),
                run_dir / "requests")
    slo = slo_windows(ts, lat, err, w, meta["warmup_s"], meta["total_s"], slo_cfg["window_s"], slo_cfg)
    write_table(slo, run_dir / "slo_windows")
    write_table(latency_trace(ts, lat, w, meta["dt_s"], meta["total_s"]), run_dir / "latency_trace")
    return slo
