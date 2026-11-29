"""Module M9 (optionnel) — analyste LLM en lecture seule (EF-20).

Le LLM local (Ollama) ne reçoit qu'un extrait de métriques autour d'une
violation de SLO ; il n'a ni jeton Kubernetes ni outil d'action, et sa sortie
est stockée comme texte, jamais exécutée. Chaque métrique citée doit exister
dans l'extrait (vérification automatique) ; sinon l'explication est marquée
``verifiee = 0``. Sans LLM disponible, une explication à base de règles est produite.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from agent.journal import read_table

CITE = re.compile(r"\[([a-zA-Z_]+(?::[a-zA-Z0-9_-]+)?)\]")


def build_excerpt(run_dir: Path, debut: float, margin_s: int = 120) -> dict:
    meta = json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))
    smp = read_table(Path(run_dir) / "samples")
    dec = read_table(Path(run_dir) / "decisions")
    slo = read_table(Path(run_dir) / "slo_windows")
    win = meta.get("dt_s", 15)
    a, b = debut - margin_s, debut + 60
    s = smp[(smp.ts >= a) & (smp.ts <= b)]
    before = smp[(smp.ts >= a - 300) & (smp.ts < a)]
    ex: dict = {"fenetre": [debut, debut + 60], "metriques": {}}
    m = ex["metriques"]
    lam = s.groupby("ts")["debit_rps"].first()
    lam_before = before.groupby("ts")["debit_rps"].first()
    m["debit_rps"] = round(float(lam.mean()), 1) if len(lam) else None
    m["debit_rps_avant"] = round(float(lam_before.mean()), 1) if len(lam_before) else None
    row = slo[slo.debut == debut]
    if len(row):
        m["p95_ms"] = round(float(row.p95_ms.iloc[0]), 1)
        m["p99_ms"] = round(float(row.p99_ms.iloc[0]), 1)
        m["taux_erreur"] = round(float(row.taux_erreur.iloc[0]), 4)
    req = meta["cpu_requests"]
    for name, g in s.groupby("service"):
        util = (g.cpu_m / (g.replicas_prets.clip(lower=1) * req.get(name, 100))).max()
        m[f"util:{name}"] = round(float(util), 2)
        m[f"replicas_prets:{name}"] = int(g.replicas_prets.min())
        m[f"replicas_demandes:{name}"] = int(g.replicas_demandes.max())
    d = dec[(dec.ts >= a) & (dec.ts <= b)]
    if len(d):
        m["regles"] = {k: int(v) for k, v in d.regle.value_counts().items()}
    ex["slo"] = {"p95_ms": meta.get("slo_p95"), "pas_s": win}
    return ex


PROMPT = """Tu es un analyste SRE. Explique en 3 à 5 phrases, en français, la cause probable de la
violation de SLO décrite ci-dessous (service en goulot, rafale de charge, réplicas encore en démarrage,
plafond r_max atteint, décision du garde-fou...). Cite chaque métrique utilisée entre crochets avec
exactement son nom, par exemple [debit_rps] ou [util:frontend]. N'invente aucune métrique ni valeur.

Extrait (JSON) :
{excerpt}
"""


def verify(text: str, excerpt: dict) -> tuple[list[str], bool]:
    cited = sorted(set(CITE.findall(text)))
    keys = set(excerpt["metriques"])
    return cited, bool(cited) and all(c in keys for c in cited)


def rule_based(excerpt: dict) -> str:
    m = excerpt["metriques"]
    parts = []
    lam, lam0 = m.get("debit_rps"), m.get("debit_rps_avant")
    if lam and lam0 and lam > 1.5 * lam0:
        parts.append(f"La charge passe de {lam0} à {lam} req/s ([debit_rps_avant] -> [debit_rps]) : rafale.")
    utils = {k.split(":", 1)[1]: v for k, v in m.items() if k.startswith("util:")}
    if utils:
        hot = max(utils, key=utils.get)
        parts.append(f"Le service le plus chargé est {hot} (utilisation {utils[hot]:.0%}, [util:{hot}]).")
        ready, desired = m.get(f"replicas_prets:{hot}"), m.get(f"replicas_demandes:{hot}")
        if ready is not None and desired is not None and ready < desired:
            parts.append(f"{desired - ready} réplica(s) de {hot} étaient encore en démarrage "
                         f"([replicas_prets:{hot}] < [replicas_demandes:{hot}]).")
    if m.get("regles", {}).get("LIMITE"):
        parts.append("Le plafond r_max a été atteint (règle LIMITE) : violation non imputable au contrôleur.")
    if not parts:
        parts.append(f"Latence élevée ([p95_ms] = {m.get('p95_ms')} ms) sans cause unique identifiée.")
    return " ".join(parts)


def call_ollama(url: str, model: str, prompt: str, timeout: float) -> str:
    import requests

    r = requests.post(f"{url.rstrip('/')}/api/generate", json={"model": model, "prompt": prompt, "stream": False,
                                                                 "options": {"temperature": 0.2}}, timeout=timeout)
    r.raise_for_status()
    return r.json()["response"].strip()


def explain_run(run_dir: str | Path, cfg: dict, max_windows: int = 5, use_llm: bool = True) -> list[dict]:
    run_dir = Path(run_dir)
    slo = read_table(run_dir / "slo_windows")
    viol = slo[slo.violation == 1].head(max_windows)
    out = []
    for debut in viol.debut:
        ex = build_excerpt(run_dir, float(debut))
        text, model = None, "regles"
        if use_llm:
            try:
                text = call_ollama(cfg["llm"]["url"], cfg["llm"]["model"],
                                   PROMPT.format(excerpt=json.dumps(ex, ensure_ascii=False, indent=1)),
                                   cfg["llm"]["timeout_s"])
                model = cfg["llm"]["model"]
            except Exception as exc:  # noqa: BLE001 - LLM absent : repli sur les règles
                print(f"  LLM indisponible ({exc}) : explication à base de règles")
        if text is None:
            text = rule_based(ex)
        cited, ok = verify(text, ex)
        out.append(dict(debut=float(debut), texte=text, modele_llm=model, metriques_citees=cited, verifiee=ok))
    (run_dir / "explanations.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def verified_rate(expl: list[dict]) -> float:
    return float(np.mean([e["verifiee"] for e in expl])) if expl else float("nan")


__all__ = ["explain_run", "build_excerpt", "verify", "rule_based", "verified_rate", "pd"]
