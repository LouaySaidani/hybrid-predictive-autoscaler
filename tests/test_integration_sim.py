"""Intégration (simulateur) : boucle complète pour les trois bras, invariant dans
le journal, modes DÉGRADÉ / SÉCURITÉ sous pannes injectées, conformité du HPA
fantôme, consolidation SQLite, explications M9."""
import json
import sqlite3

import numpy as np
import pytest

from agent.config import deep_merge
from agent.journal import consolidate, read_table
from agent.orchestrator import run_sim_experiment


@pytest.fixture(scope="module")
def runs(fast_cfg, tmp_path_factory):
    root = tmp_path_factory.mktemp("campagne")
    out = {}
    for arm in ("hpa", "ia", "hybride"):
        out[arm] = run_sim_experiment(fast_cfg, "S3", arm, 1, root / f"t__S3__{arm}__s1", "test")
    return root, out


def test_three_arms_complete(runs):
    _, out = runs
    for arm, s in out.items():
        assert s["status"] == "TERMINE"
        assert s["windows"] > 0 and s["replica_hours"] > 0


def test_invariant_in_journal(runs):
    root, out = runs
    assert out["hybride"]["invariant_violations"] == 0
    dec = read_table(root / "t__S3__hybride__s1" / "decisions")
    assert (dec.r_final >= dec.r_plancher).all()


def test_sqlite_consolidation(runs):
    root, _ = runs
    db = consolidate(root)
    con = sqlite3.connect(db)
    n_exp = con.execute("SELECT COUNT(*) FROM experience").fetchone()[0]
    n_dec = con.execute("SELECT COUNT(*) FROM decision").fetchone()[0]
    rules = {r[0] for r in con.execute("SELECT DISTINCT regle FROM decision")}
    con.close()
    assert n_exp == 3 and n_dec > 0 and rules <= {"IA", "PLANCHER", "REFROID", "HYSTERESIS", "LIMITE",
                                                  "DEGRADE", "GEL"}


def test_degraded_mode_on_forecaster_failure(fast_cfg, tmp_path):
    cfg = deep_merge(fast_cfg, {"faults": [{"type": "forecaster_error", "start_s": 300, "end_s": 600}]})
    s = run_sim_experiment(cfg, "S3", "hybride", 2, tmp_path / "r", "panne")
    dec = read_table(tmp_path / "r" / "decisions")
    during = dec[(dec.ts > 300) & (dec.ts < 600)]
    assert (during["mode"] == "DEGRADE").all() and during.r_propose.isna().all()   # plancher seul
    assert (during.regle == "DEGRADE").any() and (during.r_final >= during.r_plancher).all()
    after = dec[dec.ts > 700]
    assert (after["mode"] == "NOMINAL").any()                 # retour en NOMINAL après 3 cycles OK
    assert s["invariant_violations"] == 0


def test_safety_mode_freezes_when_metrics_lost(fast_cfg, tmp_path):
    cfg = deep_merge(fast_cfg, {"faults": [
        {"type": "prometheus_down", "start_s": 300, "end_s": 450},
        {"type": "metrics_server_down", "start_s": 300, "end_s": 450}]})
    run_sim_experiment(cfg, "S3", "hybride", 3, tmp_path / "r", "panne")
    dec = read_table(tmp_path / "r" / "decisions")
    during = dec[(dec.ts > 300) & (dec.ts < 450)]
    assert (during.regle == "GEL").all() and (during.r_final == during.r_courant).all()


def test_prometheus_down_falls_back_to_floor(fast_cfg, tmp_path):
    cfg = deep_merge(fast_cfg, {"faults": [{"type": "prometheus_down", "start_s": 300, "end_s": 450}]})
    run_sim_experiment(cfg, "S3", "hybride", 4, tmp_path / "r", "panne")
    dec = read_table(tmp_path / "r" / "decisions")
    during = dec[(dec.ts > 300) & (dec.ts < 450)]
    assert (during["mode"] == "DEGRADE").all() and during.r_propose.isna().all()   # metrics-server, plancher seul


def test_phantom_hpa_matches_real_hpa(runs):
    """Conformité HPA : écart <= 1 réplica sur au moins 95 % des pas (section 5.1)."""
    root, _ = runs
    dec = read_table(root / "t__S3__hpa__s1" / "decisions").sort_values(["service", "ts"])
    gaps = []
    for _, g in dec.groupby("service"):
        phantom = g.r_plancher.to_numpy()[:-1]               # recommandation calculée au pas t
        real = g.r_courant.to_numpy()[1:]                    # décision du vrai HPA visible au pas t+1
        gaps.append(np.abs(phantom - real))
    gaps = np.concatenate(gaps)
    assert (gaps <= 1).mean() >= 0.95


def test_explanations_are_verified(runs, fast_cfg):
    from agent.explain import explain_run

    root, _ = runs
    expl = explain_run(root / "t__S3__hpa__s1", fast_cfg, max_windows=3, use_llm=False)
    for e in expl:
        assert e["verifiee"], e
    json.dumps(expl)


def test_campaign_and_report(fast_cfg, tmp_path):
    from agent.orchestrator import run_campaign
    from eval.report import evaluate

    cfg = deep_merge(fast_cfg, {"scenarios": {"S3": {"duration_s": 600}}, "campaign": {"id": "t", "plans": [
        {"label": "ablation", "scenarios": ["S3"], "arms": ["hpa", "hybride"], "seeds": [1, 2]},
        {"label": "frontiere", "scenarios": ["S3"], "arms": ["hybride"], "seeds": [1],
         "sweep": {"param": "controller.alpha", "values": [0.5, 0.9]}}]}})
    df = run_campaign(cfg, tmp_path / "c", jobs=1)
    assert len(df) == 6 and (df.status == "TERMINE").all()
    report = evaluate(tmp_path / "c")
    text = report.read_text(encoding="utf-8")
    assert "Critère 2" in text and (tmp_path / "c" / "rapport" / "fig_ablation.png").exists()
    assert (tmp_path / "c" / "journal.sqlite").exists()


def test_reproducible(fast_cfg, tmp_path):
    a = run_sim_experiment(fast_cfg, "S3", "hybride", 5, tmp_path / "a", "rep")
    b = run_sim_experiment(fast_cfg, "S3", "hybride", 5, tmp_path / "b", "rep")
    for k in ("violations", "replica_hours", "p95_ms", "inversions_per_hour"):
        assert a[k] == b[k]
