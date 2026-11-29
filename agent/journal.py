"""Journal des décisions et stockage des résultats (interface I7, MLD/MPD du livrable).

Chaque exécution écrit ses tables dans son répertoire ``runs/<campagne>/<exécution>/``
(Parquet si pyarrow est installé, CSV sinon). Après une campagne, tout est
consolidé dans la base SQLite ``journal.sqlite`` dont le schéma suit le MPD.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import yaml

from agent.contracts import Decision, Forecast, MetricSnapshot

try:
    import pyarrow  # noqa: F401
    FORMAT = "parquet"
except ImportError:  # pragma: no cover
    FORMAT = "csv"


def write_table(df: pd.DataFrame, path_noext: Path) -> Path:
    path_noext = Path(path_noext)
    if FORMAT == "parquet":
        p = path_noext.with_suffix(".parquet")
        df.to_parquet(p, index=False)
    else:
        p = path_noext.with_suffix(".csv")
        df.to_csv(p, index=False)
    return p


def read_table(path_noext: Path) -> pd.DataFrame:
    path_noext = Path(path_noext)
    for ext, reader in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
        p = path_noext.with_suffix(ext)
        if p.exists():
            return reader(p)
    return pd.DataFrame()


class Journal:
    """Tampon mémoire d'une exécution (échantillons, prévisions, décisions, événements)."""

    def __init__(self):
        self.samples: list[dict] = []
        self.forecasts: list[dict] = []
        self.decisions: list[dict] = []
        self.events: list[dict] = []

    def log_step(self, snap: MetricSnapshot | None, fc: Forecast | None, decisions: list[Decision]) -> None:
        if snap is not None:
            for name, sm in snap.services.items():
                self.samples.append(dict(ts=snap.t, service=name, debit_rps=snap.load_rps, cpu_m=sm.cpu_m,
                                         replicas_prets=sm.replicas_ready, replicas_demandes=sm.replicas_desired,
                                         p95_ms=snap.p95_ms, p99_ms=snap.p99_ms, source=snap.source))
        if fc is not None:
            for k, row in enumerate(fc.values, start=1):
                for q, v in zip(fc.quantiles, row):
                    self.forecasts.append(dict(ts_origine=fc.t_origin, horizon_k=k, quantile=q, valeur_rps=v,
                                               id_modele=fc.model_id, calibrated=fc.calibrated))
        for d in decisions:
            self.decisions.append(dict(ts=d.t, service=d.service, r_courant=d.r_current, r_propose=d.r_proposed,
                                       r_plancher=d.r_hpa, r_final=d.r_final, regle=d.rule, mode=d.mode,
                                       latence_ms=d.latency_ms, ts_prevision=d.t_forecast))

    def log_event(self, t: float, kind: str, message: str) -> None:
        self.events.append(dict(ts=t, type=kind, message=message))

    def export(self, run_dir: Path) -> None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        cols = {
            "samples": ["ts", "service", "debit_rps", "cpu_m", "replicas_prets", "replicas_demandes", "p95_ms",
                        "p99_ms", "source"],
            "forecasts": ["ts_origine", "horizon_k", "quantile", "valeur_rps", "id_modele", "calibrated"],
            "decisions": ["ts", "service", "r_courant", "r_propose", "r_plancher", "r_final", "regle", "mode",
                          "latence_ms", "ts_prevision"],
            "events": ["ts", "type", "message"],
        }
        for name, rows in (("samples", self.samples), ("forecasts", self.forecasts),
                           ("decisions", self.decisions), ("events", self.events)):
            write_table(pd.DataFrame(rows, columns=cols[name]), run_dir / name)


# ===================================================================== SQLite
DDL = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS scenario (
  id_scenario TEXT PRIMARY KEY, nom TEXT NOT NULL UNIQUE, type TEXT,
  source TEXT CHECK (source IN ('azure','wikimedia','synthetique')),
  facteur_echelle REAL, duree_s INTEGER);
CREATE TABLE IF NOT EXISTS configuration (
  id_config TEXT PRIMARY KEY, strategie TEXT CHECK (strategie IN ('mpc','rl','hpa')),
  modele_prevision TEXT, quantile_alpha REAL CHECK (quantile_alpha > 0 AND quantile_alpha < 1),
  cooldown_s REAL, hysteresis INTEGER, r_min INTEGER, r_max INTEGER, yaml TEXT,
  CHECK (r_min >= 1 AND r_min <= r_max));
CREATE TABLE IF NOT EXISTS experience (
  id_experience TEXT PRIMARY KEY, date_debut TEXT,
  bras TEXT CHECK (bras IN ('hpa','ia','hybride')), graine INTEGER NOT NULL CHECK (graine <> 0),
  version_git TEXT, statut TEXT DEFAULT 'EN_COURS',
  id_scenario TEXT REFERENCES scenario(id_scenario), id_config TEXT REFERENCES configuration(id_config),
  UNIQUE (id_experience, id_scenario, id_config, graine));
CREATE TABLE IF NOT EXISTS service (
  id_service TEXT PRIMARY KEY, nom TEXT NOT NULL UNIQUE, cpu_request_m REAL, cible_utilisation REAL,
  pilote INTEGER CHECK (pilote IN (0,1)));
CREATE TABLE IF NOT EXISTS dependance (
  id_amont TEXT REFERENCES service(id_service), id_aval TEXT REFERENCES service(id_service),
  coef_fanout REAL, PRIMARY KEY (id_amont, id_aval));
CREATE TABLE IF NOT EXISTS echantillon (
  id_experience TEXT REFERENCES experience(id_experience) ON DELETE CASCADE,
  id_service TEXT REFERENCES service(id_service), ts REAL,
  debit_rps REAL CHECK (debit_rps IS NULL OR debit_rps >= 0), cpu_m REAL, replicas_prets INTEGER,
  replicas_demandes INTEGER, PRIMARY KEY (id_experience, id_service, ts));
CREATE TABLE IF NOT EXISTS prevision (
  id_experience TEXT REFERENCES experience(id_experience) ON DELETE CASCADE, ts_origine REAL,
  horizon_k INTEGER CHECK (horizon_k >= 1), quantile REAL CHECK (quantile > 0 AND quantile < 1),
  valeur_rps REAL CHECK (valeur_rps >= 0), id_modele TEXT,
  PRIMARY KEY (id_experience, ts_origine, horizon_k, quantile));
CREATE TABLE IF NOT EXISTS decision (
  id_decision INTEGER PRIMARY KEY AUTOINCREMENT,
  id_experience TEXT REFERENCES experience(id_experience) ON DELETE CASCADE,
  id_service TEXT REFERENCES service(id_service), ts REAL, r_courant INTEGER, r_propose INTEGER,
  r_plancher INTEGER, r_final INTEGER CHECK (r_final >= 1),
  regle TEXT CHECK (regle IN ('IA','PLANCHER','REFROID','HYSTERESIS','LIMITE','DEGRADE','GEL')),
  mode TEXT, latence_ms REAL, ts_prevision REAL);
CREATE INDEX IF NOT EXISTS idx_decision ON decision (id_experience, id_service, ts);
CREATE INDEX IF NOT EXISTS idx_echantillon ON echantillon (id_experience, id_service, ts);
CREATE TABLE IF NOT EXISTS fenetre_slo (
  id_experience TEXT REFERENCES experience(id_experience) ON DELETE CASCADE, debut REAL,
  p50_ms REAL, p95_ms REAL, p99_ms REAL, taux_erreur REAL, violation INTEGER CHECK (violation IN (0,1)),
  PRIMARY KEY (id_experience, debut));
CREATE TABLE IF NOT EXISTS explication (
  id_explication INTEGER PRIMARY KEY AUTOINCREMENT, id_experience TEXT, debut REAL, texte TEXT,
  modele_llm TEXT, metriques_citees TEXT, verifiee INTEGER CHECK (verifiee IN (0,1)),
  UNIQUE (id_experience, debut),
  FOREIGN KEY (id_experience, debut) REFERENCES fenetre_slo (id_experience, debut) ON DELETE CASCADE);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(db_path)
    con.executescript(DDL)
    return con


def _none(v):
    return None if v is None or (isinstance(v, float) and v != v) else v


def import_run(con: sqlite3.Connection, run_dir: Path) -> None:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    exp = meta["run_id"]
    sc = meta["scenario_spec"]
    con.execute("DELETE FROM experience WHERE id_experience = ?", (exp,))
    con.execute("INSERT OR IGNORE INTO scenario VALUES (?,?,?,?,?,?)",
                (sc["name"], sc["name"], sc["kind"], sc.get("source", "synthetique"), sc.get("scale", 1.0),
                 sc["duration_s"]))
    rmin = min(s["r_min"] for s in cfg["services"])
    rmax = max(s["r_max"] for s in cfg["services"])
    strategie = "hpa" if meta["arm"] == "hpa" else cfg["controller"]["type"]
    con.execute("INSERT OR IGNORE INTO configuration VALUES (?,?,?,?,?,?,?,?,?)",
                (meta["config_id"], strategie, cfg["forecast"]["model"], cfg["controller"]["alpha"],
                 cfg["guard"]["cooldown_s"], cfg["guard"]["hysteresis"], rmin, rmax,
                 yaml.safe_dump(cfg, allow_unicode=True)))
    con.execute("INSERT INTO experience VALUES (?,?,?,?,?,?,?,?)",
                (exp, meta["date"], meta["arm"], meta["seed"], meta["git"], meta["status"], sc["name"],
                 meta["config_id"]))
    for s in cfg["services"]:
        con.execute("INSERT OR IGNORE INTO service VALUES (?,?,?,?,?)",
                    (s["name"], s["name"], s["cpu_request_m"], cfg["guard"]["target_util"],
                     int(s.get("controlled", True))))
    for d in cfg.get("dependencies", []):
        con.execute("INSERT OR IGNORE INTO dependance VALUES (?,?,?)", (d["amont"], d["aval"], d["coef"]))
    smp = read_table(run_dir / "samples")
    if len(smp):
        con.executemany("INSERT OR REPLACE INTO echantillon VALUES (?,?,?,?,?,?,?)",
                        [(exp, r.service, r.ts, _none(r.debit_rps), _none(r.cpu_m), int(r.replicas_prets),
                          int(r.replicas_demandes)) for r in smp.itertuples()])
    fc = read_table(run_dir / "forecasts")
    if len(fc):
        con.executemany("INSERT OR REPLACE INTO prevision VALUES (?,?,?,?,?,?)",
                        [(exp, r.ts_origine, int(r.horizon_k), r.quantile, max(r.valeur_rps, 0.0), r.id_modele)
                         for r in fc.itertuples()])
    dec = read_table(run_dir / "decisions")
    if len(dec):
        con.executemany("INSERT INTO decision (id_experience,id_service,ts,r_courant,r_propose,r_plancher,r_final,"
                        "regle,mode,latence_ms,ts_prevision) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        [(exp, r.service, r.ts, int(r.r_courant), _none(r.r_propose), int(r.r_plancher),
                          int(r.r_final), r.regle, r.mode, r.latence_ms, _none(r.ts_prevision))
                         for r in dec.itertuples()])
    slo = read_table(run_dir / "slo_windows")
    if len(slo):
        con.executemany("INSERT OR REPLACE INTO fenetre_slo VALUES (?,?,?,?,?,?,?)",
                        [(exp, r.debut, _none(r.p50_ms), _none(r.p95_ms), _none(r.p99_ms), r.taux_erreur,
                          int(r.violation)) for r in slo.itertuples()])
    expl = run_dir / "explanations.json"
    if expl.exists():
        for e in json.loads(expl.read_text(encoding="utf-8")):
            con.execute("INSERT OR REPLACE INTO explication (id_experience,debut,texte,modele_llm,metriques_citees,"
                        "verifiee) VALUES (?,?,?,?,?,?)",
                        (exp, e["debut"], e["texte"], e["modele_llm"], json.dumps(e["metriques_citees"]),
                         int(e["verifiee"])))


def consolidate(campaign_dir: Path, db_name: str = "journal.sqlite") -> Path:
    campaign_dir = Path(campaign_dir)
    db = campaign_dir / db_name
    con = connect(db)
    with con:
        for run_json in sorted(campaign_dir.glob("*/run.json")):
            import_run(con, run_json.parent)
    con.close()
    return db
