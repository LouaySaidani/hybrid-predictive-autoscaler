"""Module M7 — orchestrateur : exécution d'une expérience, campagnes, profilage.

Une exécution = (scénario, bras, graine). Bras : ``hpa`` (classique seul),
``ia`` (MPC appliqué directement, bornes seules), ``hybride`` (MPC + garde-fou).
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from agent.capacity import CapacityModel, fit_linear_huber
from agent.config import (ARMS, MODELS_DIR, RUNS_DIR, capacity_path, config_hash, git_version, mesh_of,
                          resolve_path, services_of, set_dotted)
from agent.controllers import make_controller
from agent.faults import FaultInjector
from agent.forecast import load_or_train, model_path
from agent.guard import Guard
from agent.loop import ControlLoop
from loadgen.profiles import load_key, scenario_profile, scenario_spec, training_series

log = logging.getLogger("agent.orchestrator")


# ============================================================== utilitaires
def prepare_forecaster(cfg: dict, spec: dict, verbose: bool = True):
    key = load_key(spec)
    series = None
    if not model_path(cfg, key).exists():
        series = training_series(spec, int(cfg["forecast"]["train_duration_s"]), int(cfg["control"]["dt_s"]))
    return load_or_train(cfg, key, series, verbose=verbose)


def _run_meta(cfg: dict, spec: dict, arm: str, seed: int, run_id: str, label: str, total: int) -> dict:
    svcs = services_of(cfg)
    return dict(run_id=run_id, label=label, scenario=spec["name"], scenario_spec=spec, arm=arm, seed=seed,
                backend=cfg["backend"], warmup_s=int(cfg["experiment"]["warmup_s"]), total_s=int(total),
                dt_s=int(cfg["control"]["dt_s"]), services=[s["name"] for s in svcs],
                cpu_requests={s["name"]: s["cpu_request_m"] for s in svcs}, config_id=config_hash(cfg),
                alpha=cfg["controller"]["alpha"] if arm != "hpa" else None,
                controller=cfg["controller"]["type"] if arm != "hpa" else "hpa",
                git=git_version(), date=dt.datetime.now().isoformat(timespec="seconds"), status="EN_COURS")


def _finish(run_dir: Path, meta: dict, loop: ControlLoop, cfg: dict, ts, lat, err, w) -> dict:
    from eval.metrics import summarize_run, write_slo_tables

    loop.journal.export(run_dir)
    meta["mode_changes"] = sum(1 for e in loop.journal.events if e["type"] == "MODE")
    if meta["status"] == "EN_COURS":
        meta["status"] = "TERMINE"
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_slo_tables(run_dir, ts, lat, err, w, meta, cfg["slo"])
    summary = summarize_run(run_dir)
    summary["wall_time_s"] = meta.get("wall_time_s")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def _write_config(run_dir: Path, cfg: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")


# ============================================================ simulation
def run_sim_experiment(cfg: dict, scenario: str, arm: str, seed: int, run_dir: str | Path, label: str = "",
                       forecaster=None, on_step=None) -> dict:
    """``on_step(loop, decisions, cluster)`` : appelé après chaque pas (démonstration commentée)."""
    from agent.actuator import SimActuator
    from agent.collector import SimCollector
    from sim.cluster import SimCluster
    from sim.hpa_emulator import HPAEmulator

    if arm not in ARMS:
        raise ValueError(f"bras inconnu : {arm}")
    t_wall = time.perf_counter()
    run_dir = Path(run_dir)
    spec = scenario_spec(cfg, scenario)
    step = int(cfg["control"]["dt_s"])
    total = int(cfg["experiment"]["warmup_s"]) + int(spec["duration_s"])
    prefix = int(cfg["control"]["history_steps"]) * step + 60
    profile = scenario_profile(spec, seed, prefix, total)
    cluster = SimCluster(cfg, profile, prefix, total, seed, modifiers=spec.get("modifiers"))
    faults = FaultInjector(cfg.get("faults"))
    guard_cfg = cfg
    if arm == "hpa":
        cluster.hooks.append(HPAEmulator(cfg, cluster))
        guard_cfg = set_dotted(cfg, "guard.window_s", cfg["hpa"]["downscale_window_s"])
    guard = Guard(guard_cfg, arm)
    fc = ctl = None
    if arm != "hpa":
        fc = (forecaster or prepare_forecaster(cfg, spec)).fresh_copy()
        ctl = make_controller(cfg, CapacityModel.from_config(cfg))
    loop = ControlLoop(cfg, arm, SimCollector(cfg, cluster, faults), SimActuator(cluster), guard, fc, ctl, faults,
                       enforce_timeout=False)
    run_id = run_dir.name
    meta = _run_meta(cfg, spec, arm, seed, run_id, label, total)
    _write_config(run_dir, cfg)
    while not cluster.done:
        cluster.advance(step)
        decisions = loop.step(float(cluster.t))
        if on_step is not None:
            on_step(loop, decisions, cluster)
    loop.close()
    meta["wall_time_s"] = round(time.perf_counter() - t_wall, 2)
    ts, lat, err, w = cluster.request_log()
    return _finish(run_dir, meta, loop, cfg, ts, lat, err, w)


# ============================================================== campagnes
def expand_campaign(cfg: dict, out_root: Path) -> list[dict]:
    camp = cfg["campaign"]
    tasks = []
    for plan in camp["plans"]:
        sweep = plan.get("sweep")
        values = sweep["values"] if sweep else [None]
        for v in values:
            c = cfg
            if plan.get("overrides"):
                from agent.config import deep_merge

                c = deep_merge(c, plan["overrides"])
            label = plan["label"]
            if sweep:
                c = set_dotted(c, sweep["param"], v)
                label = f"{label}-{sweep['param'].split('.')[-1]}={v}"
            for scen in plan["scenarios"]:
                for arm in plan["arms"]:
                    for seed in plan["seeds"]:
                        rid = f"{label}__{scen}__{arm}__s{seed}"
                        tasks.append(dict(cfg=c, scenario=scen, arm=arm, seed=int(seed), label=label,
                                          run_dir=str(out_root / rid)))
    return tasks


def _task(task: dict) -> dict:
    logging.basicConfig(level=logging.WARNING)
    try:
        return run_sim_experiment(task["cfg"], task["scenario"], task["arm"], task["seed"], task["run_dir"],
                                  task["label"])
    except Exception as exc:  # noqa: BLE001 - une exécution en échec n'arrête pas la campagne
        import traceback

        traceback.print_exc()
        return dict(run_id=Path(task["run_dir"]).name, scenario=task["scenario"], arm=task["arm"],
                    seed=task["seed"], label=task["label"], status=f"ECHEC: {exc}")


def run_campaign(cfg: dict, out_root: str | Path | None = None, jobs: int = 1, force: bool = False) -> pd.DataFrame:
    from agent.journal import consolidate

    cid = cfg["campaign"].get("id", "campagne")
    out_root = Path(out_root) if out_root else RUNS_DIR / cid
    out_root.mkdir(parents=True, exist_ok=True)
    tasks = expand_campaign(cfg, out_root)
    # 1) entraîner (une fois) les prévisionnistes nécessaires, dans le processus principal
    seen = set()
    for t in tasks:
        if t["arm"] == "hpa":
            continue
        spec = scenario_spec(t["cfg"], t["scenario"])
        key = (load_key(spec), config_hash(t["cfg"]["forecast"]))
        if key not in seen:
            seen.add(key)
            prepare_forecaster(t["cfg"], spec)
    # 2) ordre aléatoire des exécutions (protocole), reprise possible
    random.Random(cfg["campaign"].get("order_seed", 0)).shuffle(tasks)
    todo = [t for t in tasks if force or not (Path(t["run_dir"]) / "summary.json").exists()]
    print(f"[M7] campagne {cid} : {len(tasks)} exécutions ({len(tasks) - len(todo)} déjà faites), "
          f"{jobs} processus", flush=True)
    t0 = time.perf_counter()
    done = 0
    if jobs > 1 and len(todo) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futs = [pool.submit(_task, t) for t in todo]
            for f in as_completed(futs):
                done += 1
                s = f.result()
                print(f"  [{done}/{len(todo)}] {s.get('run_id')} : violations={s.get('violations')} "
                      f"réplicas-h={s.get('replica_hours', float('nan')):.2f} ({time.perf_counter() - t0:.0f} s)",
                      flush=True)
    else:
        for t in todo:
            done += 1
            s = _task(t)
            print(f"  [{done}/{len(todo)}] {s.get('run_id')} : violations={s.get('violations')} "
                  f"réplicas-h={s.get('replica_hours', float('nan')):.2f}", flush=True)
    rows = []
    for t in tasks:
        p = Path(t["run_dir"]) / "summary.json"
        if p.exists():
            rows.append(json.loads(p.read_text(encoding="utf-8")))
    df = pd.DataFrame(rows)
    df.to_csv(out_root / "summary.csv", index=False)
    db = consolidate(out_root)
    print(f"[M7] terminé : {out_root / 'summary.csv'} ; base {db}", flush=True)
    return df


# =============================================================== profilage
def profile_sim(cfg: dict, seed: int = 7, out: str | Path | None = None) -> Path:
    """Scénario S6 (rampe) avec services sur-provisionnés -> (a_s, b_s) ; mesure de d_s."""
    from sim.cluster import SimCluster

    spec = scenario_spec(cfg, "S6")
    step = int(cfg["control"]["dt_s"])
    total = int(spec["duration_s"])
    profile = scenario_profile(spec, seed, 0, total)
    init = {s["name"]: s["r_max"] for s in cfg["services"]}
    cluster = SimCluster(cfg, profile, 0, total, seed, initial_replicas=init)
    lam, cpu = [], {s["name"]: [] for s in services_of(cfg)}
    while not cluster.done:
        cluster.advance(step)
        lam.append(cluster.observed_rps(step))
        for name in cpu:
            cpu[name].append(cluster.cpu_avg(name, step))
    result = {"source": "profilage S6 (simulateur)", "date": dt.date.today().isoformat(), "services": []}
    for s in services_of(cfg):
        a, b = fit_linear_huber(np.array(lam), np.array(cpu[s["name"]]))
        delays = []
        for rep in range(5):                                   # délai de démarrage : 5 mesures
            c2 = SimCluster(cfg, np.full(400, 10.0), 0, 400, seed + rep)
            c2.set_replicas(s["name"], s["r_min"] + 1)
            t_order = c2.t
            while c2.replicas(s["name"])[0] < s["r_min"] + 1 and not c2.done:
                c2.advance(1)
            delays.append(c2.t - t_order)
        result["services"].append(dict(name=s["name"], a=round(a, 4), b=round(b, 3),
                                       start_delay_s=float(np.median(delays)), r2_points=len(lam)))
        print(f"  {s['name']:<24} a={a:6.3f} m/(req/s)  b={b:6.2f} m  d={np.median(delays):.0f} s")
    path = Path(out) if out else MODELS_DIR / "capacity_sim.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(result, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


# ============================================================ cluster réel
class RunInvalid(RuntimeError):
    """Exécution non exploitable (veille du poste, perte des métriques, k6 arrêté...) : à refaire."""


# Seuils de validité d'une exécution sur cluster (hors échauffement)
MAX_LAG_STEPS = 1            # retard de la boucle > 1 pas (15 s) : cycle de contrôle manqué (veille ou
                             # blocage du poste ; campagne du 2026-11-28 : gel de 21 s sur S1/hpa/s1)
MAX_SECURITE_FRAC = 0.05     # > 5 % des cycles sans métriques CPU
MAX_TIMEOUT_FRAC = 0.10      # > 10 % des cycles hors délai (bras ia / hybride)
MIN_LOAD_FRAC = 0.5          # requêtes émises < 50 % du profil : générateur de charge défaillant
MAX_ERROR_FRAC = 0.30        # > 30 % d'erreurs sur toute l'exécution : banc en panne (ex. mesh bloqué),
                             # pas une saturation (quelques % d'erreurs pendant les rafales)


def check_run_validity(loop: ControlLoop, arm: str, warmup_s: float, step: int, n_requests: int,
                       expected_requests: float, error_frac: float = 0.0) -> list[str]:
    """Raisons pour lesquelles l'exécution n'est pas exploitable (liste vide : valide)."""
    reasons = []
    cycles = {}
    for d in loop.journal.decisions:
        if d["ts"] > warmup_s:
            cycles[d["ts"]] = d["mode"]
    n = max(len(cycles), 1)
    n_sec = sum(1 for m in cycles.values() if m == "SECURITE")
    sec_events = sum(1 for e in loop.journal.events if e["type"] == "ECHEC_COLLECTE" and e["ts"] > warmup_s)
    if (n_sec + sec_events) / n > MAX_SECURITE_FRAC:
        reasons.append(f"métriques perdues sur {n_sec + sec_events}/{n} cycles (mode SÉCURITÉ)")
    if arm != "hpa":
        n_to = sum(1 for e in loop.journal.events if e["type"] == "HORS_DELAI" and e["ts"] > warmup_s)
        if n_to / n > MAX_TIMEOUT_FRAC:
            reasons.append(f"prévision/contrôle hors délai sur {n_to}/{n} cycles (contention du poste)")
    if expected_requests > 0 and n_requests < MIN_LOAD_FRAC * expected_requests:
        reasons.append(f"charge émise trop faible : {n_requests} requêtes pour ≈ {expected_requests:.0f} attendues")
    if error_frac > MAX_ERROR_FRAC:
        reasons.append(f"{error_frac:.0%} de requêtes en erreur : banc en panne (Online Boutique / Linkerd)")
    return reasons


def run_k8s_experiment(cfg: dict, scenario: str, arm: str, seed: int, run_dir: str | Path, label: str = "",
                       loadgen: bool = True, strict_power: bool = True) -> dict:
    """Expérience sur le cluster kind (cas d'utilisation UC2).

    ``strict_power=False`` (démonstration) : le passage sur batterie est signalé sans invalider l'exécution.
    """
    from agent import infra
    from agent.actuator import K8sActuator
    from agent.collector import PrometheusCollector
    from agent.power import on_battery
    from agent.telemetry import Telemetry
    from loadgen.profiles import write_profile_csv

    t_wall = time.perf_counter()
    run_dir = Path(run_dir)
    spec = scenario_spec(cfg, scenario)
    step = int(cfg["control"]["dt_s"])
    total = int(cfg["experiment"]["warmup_s"]) + int(spec["duration_s"])
    meta = _run_meta(cfg, spec, arm, seed, run_dir.name, label, total)
    _write_config(run_dir, cfg)
    ns = cfg["k8s"]["namespace"]
    # 1) état initial : pas de HPA, r_min réplicas, attente des pods prêts
    infra.delete_hpa(cfg)
    actuator = K8sActuator(ns)
    for s in services_of(cfg):
        actuator._scale(s["name"], s["r_min"])
    if not infra.wait_ready(cfg, timeout_s=int(cfg["experiment"]["init_timeout_s"])):
        meta["status"] = "ECHEC_INIT"
        (run_dir / "run.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        raise RuntimeError("pods non prêts dans le délai : ECHEC_INIT")
    if arm == "hpa":
        infra.apply_hpa(cfg)
    # 2) prévisionniste et contrôleur AVANT la charge : un entraînement (1-2 min au premier
    #    lancement) ne doit ni décaler l'horloge de l'expérience ni laisser la charge sans pilote
    fc = ctl = None
    if arm != "hpa":
        fc = prepare_forecaster(cfg, spec).fresh_copy()
        try:
            fc.warmup()                       # 1er appel hors boucle : pas de dépassement de délai à t = 15 s
        except Exception as exc:  # noqa: BLE001
            log.warning("préchauffage du prévisionniste impossible : %s", exc)
        ctl = make_controller(cfg, CapacityModel.from_config(cfg))
    faults = FaultInjector(cfg.get("faults"))
    guard_cfg = set_dotted(cfg, "guard.window_s", cfg["hpa"]["downscale_window_s"]) if arm == "hpa" else cfg
    # 3) génération de charge, puis boucle de contrôle immédiatement
    profile = scenario_profile(spec, seed, 0, total)
    write_profile_csv(run_dir / "profile.csv", profile)
    req_log = run_dir / "requests_raw.csv"
    load = infra.start_loadgen(cfg, run_dir / "profile.csv", req_log) if loadgen else None
    tele = Telemetry()
    server = tele.serve(int(cfg["k8s"]["agent_metrics_port"]))
    loop = ControlLoop(cfg, arm, PrometheusCollector(cfg, faults=faults), actuator, Guard(guard_cfg, arm), fc, ctl,
                       faults, tele)
    epoch0, mono0 = time.time(), time.monotonic()
    max_lag = 0.0
    try:
        for i in range(1, total // step + 1):
            delay = mono0 + i * step - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            # retard sur l'horloge murale ET monotone : une mise en veille du poste peut n'apparaître
            # que sur l'une des deux selon le système
            lag = max(time.monotonic() - (mono0 + i * step), time.time() - (epoch0 + i * step))
            max_lag = max(max_lag, lag)
            if lag > MAX_LAG_STEPS * step:
                raise RunInvalid(f"boucle en retard de {lag:.0f} s à t={i * step} s (veille ou blocage du poste)")
            if load is not None and load.proc.poll() is not None and i * step < total - 2 * step:
                raise RunInvalid(f"k6 arrêté prématurément (code {load.proc.returncode}) à t={i * step} s")
            # sur batterie, Windows bride le processeur et passe en veille connectée écran éteint :
            # Docker / kind sont ralentis sans que la boucle de l'agent prenne de retard
            # (campagne du 2026-11-28 : chargeur débranché de 17:15 à 18:29, 3 exécutions faussées)
            if on_battery():
                if strict_power:
                    raise RunInvalid(f"poste passé sur batterie à t={i * step} s (processeur bridé, veille connectée)")
                if not meta.get("on_battery"):
                    print("  !! poste sur batterie : mesures indicatives (processeur bridé)", flush=True)
                meta["on_battery"] = True
            decisions = loop.step(float(i * step))
            if i % 4 == 0:
                print(f"  t={i * step:5d}s mode={loop.mode:<8} " + " ".join(
                    f"{d.service[:8]}={d.r_final}" for d in decisions), flush=True)
    finally:
        loop.close()
        server.shutdown()
        if load is not None:
            infra.stop_loadgen(load)
        if arm == "hpa":
            infra.delete_hpa(cfg)
    meta["wall_time_s"] = round(time.perf_counter() - t_wall, 2)
    meta["max_lag_s"] = round(max_lag, 2)
    ts, lat, err = infra.read_request_log(req_log, epoch0)
    reasons = check_run_validity(loop, arm, float(cfg["experiment"]["warmup_s"]), step, len(ts),
                                 float(np.sum(profile)) if loadgen else 0.0,
                                 float(np.mean(err)) if len(err) else 0.0)
    if reasons:
        meta["status"] = "INVALIDE"
        meta["invalid_reasons"] = reasons
    summary = _finish(run_dir, meta, loop, cfg, ts, lat, err, np.ones(len(ts)))
    if reasons:
        raise RunInvalid(" ; ".join(reasons))
    return summary


def _set_aside(run_dir: Path, out_root: Path, reason: str) -> Path | None:
    """Déplace une exécution non exploitable dans <campagne>/_invalides/ (hors rapport, conservée)."""
    import shutil

    if not run_dir.exists():
        return None
    dest_root = out_root / "_invalides"
    dest_root.mkdir(parents=True, exist_ok=True)
    dest = dest_root / f"{run_dir.name}__{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    for attempt in range(5):                  # OneDrive / antivirus peuvent verrouiller un fichier un instant
        try:
            shutil.move(str(run_dir), str(dest))
            (dest / "raison.txt").write_text(reason + "\n", encoding="utf-8")
            return dest
        except OSError:
            time.sleep(5)
    # dernier recours : retirer summary.json pour que l'exécution soit refaite et exclue du rapport
    for name in ("summary.json", "run.json"):
        try:
            (run_dir / name).unlink(missing_ok=True)
        except OSError:
            pass
    return None


def _cluster_healthy(cfg: dict) -> bool:
    from agent.preflight import FAIL, check_endpoints

    try:
        return not any(level == FAIL for level, _ in check_endpoints(cfg, ports=False))
    except Exception:  # noqa: BLE001
        return False


def _wait_for_mains(poll_s: int = 30) -> None:
    """Attend le retour sur secteur avant de lancer une exécution (une exécution sur batterie est faussée)."""
    from agent.power import on_battery

    t0 = time.monotonic()
    last = -1e9
    while on_battery():
        if time.monotonic() - last >= 300:
            print(f"  !! poste sur BATTERIE : rebranchez le chargeur, la campagne attend "
                  f"({(time.monotonic() - t0) / 60:.0f} min)", flush=True)
            last = time.monotonic()
        time.sleep(poll_s)


def run_k8s_campaign(cfg: dict, out_root: str | Path | None = None, preflight: bool = True) -> pd.DataFrame:
    from agent.journal import consolidate
    from agent.power import keep_awake

    cid = cfg["campaign"].get("id", "campagne-k8s")
    out_root = Path(out_root) if out_root else RUNS_DIR / cid
    tasks = expand_campaign(cfg, out_root)
    random.Random(cfg["campaign"].get("order_seed", 0)).shuffle(tasks)
    # pré-entraînement de tous les prévisionnistes : aucun entraînement pendant une exécution
    for t in tasks:
        if t["arm"] != "hpa":
            prepare_forecaster(t["cfg"], scenario_spec(t["cfg"], t["scenario"]))
    if preflight:
        from agent.preflight import run_preflight

        if not run_preflight(cfg, tasks, out_root):
            raise SystemExit("Campagne non lancée : corriger les points BLOQUANTS ci-dessus "
                             "(ou --skip-preflight, déconseillé).")
    max_retries = int(cfg["campaign"].get("max_retries", 2))
    attempts: list[dict] = []
    if (out_root / "tentatives.csv").exists():   # relance : l'historique des tentatives est conservé
        try:
            attempts = pd.read_csv(out_root / "tentatives.csv").fillna("").to_dict("records")
        except Exception:  # noqa: BLE001
            pass
    t_start = time.perf_counter()
    with keep_awake():
        queue = [(t, 0) for t in tasks]
        n_total = len(tasks)
        k = 0
        while queue:
            t, retry = queue.pop(0)
            run_dir = Path(t["run_dir"])
            if (run_dir / "summary.json").exists():
                continue
            _wait_for_mains()
            k += 1
            tag = f" (reprise {retry})" if retry else ""
            el = (time.perf_counter() - t_start) / 3600
            print(f"[{k}] {run_dir.name}{tag}  — {sum(1 for x in tasks if (Path(x['run_dir']) / 'summary.json').exists())}"
                  f"/{n_total} terminées, {el:.1f} h écoulées", flush=True)
            status, reason = "TERMINE", ""
            try:
                run_k8s_experiment(t["cfg"], t["scenario"], t["arm"], t["seed"], run_dir, t["label"])
            except RunInvalid as exc:
                status, reason = "INVALIDE", str(exc)
            except KeyboardInterrupt:
                print("Interruption : l'exécution en cours sera refaite à la relance.", flush=True)
                _set_aside(run_dir, out_root, "interrompue (Ctrl+C)")
                raise
            except Exception as exc:  # noqa: BLE001 - une exécution en échec n'arrête pas la campagne
                import traceback

                traceback.print_exc()
                status, reason = "ECHEC", f"{type(exc).__name__}: {exc}"
            attempts.append(dict(run_id=run_dir.name, reprise=retry, statut=status, raison=reason,
                                 date=dt.datetime.now().isoformat(timespec="seconds")))
            pd.DataFrame(attempts).to_csv(out_root / "tentatives.csv", index=False)
            if status != "TERMINE":
                moved = _set_aside(run_dir, out_root, f"{status} : {reason}")
                print(f"  !! {status} : {reason}" + (f" -> {moved}" if moved else ""), flush=True)
                if retry < max_retries:
                    queue.append((t, retry + 1))      # refaite en fin de campagne
                    print(f"  -> sera refaite en fin de campagne ({retry + 1}/{max_retries})", flush=True)
            time.sleep(int(cfg["experiment"]["pause_s"]))         # retour à l'état initial
            # banc dégradé (Prometheus, frontend) : réparation du mesh puis attente avant la suite
            waited, repaired = 0, False
            while queue and not _cluster_healthy(cfg) and waited < 1800:
                if not repaired and mesh_of(cfg) == "linkerd":
                    from agent import infra

                    print("  banc indisponible : redémarrage de Linkerd et des pods (repair-mesh)", flush=True)
                    try:
                        infra.restart_mesh(cfg)
                    except Exception as exc:  # noqa: BLE001
                        log.error("réparation du mesh impossible : %s", exc)
                    repaired = True
                    continue
                print("  banc indisponible (Prometheus / Online Boutique) : nouvelle vérification dans 60 s",
                      flush=True)
                time.sleep(60)
                waited += 60
    rows = []
    for t in tasks:
        p = Path(t["run_dir"]) / "summary.json"
        if p.exists():
            rows.append(json.loads(p.read_text(encoding="utf-8")))
    df = pd.DataFrame(rows)
    df.to_csv(out_root / "summary.csv", index=False)
    consolidate(out_root)
    missing = [Path(t["run_dir"]).name for t in tasks if not (Path(t["run_dir"]) / "summary.json").exists()]
    print(f"[M7] campagne {cid} : {len(rows)}/{len(tasks)} exécutions valides en "
          f"{(time.perf_counter() - t_start) / 3600:.1f} h" +
          (f" ; manquantes : {', '.join(missing)} (relancer la même commande pour les refaire)" if missing else ""),
          flush=True)
    return df


def profile_k8s(cfg: dict, out: str | Path | None = None) -> Path:
    """Profilage sur le cluster réel : rampe S6 avec services à r_max, puis mesure de d_s."""
    from agent import infra
    from agent.actuator import K8sActuator
    from agent.collector import PrometheusCollector
    from loadgen.profiles import write_profile_csv

    infra.delete_hpa(cfg)
    act = K8sActuator(cfg["k8s"]["namespace"])
    for s in services_of(cfg):
        act._scale(s["name"], s["r_max"])
    infra.wait_ready(cfg, 600)
    spec = scenario_spec(cfg, "S6")
    tmp = RUNS_DIR / "profilage"
    write_profile_csv(tmp / "profile.csv", scenario_profile(spec, 7, 0, int(spec["duration_s"])))
    proc = infra.start_loadgen(cfg, tmp / "profile.csv", tmp / "requests_raw.csv")
    col = PrometheusCollector(cfg)
    lam, cpu = [], {s["name"]: [] for s in services_of(cfg)}
    step = int(cfg["control"]["dt_s"])
    try:
        for i in range(int(spec["duration_s"]) // step):
            time.sleep(step)
            snap = col.snapshot(float(i * step))
            if snap.load_rps is None:
                continue
            lam.append(snap.load_rps)
            for name in cpu:
                cpu[name].append(snap.services[name].cpu_m or np.nan)
    finally:
        infra.stop_loadgen(proc)
    result = {"source": "profilage S6 (cluster kind)", "date": dt.date.today().isoformat(), "services": []}
    for s in services_of(cfg):
        a, b = fit_linear_huber(np.array(lam), np.array(cpu[s["name"]]))
        act._scale(s["name"], s["r_min"])
        infra.wait_ready(cfg, 300)
        delay = infra.measure_start_delay(cfg, s["name"], s["r_min"] + 1)
        result["services"].append(dict(name=s["name"], a=round(a, 4), b=round(b, 3), start_delay_s=delay))
        print(f"  {s['name']:<24} a={a:6.3f}  b={b:6.2f}  d={delay:.0f} s", flush=True)
    path = Path(out) if out else (capacity_path(cfg) or MODELS_DIR / "capacity_k8s.yaml")
    result["mesh"] = mesh_of(cfg)
    path.write_text(yaml.safe_dump(result, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def reproduce(run_dir: str | Path, out_dir: str | Path | None = None) -> tuple[dict, dict]:
    """Rejoue une exécution à partir de sa configuration versionnée (ENF-07)."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    original = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    out_dir = Path(out_dir) if out_dir else run_dir.parent.parent / "reproductions" / run_dir.name
    if meta["backend"] == "sim":
        new = run_sim_experiment(cfg, meta["scenario"], meta["arm"], meta["seed"], out_dir, meta.get("label", ""))
    else:
        new = run_k8s_experiment(cfg, meta["scenario"], meta["arm"], meta["seed"], out_dir, meta.get("label", ""))
    return original, new


def default_run_dir(scenario: str, arm: str, seed: int) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return RUNS_DIR / "unitaires" / f"{stamp}__{scenario}__{arm}__s{seed}"


__all__ = ["run_sim_experiment", "run_campaign", "run_k8s_experiment", "run_k8s_campaign", "profile_sim",
           "profile_k8s", "reproduce", "prepare_forecaster", "default_run_dir", "resolve_path"]
