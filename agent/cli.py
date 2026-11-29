"""Interface en ligne de commande : ``python -m agent <commande> [options]``.

Simulation (sans cluster) :
  sim          une exécution (scénario × bras × graine) dans le simulateur
  campaign     une campagne complète (scénarios × bras × graines, balayages)
  train        entraîne/évalue les prévisionnistes (naïf vs GBM, calibration)
  train-rl     entraîne la politique PPO sur le simulateur
  profile      profilage (rampe S6) -> modèle de capacité (a_s, b_s, d_s)
  evaluate     indicateurs, statistiques, figures et rapport d'une campagne
  explain      explications (LLM local ou règles) des violations d'une exécution
  reproduce    rejoue une exécution et compare ses indicateurs
  schema       exporte les schémas JSON des contrats I1 à I4
  demo         démonstration commentée pour la soutenance (simulateur, ou --k8s)
Cluster réel (kind) :
  up / down / status        banc d'essai (kind, Online Boutique, Prometheus, Grafana)
  run                       une expérience sur le cluster (k6 + boucle)
  preflight                 vérifications avant une campagne (alimentation, banc, modèles, délais)
  k8s-campaign              campagne sur le cluster (vérifications, anti-veille, reprises auto)
  serve                     boucle de l'agent en continu (pod ou hôte)
  deploy-agent              construit l'image et déploie l'agent dans le cluster
  fallback-hpa              arrête l'agent et réactive le HPA classique
  repair-mesh               redémarre Linkerd et les pods (certificats expirés après > 24 h de veille)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from agent.config import ARMS, RUNS_DIR, load_config


def _cfg(args) -> dict:
    return load_config(args.config, args.set)


def _add_common(p: argparse.ArgumentParser, default_cfg: str = "configs/base.yaml") -> None:
    p.add_argument("--config", "-c", default=default_cfg, help="fichier de configuration YAML")
    p.add_argument("--set", action="append", default=[], metavar="CLE=VALEUR",
                   help="surcharge (ex. controller.alpha=0.9), répétable")


# =================================================================== commandes
def cmd_sim(args):
    from agent.orchestrator import default_run_dir, run_sim_experiment

    cfg = _cfg(args)
    arms = ARMS if args.arm == "all" else [args.arm]
    for arm in arms:
        out = Path(args.out) / f"{args.scenario}__{arm}__s{args.seed}" if args.out else \
            default_run_dir(args.scenario, arm, args.seed)
        s = run_sim_experiment(cfg, args.scenario, arm, args.seed, out, label="unitaire")
        print(f"\n== {args.scenario} / {arm} / graine {args.seed} -> {out}")
        for k in ("violations", "windows", "p95_ms", "p99_ms", "replica_hours", "inversions_per_hour",
                  "decision_ms_p99", "invariant_violations", "wall_time_s"):
            if k in s and s[k] is not None:
                v = s[k]
                print(f"   {k:<22} {v:.2f}" if isinstance(v, float) else f"   {k:<22} {v}")
        rules = {k[5:]: v for k, v in s.items() if k.startswith("rule_")}
        if rules:
            print(f"   règles                 {rules}")


def cmd_campaign(args):
    from agent.orchestrator import run_campaign

    cfg = _cfg(args)
    run_campaign(cfg, args.out, jobs=args.jobs, force=args.force)
    if not args.no_eval:
        from eval.report import evaluate

        evaluate(Path(args.out) if args.out else RUNS_DIR / cfg["campaign"]["id"])


def cmd_train(args):
    import numpy as np
    import pandas as pd

    from agent.config import deep_merge
    from agent.forecast import load_or_train
    from agent.forecast.features import pinball_loss
    from agent.orchestrator import prepare_forecaster
    from loadgen.profiles import load_key, scenario_spec, training_series

    cfg = _cfg(args)
    rows, calib_rows = [], []
    for scen in args.scenarios:
        spec = scenario_spec(cfg, scen)
        dt = cfg["control"]["dt_s"]
        test = training_series(spec, int(cfg["forecast"]["train_duration_s"]) // 2, dt, seed=20_000)
        for model in args.models:
            c = deep_merge(cfg, {"forecast": {"model": model}})
            t0 = time.perf_counter()
            fc = prepare_forecaster(c, spec)
            t_train = time.perf_counter() - t0
            origins = np.arange(fc.lookback - 1, len(test) - fc.horizon)
            truth = test[origins[:, None] + np.arange(1, fc.horizon + 1)[None, :]]
            raw = fc.predict_series(test, origins, calibrated=False)
            cal = fc.predict_series(test, origins, calibrated=True)
            for j, q in enumerate(fc.quantiles):
                cov_raw = float((truth <= raw[:, :, j]).mean())
                cov_cal = float((truth <= cal[:, :, j]).mean())
                rows.append(dict(scenario=scen, modele=model, quantile=q, pinball=pinball_loss(truth, cal[:, :, j], q),
                                 couverture_brute=cov_raw, couverture_calibree=cov_cal,
                                 entrainement_s=round(t_train, 1)))
                if model == cfg["forecast"]["model"]:
                    calib_rows.append(dict(scenario=scen, quantile=q, brute=cov_raw, calibree=cov_cal))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 140)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    RUNS_DIR.mkdir(exist_ok=True)
    df.to_csv(RUNS_DIR / "prevision_evaluation.csv", index=False)
    if calib_rows:
        pd.DataFrame(calib_rows).groupby("quantile")[["brute", "calibree"]].mean().reset_index() \
            .to_csv(RUNS_DIR / "calibration.csv", index=False)
    print(f"\nRésultats : {RUNS_DIR / 'prevision_evaluation.csv'}")


def cmd_train_rl(args):
    import numpy as np

    from agent.orchestrator import prepare_forecaster
    from loadgen.profiles import scenario_spec, training_series
    from sim.env import ServiceEnv
    from sim.ppo import train_ppo

    cfg = _cfg(args)
    traces = []
    for scen in args.scenarios:
        spec = scenario_spec(cfg, scen)
        fc = prepare_forecaster(cfg, spec)
        series = training_series(spec, int(cfg["forecast"]["train_duration_s"]), cfg["control"]["dt_s"],
                                 seed=30_000)
        origins = np.arange(fc.lookback - 1, len(series) - fc.horizon)
        traces.append((series[origins], fc.predict_series(series, origins)))
        print(f"  trace {scen} : {len(origins)} pas")
    env = ServiceEnv(cfg, traces, seed=args.seed)
    path = train_ppo(env, total_steps=args.steps, seed=args.seed, out_path=cfg["controller"]["rl_policy"])
    print(f"Politique enregistrée : {path}")


def cmd_profile(args):
    from agent.orchestrator import profile_k8s, profile_sim

    cfg = _cfg(args)
    path = profile_k8s(cfg) if cfg["backend"] == "k8s" else profile_sim(cfg)
    print(f"Modèle de capacité écrit dans {path} (fusionné automatiquement au chargement de la configuration).")


def cmd_evaluate(args):
    from eval.report import evaluate

    d = Path(args.campaign_dir)
    if not d.is_dir():
        raise SystemExit(f"Dossier introuvable : {d}. La campagne n'a pas encore été lancée ou n'a produit "
                         "aucune exécution (python -m agent k8s-campaign -c <config>).")
    evaluate(d, recompute=args.recompute)


def cmd_explain(args):
    from agent.explain import explain_run, verified_rate

    cfg = _cfg(args)
    expl = explain_run(args.run_dir, cfg, args.max, use_llm=not args.no_llm)
    for e in expl:
        print(f"\n[t={e['debut']:.0f} s] ({e['modele_llm']}, vérifiée={e['verifiee']})\n  {e['texte']}")
    if not expl:
        print("Aucune violation de SLO dans cette exécution.")
    else:
        print(f"\nTaux d'explications vérifiées : {verified_rate(expl):.0%}")


def cmd_reproduce(args):
    from agent.orchestrator import reproduce

    orig, new = reproduce(args.run_dir)
    print(f"{'indicateur':<22}{'original':>12}{'reproduit':>12}")
    ok = True
    for k in ("violations", "replica_hours", "p95_ms", "p99_ms", "inversions_per_hour"):
        a, b = orig.get(k), new.get(k)
        print(f"{k:<22}{a!s:>12.10}{b!s:>12.10}")
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) > 0.05 * max(abs(a), 1):
            ok = False
    print("\nReproduction " + ("CONFORME (écarts <= 5 %)" if ok else "avec écarts > 5 % (voir ci-dessus)"))


def cmd_schema(args):
    from agent.contracts import export_schemas

    for p in export_schemas(args.out):
        print(p)


def cmd_up(args):
    from agent import infra

    infra.up(_cfg(args))


def cmd_down(args):
    from agent import infra

    infra.down(_cfg(args))


def cmd_status(args):
    from agent import infra

    infra.status(_cfg(args))


def cmd_run(args):
    from agent.orchestrator import RunInvalid, default_run_dir, run_k8s_experiment
    from agent.power import keep_awake

    cfg = _cfg(args)
    out = Path(args.out) if args.out else default_run_dir(args.scenario, args.arm, args.seed)
    with keep_awake():
        try:
            s = run_k8s_experiment(cfg, args.scenario, args.arm, args.seed, out, "unitaire",
                                   loadgen=not args.no_loadgen)
        except RunInvalid as exc:
            print(f"\nExécution NON EXPLOITABLE : {exc}")
            sj = out / "summary.json"
            if sj.exists():
                print(sj.read_text(encoding="utf-8"))
            raise SystemExit(1)
    print(json.dumps(s, indent=2, default=str))


def cmd_preflight(args):
    from agent.orchestrator import expand_campaign, prepare_forecaster
    from agent.preflight import run_preflight
    from loadgen.profiles import scenario_spec

    cfg = _cfg(args)
    out_root = Path(args.out) if args.out else RUNS_DIR / cfg["campaign"]["id"]
    tasks = expand_campaign(cfg, out_root)
    for t in tasks:
        if t["arm"] != "hpa":
            prepare_forecaster(t["cfg"], scenario_spec(t["cfg"], t["scenario"]))
    if not run_preflight(cfg, tasks, out_root):
        raise SystemExit(1)


def cmd_k8s_campaign(args):
    from agent.orchestrator import run_k8s_campaign
    from eval.report import evaluate

    cfg = _cfg(args)
    run_k8s_campaign(cfg, args.out, preflight=not args.skip_preflight)
    evaluate(Path(args.out) if args.out else RUNS_DIR / cfg["campaign"]["id"])


def cmd_serve(args):
    """Boucle continue (pod agent ou hôte) — pas d'orchestration d'expérience."""
    from agent.actuator import K8sActuator
    from agent.capacity import CapacityModel
    from agent.collector import PrometheusCollector
    from agent.controllers import make_controller
    from agent.guard import Guard
    from agent.journal import Journal
    from agent.loop import ControlLoop
    from agent.orchestrator import prepare_forecaster
    from agent.telemetry import Telemetry
    from loadgen.profiles import scenario_spec

    cfg = _cfg(args)
    step = cfg["control"]["dt_s"]
    fc = ctl = None
    if args.arm != "hpa":
        fc = prepare_forecaster(cfg, scenario_spec(cfg, args.scenario))
        ctl = make_controller(cfg, CapacityModel.from_config(cfg))
    tele = Telemetry()
    tele.serve(int(cfg["k8s"]["agent_metrics_port"]), max_silence_s=4 * step)
    loop = ControlLoop(cfg, args.arm, PrometheusCollector(cfg, in_cluster=args.in_cluster),
                       K8sActuator(cfg["k8s"]["namespace"], in_cluster=args.in_cluster), Guard(cfg, args.arm), fc, ctl,
                       telemetry=tele, journal=Journal())
    print(f"Agent ({args.arm}) démarré : cycle toutes les {step} s, /metrics sur :{cfg['k8s']['agent_metrics_port']}",
          flush=True)
    t0 = time.monotonic()
    i = 0
    while True:
        i += 1
        time.sleep(max(0.0, t0 + i * step - time.monotonic()))
        decisions = loop.step(float(i * step))
        print(f"t={i * step:6d}s mode={loop.mode:<8} " + " ".join(f"{d.service[:10]}={d.r_final}({d.rule})"
                                                                    for d in decisions), flush=True)
        if len(loop.journal.samples) > 5000:                  # pas d'accumulation mémoire illimitée
            loop.journal = Journal()


def cmd_deploy_agent(args):
    from agent import infra

    infra.deploy_agent(_cfg(args), args.arm)


def cmd_repair_mesh(args):
    from agent import infra

    infra.restart_mesh(_cfg(args))


def cmd_demo(args):
    from agent.demo import default_demo_config, prepare_k8s_demo, run_demo, run_demo_k8s

    cfg = load_config(args.config or default_demo_config(args.k8s), args.set)
    if args.k8s:
        seed = args.seed if args.seed is not None else 3     # graine 3 : rafales ×4 puis ×8 dès 4 et 6 min
        if args.prepare:
            prepare_k8s_demo(cfg, args.scenario, args.minutes)
            return
        run_demo_k8s(cfg, args.scenario, seed, args.minutes, args.arm, open_browser=not args.no_open)
    else:
        run_demo(cfg, args.scenario, args.seed if args.seed is not None else 1, fast=args.fast,
                 open_figs=not args.no_open)


def cmd_fallback(args):
    from agent import infra

    infra.fallback_hpa(_cfg(args))


# ===================================================================== parseur
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m agent", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("sim", help="une exécution dans le simulateur")
    _add_common(p)
    p.add_argument("--scenario", "-s", default="S3", choices=["S1", "S2", "S3", "S4", "S5", "S6"])
    p.add_argument("--arm", "-a", default="hybride", choices=[*ARMS, "all"])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out")
    p.set_defaults(func=cmd_sim)

    p = sub.add_parser("campaign", help="campagne d'expériences (simulateur)")
    _add_common(p, "configs/campaign_sim.yaml")
    p.add_argument("--jobs", "-j", type=int, default=1, help="processus en parallèle")
    p.add_argument("--out")
    p.add_argument("--force", action="store_true", help="refaire les exécutions déjà terminées")
    p.add_argument("--no-eval", action="store_true")
    p.set_defaults(func=cmd_campaign)

    p = sub.add_parser("train", help="entraîne et évalue les prévisionnistes")
    _add_common(p)
    p.add_argument("--scenarios", nargs="+", default=["S1", "S2", "S3"])
    p.add_argument("--models", nargs="+", default=["naive", "gbm"])
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("train-rl", help="entraîne la politique PPO")
    _add_common(p)
    p.add_argument("--scenarios", nargs="+", default=["S1", "S2", "S3"])
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_train_rl)

    p = sub.add_parser("profile", help="profilage du modèle de capacité")
    _add_common(p)
    p.set_defaults(func=cmd_profile)

    p = sub.add_parser("evaluate", help="rapport d'une campagne")
    p.add_argument("campaign_dir")
    p.add_argument("--recompute", action="store_true")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("explain", help="explication des violations de SLO (M9)")
    _add_common(p)
    p.add_argument("run_dir")
    p.add_argument("--max", type=int, default=5)
    p.add_argument("--no-llm", action="store_true", help="explications à base de règles uniquement")
    p.set_defaults(func=cmd_explain)

    p = sub.add_parser("reproduce", help="rejoue une exécution (ENF-07)")
    p.add_argument("run_dir")
    p.set_defaults(func=cmd_reproduce)

    p = sub.add_parser("schema", help="schémas JSON des contrats")
    p.add_argument("--out", default="docs/schemas")
    p.set_defaults(func=cmd_schema)

    for name, fn, hlp in (("up", cmd_up, "déploie le banc kind"), ("down", cmd_down, "supprime le cluster kind"),
                          ("status", cmd_status, "état du banc"), ("fallback-hpa", cmd_fallback, "retour au HPA"),
                          ("repair-mesh", cmd_repair_mesh, "redémarre Linkerd et les pods (certificats expirés)")):
        p = sub.add_parser(name, help=hlp)
        _add_common(p, "configs/k8s.yaml")
        p.set_defaults(func=fn)

    p = sub.add_parser("run", help="une expérience sur le cluster réel")
    _add_common(p, "configs/k8s.yaml")
    p.add_argument("--scenario", "-s", default="S3")
    p.add_argument("--arm", "-a", default="hybride", choices=ARMS)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out")
    p.add_argument("--no-loadgen", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("k8s-campaign", help="campagne sur le cluster réel")
    _add_common(p, "configs/campaign_k8s_linkerd.yaml")
    p.add_argument("--out")
    p.add_argument("--skip-preflight", action="store_true", help="ne pas faire les vérifications (déconseillé)")
    p.set_defaults(func=cmd_k8s_campaign)

    p = sub.add_parser("preflight", help="vérifications avant une campagne sur cluster")
    _add_common(p, "configs/campaign_k8s_linkerd.yaml")
    p.add_argument("--out")
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("serve", help="boucle de l'agent en continu")
    _add_common(p, "configs/k8s.yaml")
    p.add_argument("--arm", default="hybride", choices=["ia", "hybride"])
    p.add_argument("--scenario", default="S1", help="famille de charge du prévisionniste")
    p.add_argument("--in-cluster", action="store_true")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("demo", help="démonstration commentée (simulateur, ou --k8s sur le vrai cluster)")
    p.add_argument("--config", "-c", default=None, help="configuration (défaut : quick.yaml, ou "
                   "campaign_k8s_linkerd.yaml avec --k8s)")
    p.add_argument("--set", action="append", default=[], metavar="CLE=VALEUR")
    p.add_argument("--k8s", action="store_true", help="exécution réelle sur le cluster kind (Grafana en direct)")
    p.add_argument("--scenario", "-s", default="S3", choices=["S1", "S2", "S3"])
    p.add_argument("--arm", "-a", default="hybride", choices=ARMS, help="bras piloté (--k8s)")
    p.add_argument("--seed", type=int, default=None, help="graine (défaut : 1, ou 3 avec --k8s)")
    p.add_argument("--minutes", type=int, default=8, help="durée de la charge réelle (--k8s)")
    p.add_argument("--prepare", action="store_true", help="--k8s : entraîne à l'avance le prévisionniste de la démo")
    p.add_argument("--fast", action="store_true", help="sans pauses (répétition, tests)")
    p.add_argument("--no-open", action="store_true", help="ne pas ouvrir les figures / le navigateur")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("deploy-agent", help="déploie l'agent dans le cluster")
    _add_common(p, "configs/k8s.yaml")
    p.add_argument("--arm", default="hybride", choices=["ia", "hybride"])
    p.set_defaults(func=cmd_deploy_agent)
    return ap


def _safe_console() -> None:
    """Sortie redirigée vers un fichier sous Windows (cp1252) : un caractère non représentable
    (≈, █ de k6...) ne doit jamais interrompre une campagne de plusieurs heures."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass


def main(argv: list[str] | None = None) -> None:
    _safe_console()
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s : %(message)s")
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
