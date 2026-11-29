"""Démonstration commentée du projet (soutenance) : ``python -m agent demo``.

Simulateur (≈ 2-3 min, sans cluster) :
  1. le problème : profil de rafales S3 ;
  2. l'agent hybride en direct, pas par pas : charge, prévision, proposition de l'IA,
     plancher HPA, décision finale, règle du garde-fou, avec une panne injectée du
     prévisionniste (mode DÉGRADÉ, puis retour en NOMINAL) ;
  3. les trois bras (HPA, IA seule, hybride) sur la même charge : tableau et figure ;
  4. rappel des résultats mesurés sur le vrai cluster (campagne Linkerd).

Cluster (``--k8s``, ≈ 10 min) : ouvre Grafana et Online Boutique, puis une exécution
hybride réelle, raccourcie, pilote les 6 services pendant que k6 envoie la charge.
"""
from __future__ import annotations

import os
import sys
import time
import webbrowser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from agent.config import ROOT, RUNS_DIR, set_dotted

# ------------------------------------------------------------------ affichage
_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
if _COLOR and sys.platform == "win32":
    os.system("")                                      # active les séquences ANSI de la console Windows
_C = dict(gris="90", rouge="91", vert="92", jaune="93", bleu="94", violet="95", cyan="96", gras="1")


def c(text, color: str) -> str:
    return f"\033[{_C[color]}m{text}\033[0m" if _COLOR else str(text)


RULE_COLOR = dict(IA="bleu", PLANCHER="jaune", HYSTERESIS="violet", REFROID="violet", LIMITE="cyan",
                  DEGRADE="rouge", GEL="rouge")
MODE_COLOR = dict(NOMINAL="vert", DEGRADE="rouge", SECURITE="rouge")
BARS = "▁▂▃▄▅▆▇█"
ARM_LABELS = {"hpa": "HPA classique", "ia": "IA seule", "hybride": "Hybride"}


def title(n: int | str, text: str) -> None:
    print("\n" + c("═" * 78, "gris"))
    print(c(f" {n}. {text}" if n != "" else f" {text}", "gras"))
    print(c("═" * 78, "gris"))


def sparkline(values, width: int = 72) -> str:
    import numpy as np

    v = np.asarray(values, dtype=float)
    chunks = np.array_split(v, width)
    m = np.array([ch.mean() for ch in chunks if len(ch)])
    lo, hi = m.min(), m.max()
    idx = ((m - lo) / max(hi - lo, 1e-9) * (len(BARS) - 1)).round().astype(int)
    return "".join(BARS[i] for i in idx)


def bar(value: float, vmax: float, width: int = 24) -> str:
    n = int(round(width * value / vmax)) if vmax > 0 else 0
    return "█" * n + "·" * (width - n)


def pause(fast: bool, s: float) -> None:
    if not fast:
        time.sleep(s)


def _open(path: Path) -> None:
    try:
        if sys.platform == "win32":
            os.startfile(str(path))                    # noqa: S606 - ouverture locale d'une figure
        else:
            webbrowser.open(path.resolve().as_uri())
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------ simulateur
def _background_run(args):
    from agent.orchestrator import run_sim_experiment

    cfg, scenario, arm, seed, run_dir = args
    return run_sim_experiment(cfg, scenario, arm, seed, run_dir, label="demo")


def run_demo(cfg: dict, scenario: str = "S3", seed: int = 1, fast: bool = False, open_figs: bool = True,
             out: str | Path | None = None) -> Path:
    import pandas as pd

    from agent.orchestrator import prepare_forecaster, run_sim_experiment
    from loadgen.profiles import scenario_profile, scenario_spec

    out = Path(out) if out else RUNS_DIR / "demo"
    out.mkdir(parents=True, exist_ok=True)
    spec = scenario_spec(cfg, scenario)
    step = int(cfg["control"]["dt_s"])
    warm = int(cfg["experiment"]["warmup_s"])
    total = warm + int(spec["duration_s"])
    fault = (warm + int(0.78 * spec["duration_s"]) // step * step, warm + int(0.78 * spec["duration_s"]) // step * step
             + 8 * step)
    cfg_h = set_dotted(cfg, "faults", [dict(type="forecaster_error", start_s=fault[0], end_s=fault[1])])

    print(c("\n  Projet 8 — Agent hybride d'autoscaling de microservices", "gras"))
    print("  « L'IA propose, le garde-fou dispose » — prévision probabiliste + MPC + plancher HPA")

    # 1) le problème
    title(1, f"Le problème : la charge du scénario {scenario} ({spec.get('description', spec['kind'])})")
    prof = scenario_profile(spec, seed, 0, total)
    print(f"  charge (req/s) sur {total // 60} min, de {prof.min():.0f} à {prof.max():.0f} req/s :\n")
    print("  " + c(sparkline(prof[warm:]), "cyan"))
    print("\n  Le HPA réagit au CPU déjà consommé, puis un pod met 6 à 26 s à devenir prêt (mesuré) :")
    print("  les renforts arrivent après le début de la rafale. L'agent doit anticiper sans sur-payer,")
    print("  et ne jamais faire moins bien que le HPA (invariant r_final ≥ r_HPA).")
    pause(fast, 2)

    # les bras HPA et IA seule tournent en arrière-plan pendant la démonstration en direct
    print(c("\n  (prévisionniste : chargement depuis le cache models/, ou entraînement ≈ 1 min)", "gris"))
    fc = prepare_forecaster(cfg, spec)
    pool = ProcessPoolExecutor(max_workers=2)
    futures = {arm: pool.submit(_background_run, (cfg, scenario, arm, seed, out / f"demo__{scenario}__{arm}__s{seed}"))
               for arm in ("hpa", "ia")}

    # 2) l'agent hybride en direct
    title(2, "L'agent hybride en direct (service frontend, un cycle toutes les 15 s)")
    print("  t       charge   q0,9 (+15 s)     IA propose  plancher HPA  ⇒ décision  règle        mode      p95")
    print(c("  " + "─" * 100, "gris"))
    state = dict(last_mode="NOMINAL", n=0)

    def on_step(loop, decisions, cluster):
        state["n"] += 1
        t = cluster.t
        d = next((x for x in decisions if x.service == "frontend"), None)
        smp = loop.journal.samples[-1] if loop.journal.samples else {}
        lam = smp.get("debit_rps")
        p95 = smp.get("p95_ms")
        q09 = None
        fcs = [f for f in loop.journal.forecasts[-200:]
               if f["ts_origine"] == t and f["quantile"] == 0.9 and f["horizon_k"] == 1]
        if fcs:
            q09 = fcs[0]["valeur_rps"]                                # quantile 0,9 au pas suivant (+15 s)
        mode = loop.mode
        event = mode != state["last_mode"]
        state["last_mode"] = mode
        interesting = event or (d is not None and d.r_final != d.r_current) or state["n"] % 4 == 0
        if d is None or t <= warm - step or not interesting:
            return
        prop = "—" if d.r_proposed is None else str(d.r_proposed)
        line = (f"  {int(t // 60):3d}:{int(t % 60):02d}  {lam if lam is not None else float('nan'):6.1f}   "
                f"{(f'{q09:6.1f}' if q09 is not None else '     —'):>14}   {prop:>10}  {d.r_hpa:>12}  "
                f"⇒ {c(f'{d.r_final:>2}', 'gras')}"
                f"{c(' ↑', 'vert') if d.r_final > d.r_current else c(' ↓', 'jaune') if d.r_final < d.r_current else '  '}"
                f"      {c(f'{d.rule:<11}', RULE_COLOR.get(d.rule, 'gris'))}  {c(f'{mode:<8}', MODE_COLOR.get(mode, 'gris'))}"
                f"  {('%5.0f ms' % p95) if p95 is not None else '     —'}")
        print(line, flush=True)
        if event:
            if mode == "DEGRADE":
                print(c("         ⚠ panne injectée du prévisionniste : l'IA ne propose plus rien,"
                        " le plancher HPA prend le relais", "rouge"))
            elif mode == "NOMINAL":
                print(c("         ✓ 3 cycles corrects : retour en mode NOMINAL", "vert"))
        pause(fast, 0.06)

    s_h = run_sim_experiment(cfg_h, scenario, "hybride", seed, out / f"demo__{scenario}__hybride__s{seed}",
                             label="demo", forecaster=fc, on_step=on_step)
    print(c("  " + "─" * 100, "gris"))
    print(f"  Invariant ENF-04 (r_final ≥ r_HPA) : {c(str(s_h.get('invariant_violations', 0)) + ' violation', 'vert')}"
          f" sur {s_h.get('windows', 0) * 4 * 6} décisions ; latence de décision p99 : "
          f"{s_h.get('decision_ms_p99', 0):.0f} ms (borne 1000 ms).")
    pause(fast, 2)

    # 3) les trois bras
    title(3, "Trois stratégies sur exactement la même charge")
    print("  (HPA et IA seule ont tourné en arrière-plan pendant l'étape 2)")
    res = {"hybride": s_h}
    for arm, f in futures.items():
        res[arm] = f.result()
    pool.shutdown()
    vmax = max(max(r["violations"] for r in res.values()), 1)
    cmax = max(r["replica_hours"] for r in res.values())
    print(f"\n  {'Bras':<14} {'violations SLO (fenêtres 1 min)':<36} {'coût (réplicas-heures)':<32} inversions/h")
    for arm in ("hpa", "ia", "hybride"):
        r = res[arm]
        col = dict(hpa="gris", ia="jaune", hybride="bleu")[arm]
        print(f"  {c(f'{ARM_LABELS[arm]:<14}', col)} {c(bar(r['violations'], vmax, 20), col)} {r['violations']:>4}"
              f"         {c(bar(r['replica_hours'], cmax, 16), col)} {r['replica_hours']:6.2f}"
              f"        {r['inversions_per_hour']:5.1f}")
    h, y = res["hpa"], res["hybride"]
    red = (1 - y["violations"] / h["violations"]) * 100 if h["violations"] else float("nan")
    over = (y["replica_hours"] / h["replica_hours"] - 1) * 100
    print(f"\n  Hybride vs HPA : violations {'%+.0f %%' % -red if red == red else 'HPA sans violation'},"
          f" coût {over:+.1f} %. (Une graine : la campagne utilise 3 à 5 graines et des IC bootstrap.)")
    df = pd.DataFrame([dict(v, label="demo") for v in res.values()])
    from eval import figures

    fig = figures.fig_response(out, df, out, scenario, seed)
    if fig is not None:
        print(f"  Figure : {fig}")
        if open_figs:
            _open(fig)
    pause(fast, 2)

    # 4) résultats réels
    title(4, "Sur le vrai cluster (kind + Linkerd + Online Boutique, 18 exécutions)")
    agg = ROOT / "runs" / "campagne-k8s-linkerd" / "rapport" / "agregats.csv"
    if agg.exists():
        a = pd.read_csv(agg)
        print(f"  {'Scénario':<9} {'Bras':<14} {'violations':>10} {'réplicas-h':>11} {'p95 (ms)':>9} {'inversions/h':>13}")
        for _, r in a.sort_values(["scenario", "arm"]).iterrows():
            print(f"  {r.scenario:<9} {ARM_LABELS.get(r.arm, r.arm):<14} {r.violations:>10.0f} {r.replica_hours:>11.2f}"
                  f" {r.p95_ms:>9.0f} {r.inversions_per_hour:>13.1f}")
        print("\n  Rapport : runs/campagne-k8s-linkerd/rapport/resultats.md ; captures : docs/images/")
    else:
        print("  (campagne cluster absente : python -m agent k8s-campaign)")
    print(c("\n  Fin de la démonstration. Sorties : ", "gras") + str(out))
    return out


# ------------------------------------------------------------------ cluster réel
def run_demo_k8s(cfg: dict, scenario: str = "S3", seed: int = 1, minutes: int = 8, arm: str = "hybride",
                 open_browser: bool = True) -> None:
    from agent.orchestrator import RunInvalid, _cluster_healthy, run_k8s_experiment
    from agent.power import keep_awake

    title("", "Démonstration sur le vrai cluster kind (Online Boutique + Linkerd)")
    if not _cluster_healthy(cfg):
        raise SystemExit("Banc indisponible : python -m agent up (ou repair-mesh si le frontend renvoie 500).")
    graf = ("http://localhost:3000/d/projet8/projet-8?orgId=1&refresh=5s&from=now-15m&to=now")
    print(f"  Grafana         : {graf}\n  Online Boutique : {cfg['k8s']['frontend_url']}")
    if open_browser:
        webbrowser.open(graf)
        webbrowser.open(cfg["k8s"]["frontend_url"])
    cfg = demo_k8s_config(cfg, scenario, minutes)
    out = RUNS_DIR / "demo-k8s" / f"{scenario}__{arm}__{time.strftime('%Y%m%d-%H%M%S')}"
    print(f"\n  k6 rejoue {scenario} pendant {minutes} min (+ 2 min d'échauffement) ; l'agent « {arm} » pilote "
          "les 6 services.\n  Une ligne toutes les minutes ; suivre les courbes en direct dans Grafana.\n")
    with keep_awake():
        try:
            s = run_k8s_experiment(cfg, scenario, arm, seed, out, label="demo", strict_power=False)
        except RunInvalid as exc:
            print(c(f"\n  Exécution non exploitable : {exc}", "rouge"))
            return
    print(c("\n  Résultat de l'exécution réelle", "gras"))
    for k in ("violations", "windows", "p95_ms", "p99_ms", "replica_hours", "inversions_per_hour",
              "decision_ms_p99", "invariant_violations"):
        if s.get(k) is not None:
            v = s[k]
            print(f"   {k:<22} {v:.2f}" if isinstance(v, float) else f"   {k:<22} {v}")
    print(f"\n  Sorties : {out}")


def demo_k8s_config(cfg: dict, scenario: str, minutes: int) -> dict:
    """Charge raccourcie pour la démo. Pour S3, des rafales ×4 puis ×8 dès les premières minutes : dans le
    profil de la campagne, la première rafale (×2) n'arrive qu'à 6 min et la ×8 à 18 min. Ce profil a son
    propre prévisionniste (entraîné au premier lancement, puis en cache dans models/)."""
    cfg = set_dotted(cfg, f"scenarios.{scenario}.duration_s", int(minutes * 60))
    if scenario == "S3":
        cfg = set_dotted(cfg, "scenarios.S3.first_s", 240)
        cfg = set_dotted(cfg, "scenarios.S3.interval_s", 210)
        cfg = set_dotted(cfg, "scenarios.S3.amplitudes", [4, 8])
    return cfg


def prepare_k8s_demo(cfg: dict, scenario: str = "S3", minutes: int = 8) -> None:
    """Entraîne à l'avance le prévisionniste de la démo cluster (à lancer la veille)."""
    from agent.orchestrator import prepare_forecaster
    from loadgen.profiles import scenario_spec

    cfg = demo_k8s_config(cfg, scenario, minutes)
    prepare_forecaster(cfg, scenario_spec(cfg, scenario))
    print("Prévisionniste de la démo cluster prêt (cache models/).")


def default_demo_config(k8s: bool) -> Path:
    return ROOT / "configs" / ("campaign_k8s_linkerd.yaml" if k8s else "quick.yaml")
