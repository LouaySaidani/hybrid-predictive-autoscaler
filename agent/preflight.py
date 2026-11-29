"""Vérifications avant une campagne sur cluster (plusieurs heures, sans surveillance).

``python -m agent preflight -c configs/campaign_k8s_linkerd.yaml`` les exécute seules ;
``k8s-campaign`` les exécute toujours au démarrage et s'arrête si l'une est BLOQUANTE.
"""
from __future__ import annotations

import json
import shutil
import socket
import time
from pathlib import Path

from agent.config import RUNS_DIR, capacity_path, mesh_of, services_of

OK, WARN, FAIL = "OK", "ATTENTION", "BLOQUANT"


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("0.0.0.0", port))
            return True
        except OSError:
            return False


def _http_ok(url: str, timeout: float = 5.0) -> tuple[bool, str]:
    import requests

    try:
        r = requests.get(url, timeout=timeout)
        return r.status_code < 400, f"HTTP {r.status_code}"
    except Exception as exc:  # noqa: BLE001
        return False, type(exc).__name__


def check_power() -> list[tuple[str, str]]:
    from agent.power import on_battery

    out = []
    bat = on_battery()
    if bat:
        out.append((FAIL, "poste sur BATTERIE : brancher le chargeur (une campagne dure ≈ 9 h)"))
    elif bat is False:
        out.append((OK, "poste sur secteur"))
    out.append((WARN, "ne pas fermer le capot ni appuyer sur le bouton d'alimentation : la mise en veille "
                      "automatique est bloquée par la campagne, pas la veille demandée"))
    return out


def check_cluster(cfg: dict) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    tools = ["kubectl", "k6"] + (["docker"] if shutil.which("docker") else [])
    missing = [t for t in tools if shutil.which(t) is None]
    out.append((FAIL, f"outils absents du PATH : {', '.join(missing)}") if missing else (OK, "kubectl et k6 présents"))
    if missing:
        return out
    try:
        from kubernetes import client, config as kconfig

        kconfig.load_kube_config()
        core, apps = client.CoreV1Api(), client.AppsV1Api()
        nodes = core.list_node(_request_timeout=10).items
        ready = [n.metadata.name for n in nodes
                 if any(c.type == "Ready" and c.status == "True" for c in n.status.conditions or [])]
        out.append((OK, f"cluster joignable, nœud(s) prêt(s) : {', '.join(ready)}") if ready else
                   (FAIL, "aucun nœud Ready (Docker Desktop démarré ? cluster kind créé : python -m agent up)"))
    except Exception as exc:  # noqa: BLE001
        out.append((FAIL, f"cluster injoignable ({type(exc).__name__}) : démarrer Docker Desktop puis "
                          "python -m agent up"))
        return out
    ns = cfg["k8s"]["namespace"]
    bad = []
    for s in services_of(cfg):
        try:
            d = apps.read_namespaced_deployment(s["name"], ns, _request_timeout=10)
            if (d.status.ready_replicas or 0) < 1:
                bad.append(s["name"])
        except Exception:  # noqa: BLE001
            bad.append(s["name"])
    out.append((FAIL, f"déploiements sans pod prêt : {', '.join(bad)}") if bad else
               (OK, f"{len(services_of(cfg))} services pilotés déployés dans {ns}"))
    if mesh_of(cfg) == "linkerd":
        try:
            pods = core.list_namespaced_pod(ns, _request_timeout=10).items
            names = {s["name"] for s in services_of(cfg)}
            # proxy en conteneur classique, ou en « sidecar natif » (initContainer, Linkerd récent)
            no_proxy = sorted({p.metadata.name.rsplit("-", 2)[0] for p in pods
                               if p.metadata.name.rsplit("-", 2)[0] in names and p.status.phase == "Running"
                               and not any(c.name == "linkerd-proxy"
                                           for c in (p.spec.containers or []) + (p.spec.init_containers or []))})
            ld = apps.list_namespaced_deployment("linkerd", _request_timeout=10).items
            ld_bad = [d.metadata.name for d in ld if (d.status.ready_replicas or 0) < (d.spec.replicas or 0)]
            if not ld:
                out.append((FAIL, "Linkerd absent du cluster (python -m agent up)"))
            elif ld_bad:
                out.append((FAIL, f"plan de contrôle Linkerd non prêt : {', '.join(ld_bad)}"))
            elif no_proxy:
                out.append((FAIL, f"pods sans proxy Linkerd : {', '.join(no_proxy)} "
                                  f"(kubectl rollout restart deployment -n {ns})"))
            else:
                out.append((OK, "Linkerd prêt, proxy injecté dans tous les pods pilotés"))
        except Exception as exc:  # noqa: BLE001
            out.append((FAIL, f"vérification Linkerd impossible : {exc}"))
    return out


def check_endpoints(cfg: dict, ports: bool = True) -> list[tuple[str, str]]:
    out = []
    k = cfg["k8s"]
    ok, msg = _http_ok(f"{k['prometheus_url']}/-/ready")
    out.append((OK, f"Prometheus prêt ({k['prometheus_url']})") if ok else
               (FAIL, f"Prometheus injoignable ({msg}) : {k['prometheus_url']}"))
    ok2, msg2 = _http_ok(k["frontend_url"], timeout=10)
    hint = (" ; après une veille > 24 h, les certificats des proxys Linkerd ont expiré : "
            "python -m agent repair-mesh") if mesh_of(cfg) == "linkerd" else ""
    out.append((OK, f"Online Boutique répond ({k['frontend_url']})") if ok2 else
               (FAIL, f"Online Boutique ne répond pas ({msg2}) : {k['frontend_url']}{hint}"))
    for name, port in ((("pont k6", k["loadgen_metrics_port"]), ("métriques agent", k["agent_metrics_port"]))
                       if ports else ()):
        out.append((OK, f"port {port} libre ({name})") if _port_free(int(port)) else
                   (FAIL, f"port {port} déjà utilisé ({name}) : une autre campagne ou exécution tourne-t-elle ?"))
    if ok:
        try:
            from agent.collector import PrometheusCollector

            snap = PrometheusCollector(cfg).snapshot(0.0)
            missing = [n for n, s in snap.services.items() if s.cpu_m is None]
            out.append((FAIL, f"pas de métrique CPU pour : {', '.join(missing)} (cAdvisor / scrape Prometheus)")
                       if missing else (OK, "métriques CPU présentes pour tous les services"))
        except Exception as exc:  # noqa: BLE001
            out.append((FAIL, f"collecte Prometheus impossible : {exc}"))
    return out


def check_models(cfg: dict, tasks: list[dict]) -> list[tuple[str, str]]:
    """Modèle de capacité, prévisionnistes entraînés et latence de décision mesurée."""
    import numpy as np

    from agent.capacity import CapacityModel
    from agent.contracts import MetricSnapshot, ServiceMetrics
    from agent.controllers import make_controller
    from agent.orchestrator import prepare_forecaster
    from loadgen.profiles import scenario_spec

    out = []
    path = capacity_path(cfg)
    if path is None or not path.exists():
        out.append((FAIL, f"modèle de capacité absent : {path} (python -m agent profile -c configs/k8s.yaml)"))
    else:
        import yaml

        est = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        names = {s["name"] for s in est.get("services", [])}
        miss = [s["name"] for s in services_of(cfg) if s["name"] not in names]
        mesh_file = est.get("mesh")
        if miss:
            out.append((FAIL, f"{path.name} : services absents {miss}"))
        elif mesh_file is not None and mesh_file != mesh_of(cfg):
            out.append((FAIL, f"{path.name} mesuré avec mesh={mesh_file}, campagne avec mesh={mesh_of(cfg)}"))
        else:
            out.append((OK, f"modèle de capacité {path.name} ({est.get('date', '?')})"))
    timeout_ms = float(cfg["control"]["decision_timeout_ms"])
    seen = set()
    for t in tasks:
        if t["arm"] == "hpa":
            continue
        spec = scenario_spec(t["cfg"], t["scenario"])
        if spec["name"] in seen:
            continue
        seen.add(spec["name"])
        try:
            fc = prepare_forecaster(t["cfg"], spec, verbose=True).fresh_copy()
            fc.warmup()
            ctl = make_controller(t["cfg"], CapacityModel.from_config(t["cfg"]))
            rng = np.random.default_rng(0)
            hist = list(np.abs(rng.normal(20, 5, int(cfg["control"]["history_steps"]))))
            svcs = {s["name"]: ServiceMetrics(name=s["name"], cpu_m=50.0, cpu_request_m=s["cpu_request_m"],
                                              replicas_ready=2, replicas_desired=2) for s in services_of(cfg)}
            lat = []
            for i in range(15):
                snap = MetricSnapshot(t=15.0 * (i + 1), step_s=int(cfg["control"]["dt_s"]), load_rps=hist[-1],
                                      load_history=hist, services=svcs)
                t0 = time.perf_counter()
                ctl.propose(snap, fc.predict(snap))
                lat.append((time.perf_counter() - t0) * 1000)
                hist = hist[1:] + [float(abs(rng.normal(20, 5)))]
            worst = max(lat)
            level = OK if worst < 0.3 * timeout_ms else (WARN if worst < 0.6 * timeout_ms else FAIL)
            out.append((level, f"prévision+contrôle {spec['name']} : médiane {np.median(lat):.0f} ms, max {worst:.0f} ms "
                               f"(délai {timeout_ms:.0f} ms)"))
        except Exception as exc:  # noqa: BLE001
            out.append((FAIL, f"prévisionniste/contrôleur {spec['name']} : {exc}"))
    return out


def check_disk_and_plan(cfg: dict, tasks: list[dict], out_root: Path) -> list[tuple[str, str]]:
    from loadgen.profiles import scenario_spec

    out = []
    free_gb = shutil.disk_usage(RUNS_DIR if RUNS_DIR.exists() else Path.cwd()).free / 1e9
    out.append((OK, f"espace disque libre : {free_gb:.0f} Go") if free_gb > 3 else
               (FAIL, f"espace disque insuffisant : {free_gb:.1f} Go (≥ 3 Go)"))
    todo = [t for t in tasks if not (Path(t["run_dir"]) / "summary.json").exists()]
    secs = 0
    for t in todo:
        spec = scenario_spec(t["cfg"], t["scenario"])
        secs += int(cfg["experiment"]["warmup_s"]) + int(spec["duration_s"]) + int(cfg["experiment"]["pause_s"]) + 60
    out.append((OK, f"{len(tasks)} exécutions, {len(tasks) - len(todo)} déjà faites, {len(todo)} à faire : "
                    f"≈ {secs / 3600:.1f} h (+ ≈ 30 min par reprise éventuelle) -> {out_root}"))
    if "OneDrive" in str(RUNS_DIR):
        out.append((WARN, "le dossier runs/ est dans OneDrive : suspendre la synchronisation pendant la campagne "
                          "(icône OneDrive > Suspendre > 24 h) pour éviter la contention CPU/disque"))
    return out


def run_preflight(cfg: dict, tasks: list[dict], out_root: Path) -> bool:
    print("=== Vérifications avant campagne ===", flush=True)
    results: list[tuple[str, str]] = []
    for fn in (lambda: check_power(), lambda: check_cluster(cfg), lambda: check_endpoints(cfg),
               lambda: check_models(cfg, tasks), lambda: check_disk_and_plan(cfg, tasks, out_root)):
        try:
            res = fn()
        except Exception as exc:  # noqa: BLE001
            res = [(FAIL, f"vérification en échec : {exc}")]
        for level, msg in res:
            print(f"  [{level:<9}] {msg}", flush=True)
        results += res
    n_fail = sum(1 for lv, _ in results if lv == FAIL)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "preflight.json").write_text(json.dumps(
        {"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "resultats": [{"niveau": lv, "message": m} for lv, m in results]},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== {'PRÊT' if n_fail == 0 else f'{n_fail} problème(s) BLOQUANT(S) : campagne non lancée'} ===",
          flush=True)
    return n_fail == 0
