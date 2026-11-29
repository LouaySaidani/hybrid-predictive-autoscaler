"""Module M1 — banc d'essai : déploiement en une commande (EF-01) et utilitaires cluster.

Fonctionne sous Linux, macOS et Windows (Docker Desktop / WSL2) : seules les
commandes ``docker``, ``kind`` et ``kubectl`` sont appelées.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import yaml

from agent.config import ROOT, services_of

log = logging.getLogger("agent.infra")

DEPLOY = ROOT / "deploy"
BOUTIQUE_VERSION = "v0.10.1"
BOUTIQUE_URL = ("https://raw.githubusercontent.com/GoogleCloudPlatform/microservices-demo/"
                f"{BOUTIQUE_VERSION}/release/kubernetes-manifests.yaml")
METRICS_SERVER_URL = "https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.7.2/components.yaml"


def sh(*cmd: str, check: bool = True, capture: bool = False, input_text: str | None = None) -> str:
    print("  $", " ".join(cmd), flush=True)
    res = subprocess.run(list(cmd), check=False, text=True, input=input_text,
                         capture_output=capture)
    if check and res.returncode != 0:
        raise RuntimeError(f"échec de la commande ({res.returncode}) : {' '.join(cmd)}\n{res.stderr or ''}")
    return res.stdout if capture else ""


def require(*tools: str) -> None:
    missing = [t for t in tools if shutil.which(t) is None]
    if missing:
        raise SystemExit(f"Outils manquants : {', '.join(missing)} (voir README, section Installation).")


def kubectl_apply_text(text: str, namespace: str | None = None) -> None:
    cmd = ["kubectl", "apply", "-f", "-"]
    if namespace:
        cmd += ["-n", namespace]
    sh(*cmd, input_text=text)


def _download(url: str) -> str:
    cache = ROOT / "deploy" / ".cache"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / url.rsplit("/", 1)[-1].replace("components", "metrics-server")
    if not path.exists():
        print(f"  téléchargement {url}", flush=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            path.write_bytes(r.read())
    return path.read_text(encoding="utf-8")


def host_target(port: int) -> str:
    """Adresse de l'hôte vue depuis les pods (cible de scrape Prometheus)."""
    if sys.platform.startswith("linux") and not os.environ.get("WSL_DISTRO_NAME"):
        gw = sh("docker", "network", "inspect", "kind", "-f", "{{(index .IPAM.Config 0).Gateway}}",
                capture=True, check=False).strip()
        return f"{gw or '172.18.0.1'}:{port}"
    return f"host.docker.internal:{port}"


# ======================================================================= up
def up(cfg: dict) -> None:
    require("docker", "kind", "kubectl")
    name = cfg["k8s"]["kind_cluster"]
    clusters = sh("kind", "get", "clusters", capture=True, check=False).split()
    if name not in clusters:
        sh("kind", "create", "cluster", "--name", name, "--config", str(DEPLOY / "kind-config.yaml"), "--wait", "120s")
    sh("kubectl", "apply", "-f", str(DEPLOY / "namespaces.yaml"))
    restart = install_mesh(cfg)          # avant Online Boutique : les pods naissent avec leur proxy
    # Online Boutique, sans son générateur de charge intégré (k6 tourne hors cluster)
    docs = [d for d in yaml.safe_load_all(_download(BOUTIQUE_URL)) if d]
    docs = [d for d in docs if not (d.get("metadata", {}).get("name") == "loadgenerator")]
    for d in docs:
        if d.get("kind") == "Service" and d["metadata"]["name"] == "frontend-external":
            d["spec"]["type"] = "NodePort"
            d["spec"]["ports"][0]["nodePort"] = 30080
    kubectl_apply_text(yaml.safe_dump_all(docs), cfg["k8s"]["namespace"])
    if restart:                          # pods déjà présents sans proxy : on les recrée
        sh("kubectl", "rollout", "restart", "deployment", "-n", cfg["k8s"]["namespace"])
    # metrics-server (requis par le vrai HPA) ; kind : certificats kubelet auto-signés
    ms = [d for d in yaml.safe_load_all(_download(METRICS_SERVER_URL)) if d]
    for d in ms:
        if d.get("kind") == "Deployment":
            args = d["spec"]["template"]["spec"]["containers"][0]["args"]
            if "--kubelet-insecure-tls" not in args:
                args.append("--kubelet-insecure-tls")
    kubectl_apply_text(yaml.safe_dump_all(ms))
    # supervision : Prometheus, kube-state-metrics, Grafana
    prom = (DEPLOY / "monitoring" / "prometheus.yaml").read_text(encoding="utf-8")
    prom = prom.replace("LOADGEN_TARGET", host_target(cfg["k8s"]["loadgen_metrics_port"]))
    prom = prom.replace("AGENT_HOST_TARGET", host_target(cfg["k8s"]["agent_metrics_port"]))
    kubectl_apply_text(prom)
    sh("kubectl", "apply", "-f", str(DEPLOY / "monitoring" / "kube-state-metrics.yaml"))
    if cfg["k8s"].get("grafana", True):                     # optionnel (≈ 150 Mo) : désactiver si la RAM manque
        sh("kubectl", "apply", "-f", str(DEPLOY / "monitoring" / "grafana.yaml"))
    sh("kubectl", "apply", "-f", str(DEPLOY / "agent" / "rbac.yaml"))
    print("Attente des déploiements (jusqu'à 10 min au premier lancement : téléchargement des images)...")
    for ns in (cfg["k8s"]["namespace"], "monitoring"):
        sh("kubectl", "wait", "--for=condition=Available", "deployment", "--all", "-n", ns, "--timeout=600s",
           check=False)
    sh("kubectl", "wait", "--for=condition=Available", "deployment/metrics-server", "-n", "kube-system",
       "--timeout=300s", check=False)
    if cfg["k8s"].get("grafana", True):
        import_grafana_dashboard()
    print(f"\nBanc prêt :\n  Online Boutique : {cfg['k8s']['frontend_url']}\n  Prometheus      : http://localhost:9090\n"
          "  Grafana         : http://localhost:3000")


def import_grafana_dashboard(url: str = "http://localhost:3000", retries: int = 12) -> bool:
    """Importe les tableaux de bord du projet : deploy/monitoring/grafana-dashboard*.json (uid « projet8 »,
    suivi en direct, et « projet8-bras », comparaison des trois bras sur des exécutions passées).

    Grafana est déployé avec le compte admin par défaut : poste local uniquement."""
    import requests

    files = sorted((DEPLOY / "monitoring").glob("grafana-dashboard*.json"))
    pending = {f: json.loads(f.read_text(encoding="utf-8")) for f in files}
    for _ in range(retries):
        for f, dash in list(pending.items()):
            try:
                r = requests.post(f"{url}/api/dashboards/db", auth=("admin", "admin"),
                                  json={"dashboard": dash, "overwrite": True}, timeout=10)
                if r.ok:
                    print(f"  tableau de bord Grafana : {url}/d/{dash['uid']}")
                    del pending[f]
            except requests.RequestException:
                pass
        if not pending:
            return True
        time.sleep(10)
    log.warning("import Grafana impossible : %s", ", ".join(f.name for f in pending))
    return False


# ================================================================= Linkerd
def linkerd_bin() -> str:
    """CLI Linkerd : dans le PATH, ou à l'emplacement du script d'installation officiel."""
    found = shutil.which("linkerd")
    if found:
        return found
    home = Path.home()
    for p in (home / "linkerd.exe", home / ".linkerd2" / "bin" / "linkerd.exe", home / ".linkerd2" / "bin" / "linkerd"):
        if p.exists():
            return str(p)
    raise SystemExit("CLI Linkerd introuvable (voir README, section Installation), "
                     "ou désactivez le mesh : --set k8s.mesh=none")


def install_mesh(cfg: dict) -> bool:
    """Installe Linkerd (si absent) et active l'injection du proxy dans le namespace piloté.

    Renvoie True si les pods déjà présents doivent être recréés pour recevoir leur proxy."""
    from agent.config import mesh_of

    if mesh_of(cfg) == "none":
        return False
    k = cfg["k8s"]
    ln = linkerd_bin()
    installed = sh("kubectl", "get", "deployment", "linkerd-destination", "-n", "linkerd", "--ignore-not-found",
                   "-o", "name", capture=True, check=False).strip()
    if not installed:
        print("Installation de Linkerd (service mesh : répartition des requêtes gRPC)...", flush=True)
        sh("kubectl", "apply", "--server-side", "-f",
           f"https://github.com/kubernetes-sigs/gateway-api/releases/download/{k['gateway_api_version']}/"
           "standard-install.yaml")
        kubectl_apply_text(sh(ln, "install", "--crds", capture=True))
        kubectl_apply_text(sh(ln, "install", capture=True))
        sh(ln, "check", "--wait", "5m")
    ns = k["namespace"]
    before = sh("kubectl", "get", "namespace", ns, "-o", "jsonpath={.metadata.annotations.linkerd\\.io/inject}",
                capture=True, check=False).strip()
    sh("kubectl", "annotate", "namespace", ns, "linkerd.io/inject=enabled",
       f"config.linkerd.io/proxy-cpu-request={k['linkerd_proxy_cpu_request']}", "--overwrite")
    pods = sh("kubectl", "get", "pods", "-n", ns, "-o", "name", capture=True, check=False).strip()
    return before != "enabled" and bool(pods)


def restart_mesh(cfg: dict) -> None:
    """Répare un mesh Linkerd bloqué : certificats des proxys expirés (validité 24 h) après une
    suspension du poste / de Docker de plus de 24 h. Un proxy dont le certificat a expiré ne peut
    plus le renouveler (le service d'identité refuse la connexion mTLS : « CertificateExpired ») ;
    redémarrer les pods leur fait obtenir un nouveau certificat."""
    from agent.config import mesh_of

    if mesh_of(cfg) == "none":
        print("Pas de service mesh configuré : rien à réparer.")
        return
    ns = cfg["k8s"]["namespace"]
    print("Redémarrage du plan de contrôle Linkerd...", flush=True)
    sh("kubectl", "rollout", "restart", "deployment", "-n", "linkerd")
    sh("kubectl", "rollout", "status", "deployment", "-n", "linkerd", "--timeout=300s", check=False)
    for s in services_of(cfg):              # moins de pods à recréer
        sh("kubectl", "scale", f"deployment/{s['name']}", "-n", ns, f"--replicas={s['r_min']}", check=False)
    print(f"Redémarrage des pods de {ns} (nouveaux certificats)...", flush=True)
    sh("kubectl", "rollout", "restart", "deployment", "-n", ns)
    sh("kubectl", "rollout", "status", "deployment", "-n", ns, "--timeout=600s", check=False)


def down(cfg: dict) -> None:
    require("kind")
    sh("kind", "delete", "cluster", "--name", cfg["k8s"]["kind_cluster"])


def status(cfg: dict) -> None:
    require("kubectl")
    for ns in (cfg["k8s"]["namespace"], "monitoring", "autoscaler"):
        sh("kubectl", "get", "deploy,hpa", "-n", ns, check=False)
    from agent.config import mesh_of

    if mesh_of(cfg) != "none":
        sh("kubectl", "get", "deploy", "-n", "linkerd", check=False)


# ===================================================================== HPA
def hpa_manifests(cfg: dict) -> str:
    docs = []
    target = int(round(cfg["hpa"]["target_util"] * 100))
    for s in services_of(cfg):
        docs.append({
            "apiVersion": "autoscaling/v2", "kind": "HorizontalPodAutoscaler",
            "metadata": {"name": s["name"], "namespace": cfg["k8s"]["namespace"],
                         "labels": {"app.kubernetes.io/part-of": "projet8"}},
            "spec": {"scaleTargetRef": {"apiVersion": "apps/v1", "kind": "Deployment", "name": s["name"]},
                     "minReplicas": s["r_min"], "maxReplicas": s["r_max"],
                     "metrics": [{"type": "Resource", "resource": {
                         "name": "cpu", "target": {"type": "Utilization", "averageUtilization": target}}}],
                     "behavior": {"scaleDown": {"stabilizationWindowSeconds": cfg["hpa"]["downscale_window_s"]}}},
        })
    return yaml.safe_dump_all(docs)


def apply_hpa(cfg: dict) -> None:
    kubectl_apply_text(hpa_manifests(cfg))


def delete_hpa(cfg: dict) -> None:
    sh("kubectl", "delete", "hpa", "-n", cfg["k8s"]["namespace"], "-l", "app.kubernetes.io/part-of=projet8",
       "--ignore-not-found", check=False)


def fallback_hpa(cfg: dict) -> None:
    """Commande de secours : arrêt de l'agent et retour au HPA classique."""
    sh("kubectl", "scale", "deployment/autoscaler-agent", "-n", "autoscaler", "--replicas=0", check=False)
    apply_hpa(cfg)
    print("HPA classique réactivé ; agent arrêté.")


# =================================================================== pods
def wait_ready(cfg: dict, timeout_s: int = 300) -> bool:
    from kubernetes import client, config as kconfig

    kconfig.load_kube_config()
    api = client.AppsV1Api()
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        ok = True
        for s in services_of(cfg):
            d = api.read_namespaced_deployment(s["name"], cfg["k8s"]["namespace"])
            if (d.status.ready_replicas or 0) != (d.spec.replicas or 0):
                ok = False
                break
        if ok:
            return True
        time.sleep(3)
    return False


def measure_start_delay(cfg: dict, name: str, target: int, timeout_s: int = 300) -> float:
    from kubernetes import client, config as kconfig

    kconfig.load_kube_config()
    api = client.AppsV1Api()
    ns = cfg["k8s"]["namespace"]
    t0 = time.time()
    api.patch_namespaced_deployment_scale(name, ns, {"spec": {"replicas": target}})
    while time.time() - t0 < timeout_s:
        if (api.read_namespaced_deployment(name, ns).status.ready_replicas or 0) >= target:
            return round(time.time() - t0, 1)
        time.sleep(1)
    return float(timeout_s)


# ==================================================================== k6
def start_loadgen(cfg: dict, profile_csv: Path, request_log: Path):
    """Lance k6 (loadgen/k6_boutique.js) et le pont Prometheus/journal (loadgen/k6_runner.py)."""
    require("k6")
    from loadgen.k6_runner import K6Load

    return K6Load(cfg["k8s"]["frontend_url"], profile_csv, request_log,
                  metrics_port=int(cfg["k8s"]["loadgen_metrics_port"]),
                  max_vus=cfg["k8s"].get("loadgen_max_vus"))


def stop_loadgen(load) -> None:
    load.stop()


def read_request_log(path: Path, epoch0: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import pandas as pd

    if not Path(path).exists():
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool)
    df = pd.read_csv(path)
    return (df["ts"].to_numpy() - epoch0, df["lat_ms"].to_numpy(dtype=float), df["err"].to_numpy(dtype=bool))


# ============================================================ agent in-cluster
def deploy_agent(cfg: dict, arm: str = "hybride") -> None:
    require("docker", "kind", "kubectl")
    from agent.orchestrator import prepare_forecaster
    from loadgen.profiles import scenario_spec

    prepare_forecaster(cfg, scenario_spec(cfg, "S1"))         # modèle embarqué dans l'image (models/)
    sh("docker", "build", "-t", "projet8-agent:latest", str(ROOT))
    sh("kind", "load", "docker-image", "projet8-agent:latest", "--name", cfg["k8s"]["kind_cluster"])
    sh("kubectl", "apply", "-f", str(DEPLOY / "agent" / "rbac.yaml"))
    text = (DEPLOY / "agent" / "deployment.yaml").read_text(encoding="utf-8").replace("ARM_PLACEHOLDER", arm)
    kubectl_apply_text(text)
    delete_hpa(cfg)
    print(f"Agent déployé dans le namespace autoscaler (bras {arm}).")
