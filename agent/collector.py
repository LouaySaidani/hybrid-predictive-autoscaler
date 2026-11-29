"""Module M2 — collecteur : instantané typé des métriques (interface I1).

* ``SimCollector`` lit le simulateur ;
* ``PrometheusCollector`` interroge Prometheus en PromQL et l'API Kubernetes,
  avec repli sur metrics.k8s.io (metrics-server) si Prometheus est indisponible.
"""
from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from collections import deque

from agent.contracts import MetricSnapshot, ServiceMetrics
from agent.faults import FaultInjector

log = logging.getLogger("agent.collector")


class Collector(ABC):
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.dt = int(cfg["control"]["dt_s"])
        self.cpu_window = int(cfg["control"]["cpu_window_s"])
        self.history: deque = deque(maxlen=int(cfg["control"]["history_steps"]))
        self.services = [s for s in cfg["services"] if s.get("controlled", True)]

    @abstractmethod
    def snapshot(self, t: float) -> MetricSnapshot:
        ...


# =============================================================== simulateur
class SimCollector(Collector):
    def __init__(self, cfg: dict, cluster, faults: FaultInjector | None = None):
        super().__init__(cfg)
        self.cluster = cluster
        self.faults = faults or FaultInjector()
        self.history.extend(cluster.prefix_history(self.dt, self.history.maxlen))

    def snapshot(self, t: float) -> MetricSnapshot:
        prom_down = self.faults.active("prometheus_down", t)
        ms_down = self.faults.active("metrics_server_down", t)
        lam = self.cluster.observed_rps(self.dt)
        self.history.append(lam if not prom_down else (self.history[-1] if self.history else lam))
        services = {}
        for s in self.services:
            ready, desired = self.cluster.replicas(s["name"])
            cpu = None if (prom_down and ms_down) else self.cluster.cpu_avg(s["name"], self.cpu_window)
            services[s["name"]] = ServiceMetrics(name=s["name"], cpu_m=cpu, cpu_request_m=s["cpu_request_m"],
                                                 replicas_ready=ready, replicas_desired=desired)
        p95 = p99 = err = None
        if not prom_down:
            p95, p99, err = self.cluster.latency_stats(self.cfg["slo"]["window_s"])
        return MetricSnapshot(t=t, step_s=self.dt, load_rps=None if prom_down else lam,
                              load_history=[] if prom_down else list(self.history), p95_ms=p95, p99_ms=p99,
                              error_rate=err, services=services, stale=prom_down,
                              source="metrics-server" if prom_down else "prometheus")


# ============================================================ cluster réel
_CPU_UNITS = {"n": 1e-6, "u": 1e-3, "m": 1.0, "": 1000.0}


def parse_cpu(q: str) -> float:
    """'250m' -> 250 ; '1' -> 1000 ; '12345678n' -> 12.3 (millicœurs)."""
    m = re.fullmatch(r"([0-9.]+)([num]?)", str(q).strip())
    if not m:
        raise ValueError(f"quantité CPU invalide : {q}")
    return float(m.group(1)) * _CPU_UNITS[m.group(2)]


def deployment_of_pod(pod: str) -> str:
    """frontend-6b8d9f7c4-x2x9z -> frontend."""
    parts = pod.rsplit("-", 2)
    return parts[0] if len(parts) == 3 else pod


class PrometheusCollector(Collector):
    """Requêtes PromQL (toutes les 15 s) + état des déploiements via l'API Kubernetes."""

    Q_LOAD = 'sum(rate(loadgen_requests_total[30s]))'
    Q_P = 'histogram_quantile({q}, sum by (le) (rate(loadgen_request_latency_seconds_bucket[1m]))) * 1000'
    Q_ERR = 'sum(rate(loadgen_errors_total[1m])) / clamp_min(sum(rate(loadgen_requests_total[1m])), 1e-9)'
    Q_CPU = ('sum by (pod) (rate(container_cpu_usage_seconds_total{{namespace="{ns}", container!="", '
             'container!="POD"}}[{w}s])) * 1000')

    def __init__(self, cfg: dict, in_cluster: bool = False, faults: FaultInjector | None = None):
        super().__init__(cfg)
        import requests
        from kubernetes import client, config as kconfig

        self.requests = requests
        import os

        self.url = os.environ.get("PROMETHEUS_URL", cfg["k8s"]["prometheus_url"]).rstrip("/")
        self.ns = cfg["k8s"]["namespace"]
        self.faults = faults or FaultInjector()
        (kconfig.load_incluster_config if in_cluster else kconfig.load_kube_config)()
        self.apps = client.AppsV1Api()
        self.custom = client.CustomObjectsApi()
        self.cpu_requests = {s["name"]: s["cpu_request_m"] for s in self.services}
        self._read_requests()
        self._backfilled = False

    def _read_requests(self) -> None:
        for s in self.services:
            try:
                dep = self.apps.read_namespaced_deployment(s["name"], self.ns)
                total = 0.0
                for c in dep.spec.template.spec.containers:
                    req = (c.resources.requests or {}) if c.resources else {}
                    if "cpu" in req:
                        total += parse_cpu(req["cpu"])
                if total > 0:
                    self.cpu_requests[s["name"]] = total
            except Exception as exc:  # noqa: BLE001
                log.warning("lecture de la request CPU de %s impossible : %s", s["name"], exc)

    def _query(self, promql: str) -> list[dict]:
        # 4 s : sous forte charge du poste, Prometheus dépasse parfois 2 s (répétition du 2026-11-28),
        # ce qui faisait perdre un cycle (mode DÉGRADÉ) ; 5 requêtes x 4 s restent sous le pas de 15 s
        # dans le pire cas courant, et le retard de boucle est contrôlé par l'orchestrateur
        r = self.requests.get(f"{self.url}/api/v1/query", params={"query": promql}, timeout=4)
        r.raise_for_status()
        return r.json()["data"]["result"]

    def _scalar(self, promql: str) -> float | None:
        res = self._query(promql)
        if not res:
            return None
        v = float(res[0]["value"][1])
        return v if v == v else None          # NaN -> None

    def _backfill(self) -> None:
        import time

        end = time.time()
        start = end - self.dt * self.history.maxlen
        r = self.requests.get(f"{self.url}/api/v1/query_range",
                              params={"query": self.Q_LOAD, "start": start, "end": end, "step": self.dt}, timeout=5)
        r.raise_for_status()
        res = r.json()["data"]["result"]
        if res:
            self.history.extend(float(v) for _, v in res[0]["values"])
        self._backfilled = True

    def _cpu_metrics_server(self) -> dict[str, float]:
        items = self.custom.list_namespaced_custom_object("metrics.k8s.io", "v1beta1", self.ns, "pods")["items"]
        out: dict[str, float] = {}
        for pod in items:
            dep = deployment_of_pod(pod["metadata"]["name"])
            out[dep] = out.get(dep, 0.0) + sum(parse_cpu(c["usage"]["cpu"]) for c in pod["containers"])
        return out

    def snapshot(self, t: float) -> MetricSnapshot:
        source, stale = "prometheus", False
        lam = p95 = p99 = err = None
        cpu: dict[str, float] = {}
        try:
            if self.faults.active("prometheus_down", t):
                raise ConnectionError("panne injectée")
            if not self._backfilled:
                self._backfill()
            lam = self._scalar(self.Q_LOAD)
            p95 = self._scalar(self.Q_P.format(q=0.95))
            p99 = self._scalar(self.Q_P.format(q=0.99))
            err = self._scalar(self.Q_ERR)
            for row in self._query(self.Q_CPU.format(ns=self.ns, w=self.cpu_window)):
                dep = deployment_of_pod(row["metric"].get("pod", ""))
                cpu[dep] = cpu.get(dep, 0.0) + float(row["value"][1])
        except Exception as exc:  # noqa: BLE001 - repli metrics-server
            log.warning("Prometheus indisponible (%s) : repli sur metrics.k8s.io", exc)
            source, stale, lam = "metrics-server", True, None
            try:
                cpu = self._cpu_metrics_server()
            except Exception as exc2:  # noqa: BLE001
                log.error("metrics.k8s.io indisponible aussi (%s) : mode SÉCURITÉ", exc2)
                cpu = {}
        if lam is not None:
            self.history.append(lam)
        services = {}
        for s in self.services:
            name = s["name"]
            dep = self.apps.read_namespaced_deployment(name, self.ns)
            services[name] = ServiceMetrics(name=name, cpu_m=cpu.get(name), cpu_request_m=self.cpu_requests[name],
                                            replicas_ready=int(dep.status.ready_replicas or 0),
                                            replicas_desired=int(dep.spec.replicas or 0))
        return MetricSnapshot(t=t, step_s=self.dt, load_rps=lam, load_history=list(self.history) if lam is not None
                              else [], p95_ms=p95, p99_ms=p99, error_rate=err, services=services, stale=stale,
                              source=source)
