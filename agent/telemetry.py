"""Observabilité de l'agent (ENF-10) : /metrics pour Prometheus et /healthz
pour la sonde de vivacité Kubernetes. Sans prometheus_client, tout est no-op."""
from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

    _HAVE_PROM = True
except ImportError:  # pragma: no cover
    _HAVE_PROM = False

STEPS = ("collect", "predict", "propose", "validate", "apply", "total")


class Telemetry:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled and _HAVE_PROM
        self.last_step_wall = time.time()
        if not self.enabled:
            return
        self.registry = CollectorRegistry()
        self.step_seconds = Histogram("agent_step_seconds", "Durée de chaque étape du cycle de contrôle", ["step"],
                                      registry=self.registry,
                                      buckets=(.001, .0025, .005, .01, .025, .05, .1, .25, .5, 1, 2.5))
        self.decisions = Counter("agent_decisions_total", "Décisions par service et règle", ["service", "rule"],
                                 registry=self.registry)
        self.replicas = Gauge("agent_replicas_final", "Réplicas décidés", ["service"], registry=self.registry)
        self.floor = Gauge("agent_replicas_floor", "Plancher HPA fantôme", ["service"], registry=self.registry)
        self.mode = Gauge("agent_mode", "Mode de l'agent (0 nominal, 1 dégradé, 2 sécurité)",
                          registry=self.registry)

    def observe_step(self, timings: dict[str, float]) -> None:
        self.last_step_wall = time.time()
        if not self.enabled:
            return
        for step, sec in timings.items():
            self.step_seconds.labels(step=step).observe(sec)

    def observe_decisions(self, decisions, mode: str) -> None:
        if not self.enabled:
            return
        self.mode.set({"NOMINAL": 0, "DEGRADE": 1, "SECURITE": 2}.get(mode, 0))
        for d in decisions:
            self.decisions.labels(service=d.service, rule=d.rule).inc()
            self.replicas.labels(service=d.service).set(d.r_final)
            self.floor.labels(service=d.service).set(d.r_hpa)

    def serve(self, port: int, max_silence_s: float = 60.0) -> ThreadingHTTPServer:
        tele = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                if self.path.startswith("/healthz"):
                    ok = time.time() - tele.last_step_wall < max_silence_s
                    body, code, ctype = (b"ok" if ok else b"boucle bloquee"), (200 if ok else 503), "text/plain"
                elif self.path.startswith("/metrics") and tele.enabled:
                    body, code, ctype = generate_latest(tele.registry), 200, "text/plain; version=0.0.4"
                else:
                    body, code, ctype = b"not found", 404, "text/plain"
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server
