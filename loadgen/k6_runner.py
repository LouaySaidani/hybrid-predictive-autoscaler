"""Pont entre k6 et le reste du banc d'essai.

k6 (loadgen/k6_boutique.js) écrit une ligne « R,ts,lat_ms,err,name » par requête
sur sa sortie standard. Ce module lance k6, lit ces lignes au fil de l'eau et :

* expose la latence vue client pour Prometheus (port 9646) sous les mêmes noms
  que l'ancien générateur (``loadgen_requests_total``, ``loadgen_errors_total``,
  ``loadgen_request_latency_seconds``) : collecteur et Prometheus inchangés ;
* journalise chaque requête (CSV « ts,lat_ms,err ») pour l'évaluateur.

Lancement manuel :
    python -m loadgen.k6_runner runs/x/profile.csv --host http://localhost:18080
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "k6_boutique.js"
BUCKETS = (.01, .025, .05, .075, .1, .15, .2, .25, .3, .4, .5, .6, .75, 1, 1.5, 2, 3, 5, 10)


def parse_line(line: str) -> tuple[float, float, bool, str] | None:
    """« R,ts,lat_ms,err,name » -> (ts, lat_ms, err, name) ; None pour les autres lignes."""
    if not line.startswith("R,"):
        return None
    parts = line.rstrip("\r\n").split(",", 4)
    if len(parts) != 5:
        return None
    try:
        return float(parts[1]), float(parts[2]), parts[3] == "1", parts[4]
    except ValueError:
        return None


class K6Load:
    """Processus k6 + exporteur Prometheus + journal des requêtes."""

    def __init__(self, host: str, profile_csv: Path, request_log: Path | None, metrics_port: int | None = 9646,
                 scale: float = 1.0, max_vus: int | None = None, echo: bool = True):
        if shutil.which("k6") is None:
            raise SystemExit("k6 introuvable : installez-le (winget install k6 --source winget, "
                             "brew install k6, ou https://grafana.com/docs/k6/latest/set-up/install-k6/).")
        self.echo = echo
        self._server = None
        self.requests = 0
        self.errors = 0
        if metrics_port:
            from prometheus_client import CollectorRegistry, Counter, Histogram, start_http_server

            reg = CollectorRegistry()
            self._reqs = Counter("loadgen_requests_total", "Requêtes émises", ["name"], registry=reg)
            self._errs = Counter("loadgen_errors_total", "Requêtes en erreur", ["name"], registry=reg)
            self._lat = Histogram("loadgen_request_latency_seconds", "Latence vue client", buckets=BUCKETS,
                                  registry=reg)
            self._server, _ = start_http_server(int(metrics_port), registry=reg)
        self._log_fh = None
        self._log = None
        if request_log is not None:
            Path(request_log).parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = open(request_log, "w", newline="", encoding="utf-8")
            self._log = csv.writer(self._log_fh)
            self._log.writerow(["ts", "lat_ms", "err"])
        env = dict(os.environ, LOAD_PROFILE=str(Path(profile_csv).resolve()), TARGET_HOST=host,
                   LOAD_SCALE=str(scale), K6_NO_USAGE_REPORT="true")
        if max_vus:
            env["K6_MAX_VUS"] = str(max_vus)
        cmd = ["k6", "run", "--quiet", "--log-output=stdout", "--log-format=raw", str(SCRIPT)]
        print("  $", " ".join(cmd), flush=True)
        self.proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     encoding="utf-8", errors="replace", bufsize=1)
        self._reader = threading.Thread(target=self._pump, name="k6-reader", daemon=True)
        self._reader.start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            rec = parse_line(line)
            if rec is None:
                # « Request Failed » : avertissement k6 pour chaque erreur réseau/délai dépassé,
                # déjà comptée via la ligne « R,... » qui suit -> inutile de l'afficher.
                if self.echo and line.strip() and "Request Failed" not in line:
                    print(f"  [k6] {line.rstrip()}", flush=True)
                continue
            ts, lat_ms, err, name = rec
            self.requests += 1
            if self._server is not None:
                self._reqs.labels(name=name).inc()
                if err:
                    self._errs.labels(name=name).inc()
                self._lat.observe(lat_ms / 1000.0)
            if err:
                self.errors += 1
            if self._log is not None:
                self._log.writerow([f"{ts:.3f}", f"{lat_ms:.2f}", int(err)])

    def wait(self, timeout: float | None = None) -> int:
        code = self.proc.wait(timeout=timeout)
        self._reader.join(timeout=10)
        return code

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self._reader.join(timeout=10)
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None
        if self._server is not None:
            self._server.shutdown()
            self._server = None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rejoue un profil de charge avec k6.")
    ap.add_argument("profile", help="CSV « t_s,rps » (loadgen.profiles.write_profile_csv)")
    ap.add_argument("--host", default="http://localhost:18080")
    ap.add_argument("--log", default=None, help="journal des requêtes (CSV ts,lat_ms,err)")
    ap.add_argument("--metrics-port", type=int, default=9646, help="0 pour désactiver l'exporteur")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--max-vus", type=int, default=None)
    a = ap.parse_args(argv)
    load = K6Load(a.host, Path(a.profile), Path(a.log) if a.log else None, a.metrics_port or None, a.scale,
                  a.max_vus)
    try:
        code = load.wait()
    except KeyboardInterrupt:
        code = 130
    finally:
        load.stop()
    print(f"{load.requests} requêtes, {load.errors} en erreur")
    return code


if __name__ == "__main__":
    sys.exit(main())
