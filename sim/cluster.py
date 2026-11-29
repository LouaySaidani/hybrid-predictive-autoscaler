"""Simulateur fluide de cluster (backend « sim »).

Reproduit, à la seconde, les phénomènes qui comptent pour l'autoscaling :
  * délai de démarrage d_s d'un réplica (ordre -> Ready), avec gigue ;
  * file d'attente par service : b_{t+1} = max(0, b_t + demande - capacité) ;
  * latence par appel de type M/M/1 : moyenne t_appel / (1 - ρ) + attente de file ;
  * latence de bout en bout = réseau + Σ_s (appels_s × temps d'appel_s) ;
  * erreurs : délai > timeout ou file saturée (requêtes rejetées).
Les requêtes sont échantillonnées (au plus N par seconde, avec poids) pour
calculer exactement p95/p99 par fenêtre, comme le ferait k6.
"""
from __future__ import annotations

import numpy as np


class SimService:
    def __init__(self, spec: dict, initial: int, modifiers: dict | None = None):
        sim = dict(spec["sim"])
        sim.update(modifiers or {})
        self.name = spec["name"]
        self.c = float(spec["cpu_request_m"])
        self.calls = float(sim["calls"])
        self.cpu_per_call = float(sim["cpu_per_call_m"])
        self.idle = float(sim.get("idle_m", 0.0))
        self.start_delay = float(sim.get("start_delay_s", spec.get("start_delay_s", 30)))
        self.burst = float(sim.get("burst_factor", 1.25))
        self.extra_ms = float(sim.get("extra_latency_ms", 0.0))
        self.r_min, self.r_max = int(spec["r_min"]), int(spec["r_max"])
        self.desired = self.ready = int(initial)
        self.pending: list[float] = []
        self.backlog = 0.0


class SimCluster:
    def __init__(self, cfg: dict, profile: np.ndarray, prefix_s: int, total_s: int, seed: int,
                 modifiers: dict | None = None, initial_replicas: dict | None = None):
        sc = cfg.get("sim", {})
        self.rng = np.random.default_rng(seed)
        self.profile = np.asarray(profile, dtype=float)
        self.prefix_s, self.total_s = int(prefix_s), int(total_s)
        self.net_ms = float(sc.get("net_ms", 10))
        self.timeout_ms = float(sc.get("timeout_ms", 5000))
        self.max_samples = int(sc.get("max_samples_per_s", 200))
        self.cpu_noise = float(sc.get("cpu_noise", 0.03))
        self.latency_scale = float(sc.get("latency_scale", 1.0))
        modifiers = modifiers or {}
        initial_replicas = initial_replicas or {}
        self.services = [SimService(s, initial_replicas.get(s["name"], s["r_min"]), modifiers.get(s["name"]))
                         for s in cfg["services"]]
        self.index = {s.name: i for i, s in enumerate(self.services)}
        S, T = len(self.services), self.total_s
        self.t = 0
        self.lam_obs = np.zeros(T)
        self.cpu = np.zeros((T, S))
        self.ready_arr = np.zeros((T, S), dtype=int)
        self.desired_arr = np.zeros((T, S), dtype=int)
        self.req_lat: list[np.ndarray] = []
        self.req_err: list[np.ndarray] = []
        self.req_w = np.zeros(T)
        self.hooks: list = []           # appelés chaque seconde (ex. émulateur HPA)
        self.scale_events: list[tuple] = []

    # ----------------------------------------------------------------- charge
    def rate_at(self, t: float) -> float:
        i = int(np.clip(self.prefix_s + t, 0, len(self.profile) - 1))
        return float(self.profile[i])

    def prefix_history(self, step_s: int, n_steps: int) -> list[float]:
        """Historique observé avant t=0 (rejoué depuis le profil, bruit de Poisson)."""
        out = []
        rng = np.random.default_rng(self.rng.integers(1 << 31))
        for k in range(n_steps, 0, -1):
            a = self.prefix_s - k * step_s
            seg = self.profile[max(a, 0): max(a + step_s, 1)]
            out.append(float(rng.poisson(seg).mean()) if len(seg) else float(self.profile[0]))
        return out

    # ------------------------------------------------------------- actuation
    def set_replicas(self, name: str, r: int) -> None:
        s = self.services[self.index[name]]
        r = int(np.clip(r, s.r_min, s.r_max))
        if r == s.desired:
            return
        self.scale_events.append((self.t, name, s.desired, r))
        if r > s.desired:
            for _ in range(r - s.desired):
                s.pending.append(self.t + s.start_delay * self.rng.uniform(0.85, 1.25))
        else:
            remove = s.desired - r
            s.pending.sort()
            while remove and s.pending:
                s.pending.pop()
                remove -= 1
            s.ready = max(s.ready - remove, 0)
        s.desired = r

    # ---------------------------------------------------------------- physique
    def _tick(self) -> None:
        t = self.t
        lam = self.rate_at(t)
        n = int(self.rng.poisson(max(lam, 0.0)))
        m = min(n, self.max_samples)
        lat = np.full(m, self.net_ms)
        err = np.zeros(m, dtype=bool)
        for i, s in enumerate(self.services):
            if s.pending:
                done = [p for p in s.pending if p <= t]
                if done:
                    s.ready += len(done)
                    s.pending = [p for p in s.pending if p > t]
            cap = s.ready * s.c * s.burst
            demand = s.calls * s.cpu_per_call * n
            total = demand + s.backlog
            served = min(total, cap)
            s.backlog = total - served
            drop_frac = 0.0
            max_backlog = 10.0 * cap
            if s.backlog > max_backlog:
                drop_frac = min(1.0, (s.backlog - max_backlog) / max(demand, 1e-9))
                s.backlog = max_backlog
            usage = (served + s.idle * s.ready) * (1 + self.cpu_noise * self.rng.standard_normal())
            self.cpu[t, i] = max(usage, 0.0)
            self.ready_arr[t, i] = s.ready
            self.desired_arr[t, i] = s.desired
            if m:
                rho = min(demand / cap, 0.97) if cap > 0 else 0.97
                t_call = s.cpu_per_call / (s.c * s.burst) * 1000.0 * self.latency_scale
                mean_call = t_call / (1.0 - rho)
                wait = s.backlog / cap * 1000.0 if cap > 0 else self.timeout_ms
                calls = self.rng.poisson(s.calls, m)
                hit = calls > 0
                lat += self.rng.gamma(calls, mean_call) + hit * (wait + s.extra_ms * calls)
                if cap <= 0:
                    err |= hit
                elif drop_frac > 0:
                    err |= hit & (self.rng.random(m) < drop_frac)
        err |= lat >= self.timeout_ms
        np.minimum(lat, self.timeout_ms, out=lat)
        self.lam_obs[t] = n
        self.req_lat.append(lat.astype(np.float32))
        self.req_err.append(err)
        self.req_w[t] = n / m if m else 0.0

    def advance(self, seconds: int) -> None:
        for _ in range(int(seconds)):
            if self.t >= self.total_s:
                return
            self._tick()
            self.t += 1
            for hook in self.hooks:
                hook(self.t)

    @property
    def done(self) -> bool:
        return self.t >= self.total_s

    # ---------------------------------------------------------------- lectures
    def _window(self, window_s: int) -> slice:
        return slice(max(self.t - int(window_s), 0), self.t)

    def cpu_avg(self, name: str, window_s: int) -> float:
        w = self._window(window_s)
        seg = self.cpu[w, self.index[name]]
        return float(seg.mean()) if len(seg) else 0.0

    def observed_rps(self, window_s: int) -> float:
        seg = self.lam_obs[self._window(window_s)]
        return float(seg.mean()) if len(seg) else self.rate_at(0)

    def replicas(self, name: str) -> tuple[int, int]:
        s = self.services[self.index[name]]
        return s.ready, s.desired

    def latency_stats(self, window_s: int) -> tuple[float | None, float | None, float | None]:
        w = self._window(window_s)
        lats, errs, ws = [], [], []
        for t in range(w.start, w.stop):
            if len(self.req_lat[t]):
                lats.append(self.req_lat[t])
                errs.append(self.req_err[t])
                ws.append(np.full(len(self.req_lat[t]), self.req_w[t]))
        if not lats:
            return None, None, None
        from eval.metrics import weighted_quantiles

        lat, err, wt = np.concatenate(lats), np.concatenate(errs), np.concatenate(ws)
        p95, p99 = weighted_quantiles(lat, wt, (0.95, 0.99))
        return float(p95), float(p99), float(np.average(err, weights=wt))

    def request_log(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(instant, latence ms, erreur, poids) de toutes les requêtes échantillonnées."""
        ts = np.concatenate([np.full(len(a), t, dtype=float) for t, a in enumerate(self.req_lat)])
        lat = np.concatenate(self.req_lat) if self.req_lat else np.zeros(0)
        err = np.concatenate(self.req_err) if self.req_err else np.zeros(0, dtype=bool)
        w = np.concatenate([np.full(len(a), self.req_w[t]) for t, a in enumerate(self.req_lat)])
        return ts, lat.astype(float), err, w
