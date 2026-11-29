"""Figures du rapport (EF-19) : ablation, frontière coût/SLO, réponse aux rafales,
calibration, stabilité."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agent.journal import read_table  # noqa: E402

ARM_COLORS = {"hpa": "#7a7a7a", "ia": "#d9822b", "hybride": "#1f4a8c"}
ARM_LABELS = {"hpa": "HPA (classique)", "ia": "IA seule", "hybride": "Hybride"}
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})


def fig_ablation(agg: pd.DataFrame, out: Path) -> Path:
    scen = sorted(agg.scenario.unique())
    arms = [a for a in ("hpa", "ia", "hybride") if a in set(agg.arm)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, (m, title) in zip(axes, (("violations", "Fenêtres en violation de SLO"),
                                     ("replica_hours", "Coût (réplicas-heures)"),
                                     ("inversions_per_hour", "Inversions / heure / service"))):
        w = 0.8 / len(arms)
        for i, arm in enumerate(arms):
            g = agg[agg.arm == arm].set_index("scenario").reindex(scen)
            x = np.arange(len(scen)) + (i - (len(arms) - 1) / 2) * w
            err = np.vstack([(g[m] - g[f"{m}_lo"]).clip(lower=0), (g[f"{m}_hi"] - g[m]).clip(lower=0)])
            ax.bar(x, g[m], w, yerr=err, capsize=2, color=ARM_COLORS[arm], label=ARM_LABELS[arm])
        ax.set_xticks(np.arange(len(scen)), scen)
        ax.set_title(title)
    axes[0].legend(frameon=False)
    fig.suptitle("Ablation à trois bras (médiane et IC 95 % bootstrap)")
    fig.tight_layout()
    p = out / "fig_ablation.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_frontier(df: pd.DataFrame, out: Path) -> Path | None:
    sweep = df[df.label.str.contains("alpha=", na=False)]
    if sweep.empty:
        return None
    scen = sorted(sweep.scenario.unique())
    fig, axes = plt.subplots(1, len(scen), figsize=(4.2 * len(scen), 3.4), squeeze=False)
    for ax, s in zip(axes[0], scen):
        g = sweep[sweep.scenario == s]
        for variant, gg in g.groupby(g.label.str.replace(r"-alpha=.*", "", regex=True)):
            pts = gg.groupby("alpha")[["replica_hours", "violations"]].median().sort_index()
            ax.plot(pts.replica_hours, pts.violations, "o-", label=variant)
            for a, r in pts.iterrows():
                ax.annotate(f"α={a:g}", (r.replica_hours, r.violations), fontsize=7, xytext=(3, 3),
                            textcoords="offset points")
        base = df[(df.scenario == s) & (df.arm == "hpa")]
        if len(base):
            ax.plot(base.replica_hours.median(), base.violations.median(), "s", color=ARM_COLORS["hpa"], ms=8,
                    label="HPA")
        ax.set_xlabel("Coût (réplicas-heures)")
        ax.set_ylabel("Fenêtres en violation")
        ax.set_title(f"Frontière coût/SLO — {s}")
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    p = out / "fig_frontiere.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_response(campaign_dir: Path, df: pd.DataFrame, out: Path, scenario: str = "S3", seed: int = 1,
                 service: str = "frontend") -> Path | None:
    runs = df[(df.scenario == scenario) & (df.seed == seed) & (df.label == df.label.iloc[0])]
    if runs.empty:
        return None
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
    slo_line = None
    for _, r in runs.sort_values("arm").iterrows():
        rd = campaign_dir / r.run_id
        smp = read_table(rd / "samples")
        lt = read_table(rd / "latency_trace")
        s = smp[smp.service == service].sort_values("ts")
        c = ARM_COLORS.get(r.arm, "k")
        if r.arm == "hpa" or axes[0].lines == []:
            axes[0].plot(lt.ts / 60, lt.rps, color="k", lw=0.8)
        axes[1].step(s.ts / 60, s.replicas_demandes, where="post", color=c, label=ARM_LABELS.get(r.arm, r.arm))
        axes[1].step(s.ts / 60, s.replicas_prets, where="post", color=c, ls=":", lw=0.8)
        axes[2].plot(lt.ts / 60, lt.p95_ms, color=c, lw=0.9)
        import yaml

        slo_line = yaml.safe_load((rd / "config.yaml").read_text(encoding="utf-8"))["slo"]["p95_ms"]
    axes[0].set_ylabel("Charge (req/s)")
    axes[1].set_ylabel(f"Réplicas {service}\n(trait plein : demandés,\npointillé : prêts)")
    axes[1].legend(frameon=False, ncol=3)
    if slo_line:
        axes[2].axhline(slo_line, color="r", ls="--", lw=0.8, label="SLO p95")
        axes[2].legend(frameon=False)
    axes[2].set_ylabel("p95 sur 15 s (ms)")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Temps (min)")
    fig.suptitle(f"Réponse à la charge — scénario {scenario}, graine {seed}")
    fig.tight_layout()
    p = out / f"fig_reponse_{scenario}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_calibration(coverage: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.plot([0.4, 1], [0.4, 1], "k--", lw=0.8, label="idéal")
    for col, mk in (("brute", "o"), ("calibree", "s")):
        if col in coverage:
            ax.plot(coverage["quantile"], coverage[col], mk + "-", label=f"couverture {col}")
    ax.set_xlabel("Niveau nominal q")
    ax.set_ylabel("Couverture empirique")
    ax.set_title("Calibration des quantiles (jeu de test)")
    ax.legend(frameon=False)
    fig.tight_layout()
    p = out / "fig_calibration.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_stability(df: pd.DataFrame, out: Path) -> Path | None:
    st = df[df.label.str.contains("cooldown_s=", na=False)]
    if st.empty:
        return None
    st = st.assign(cooldown=st.label.str.extract(r"cooldown_s=(\d+)")[0].astype(float))
    pts = st.groupby("cooldown")[["inversions_per_hour", "violations"]].median().sort_index()
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.plot(pts.index, pts.inversions_per_hour, "o-", color=ARM_COLORS["hybride"], label="inversions / h")
    ax2 = ax.twinx()
    ax2.plot(pts.index, pts.violations, "s--", color="#c0392b", label="violations")
    ax.set_xlabel("Temps de refroidissement T_cool (s)")
    ax.set_ylabel("Inversions / heure / service")
    ax2.set_ylabel("Fenêtres en violation")
    ax.set_title("Stabilité du garde-fou")
    fig.legend(frameon=False, loc="upper center", ncol=2, fontsize=7)
    fig.tight_layout()
    p = out / "fig_stabilite.png"
    fig.savefig(p)
    plt.close(fig)
    return p
