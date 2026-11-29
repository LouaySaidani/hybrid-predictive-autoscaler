"""Rapport d'évaluation d'une campagne (UC7) : tableaux Markdown/LaTeX, figures,
vérification des critères d'acceptation du livrable (section 2.8)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval import figures
from eval.metrics import summarize_run
from eval.stats import aggregate, paired_vs_reference

METRICS = ["violations", "replica_hours", "cpu_hours", "p95_ms", "p99_ms", "inversions_per_hour", "error_rate",
           "decision_ms_p99"]


def load_summaries(campaign_dir: Path, recompute: bool = False) -> pd.DataFrame:
    rows = []
    for rj in sorted(campaign_dir.glob("*/run.json")):
        sj = rj.parent / "summary.json"
        if recompute or not sj.exists():
            s = summarize_run(rj.parent)
        else:
            s = json.loads(sj.read_text(encoding="utf-8"))
        rows.append(s)
    return pd.DataFrame(rows)


def _fmt(row, m, digits=1):
    v, lo, hi = row.get(m), row.get(f"{m}_lo"), row.get(f"{m}_hi")
    if v is None or v != v:
        return "–"
    return f"{v:.{digits}f} [{lo:.{digits}f} ; {hi:.{digits}f}]"


def evaluate(campaign_dir: str | Path, recompute: bool = False) -> Path:
    campaign_dir = Path(campaign_dir)
    out = campaign_dir / "rapport"
    out.mkdir(exist_ok=True)
    df = load_summaries(campaign_dir, recompute)
    if df.empty:
        raise SystemExit(f"aucune exécution trouvée dans {campaign_dir}")
    df = df[df.status.astype(str).str.startswith("TERMINE")]
    df.to_csv(out / "toutes_executions.csv", index=False)
    main_label = "ablation" if (df.label == "ablation").any() else df.label.iloc[0]
    main = df[df.label == main_label]
    agg = aggregate(main, ["scenario", "arm"], METRICS)
    agg.to_csv(out / "agregats.csv", index=False)

    lines = [f"# Résultats de la campagne `{campaign_dir.name}`", "",
             f"{len(df)} exécutions terminées ; plan principal « {main_label} » : {len(main)} exécutions.",
             "Valeurs : médiane [IC 95 % bootstrap] sur les graines.", ""]
    lines += ["## Ablation à trois bras", "",
              "| Scénario | Bras | Violations (fenêtres 1 min) | Réplicas-heures | p95 (ms) | p99 (ms) | "
              "Inversions/h | Latence décision p99 (ms) |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in agg.sort_values(["scenario", "arm"]).iterrows():
        lines.append(f"| {r.scenario} | {figures.ARM_LABELS.get(r.arm, r.arm)} | {_fmt(r, 'violations')} | "
                     f"{_fmt(r, 'replica_hours', 2)} | {_fmt(r, 'p95_ms', 0)} | {_fmt(r, 'p99_ms', 0)} | "
                     f"{_fmt(r, 'inversions_per_hour', 1)} | {_fmt(r, 'decision_ms_p99', 1)} |")

    # critères d'acceptation
    lines += ["", "## Critères d'acceptation (section 2.8 du livrable)", ""]
    pv = paired_vs_reference(main, "violations")
    pc = paired_vs_reference(main, "replica_hours")
    crit_rows = []
    for scen in sorted(main.scenario.unique()):
        if pv.empty or pc.empty or "scenario" not in pv or "scenario" not in pc:
            break                                # pas de bras HPA de référence : critères non calculables
        v = pv[pv.scenario == scen]
        c = pc[pc.scenario == scen]
        if v.empty or c.empty:
            continue
        red = -v.ecart_relatif.iloc[0] * 100
        over = c.ecart_relatif.iloc[0] * 100
        crit_rows.append((scen, red, over, v.iloc[0], c.iloc[0]))
        if red != red:                       # aucune violation pour le HPA : écart relatif indéfini
            viol_txt = (f"aucune violation pour le HPA (hybride : {v.iloc[0]['violations_hybride']:.0f} "
                        f"en médiane)")
        else:
            viol_txt = (f"réduction des violations {red:.0f} % "
                        f"(IC [{-v.ic_haut.iloc[0] * 100:.0f} ; {-v.ic_bas.iloc[0] * 100:.0f}] %)")
        lines.append(f"- **{scen}** : hybride vs HPA — {viol_txt}, surcoût réplicas-heures {over:+.1f} %.")
    s3 = [r for r in crit_rows if r[0] == "S3"]
    if s3:
        _, red, over, _, _ = s3[0]
        ok = red >= 30 and over <= 15
        lines.append(f"\n**Critère 1** (rafales S3 : réduction >= 30 % pour un surcoût <= 15 %) : "
                     f"{'ATTEINT' if ok else 'NON ATTEINT'} (réduction {red:.0f} %, surcoût {over:.1f} %).")
    worse = []
    for scen, red, *_ in crit_rows:
        v = pv[pv.scenario == scen].iloc[0]
        if v.ic_bas > 0:                     # IC entièrement au-dessus de 0 : significativement pire
            worse.append(scen)
    lines.append(f"**Critère 2** (hybride jamais significativement pire que HPA) : "
                 f"{'ATTEINT' if not worse else 'NON ATTEINT sur ' + ', '.join(worse)}.")
    hyb = main[main.arm == "hybride"]
    if "invariant_violations" in hyb:
        inv = int(np.nansum(hyb.invariant_violations.astype(float)))
        lines.append(f"**Invariant ENF-04** (r_final >= r_HPA) : {inv} violation(s) sur toutes les décisions hybrides.")
    if "decision_ms_p99" in hyb and hyb.decision_ms_p99.notna().any():
        lines.append(f"**ENF-01** (latence de décision p99 <= 1 s) : max observé "
                     f"{hyb.decision_ms_p99.max():.0f} ms.")
    stable = main[(main.arm == "hybride") & (~main.scenario.isin(["S3"]))]
    if len(stable) and "inversions_per_hour" in stable:
        lines.append(f"**ENF-06** (<= 4 inversions/h/service hors rafales) : médiane "
                     f"{stable.inversions_per_hour.median():.2f}, max {stable.inversions_per_hour.max():.2f}.")

    # figures
    lines += ["", "## Figures", ""]
    figs = [figures.fig_ablation(agg, out), figures.fig_frontier(df, out),
            figures.fig_response(campaign_dir, main, out, "S3"), figures.fig_response(campaign_dir, main, out, "S1"),
            figures.fig_stability(df, out)]
    calib = campaign_dir.parent / "calibration.csv"
    if calib.exists():
        figs.append(figures.fig_calibration(pd.read_csv(calib), out))
    for f in figs:
        if f is not None:
            lines.append(f"![{f.stem}]({f.name})")
    (out / "resultats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _latex_table(agg, out / "tableau_ablation.tex")
    print("\n".join(lines))
    print(f"\nRapport : {out / 'resultats.md'}")
    return out / "resultats.md"


def _latex_table(agg: pd.DataFrame, path: Path) -> None:
    rows = [r"\begin{tabular}{llrrrr}", r"\toprule",
            r"Scénario & Bras & Violations & Réplicas-h & p95 (ms) & Inversions/h \\", r"\midrule"]
    for _, r in agg.sort_values(["scenario", "arm"]).iterrows():
        rows.append(f"{r.scenario} & {figures.ARM_LABELS.get(r.arm, r.arm)} & {r.violations:.0f} & "
                    f"{r.replica_hours:.2f} & {r.p95_ms:.0f} & {r.inversions_per_hour:.1f} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
