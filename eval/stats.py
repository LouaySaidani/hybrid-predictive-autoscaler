"""Statistiques (section 5.3) : médiane et IC 95 % par bootstrap, comparaisons
appariées par graine, tailles d'effet. Avec n = 5, on privilégie les intervalles."""
from __future__ import annotations

import numpy as np
import pandas as pd


def bootstrap_ci(values, stat=np.median, n_boot: int = 2000, level: float = 0.95, seed: int = 0):
    v = np.asarray([x for x in values if x == x], dtype=float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = stat(rng.choice(v, size=(n_boot, len(v)), replace=True), axis=1)
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(stat(v)), float(lo), float(hi)


def aggregate(df: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key), n=len(g))
        for m in metrics:
            if m in g:
                med, lo, hi = bootstrap_ci(g[m])
                row[m] = med
                row[f"{m}_lo"] = lo
                row[f"{m}_hi"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def paired_vs_reference(df: pd.DataFrame, metric: str, ref_arm: str = "hpa", arm: str = "hybride",
                        by: str = "scenario") -> pd.DataFrame:
    """Écart relatif apparié par graine : (arm - ref) / ref, médiane et IC."""
    rows = []
    for scen, g in df.groupby(by):
        a = g[g.arm == arm].set_index("seed")[metric]
        r = g[g.arm == ref_arm].set_index("seed")[metric]
        common = a.index.intersection(r.index)
        if len(common) == 0:
            continue
        diff = a[common] - r[common]
        ref_med = float(np.median(r[common]))
        rel = diff / ref_med if ref_med > 0 else diff * np.nan
        med, lo, hi = bootstrap_ci(rel)
        d_abs = float(np.median(diff))
        sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else np.nan
        rows.append({by: scen, "n": len(common), f"{metric}_{arm}": float(np.median(a[common])),
                     f"{metric}_{ref_arm}": ref_med, "ecart_relatif": med, "ic_bas": lo, "ic_haut": hi,
                     "taille_effet_dz": d_abs / sd if sd and sd == sd and sd > 0 else np.nan})
    return pd.DataFrame(rows)
