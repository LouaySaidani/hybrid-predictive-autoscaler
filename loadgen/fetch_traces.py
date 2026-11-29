"""Téléchargement des traces réelles (optionnel).

* Wikimedia pageviews (API REST publique, horaire) -> loadgen/traces/wikimedia_hourly.csv
* Azure Functions 2019 : le jeu complet (~ Go) se télécharge depuis
  https://github.com/Azure/AzurePublicDataset ; extraire une colonne
  « invocations par minute » agrégée et l'enregistrer dans
  loadgen/traces/azure_minutely.csv (colonnes minute,invocations).

Sans ces fichiers, les profils S1/S2 utilisent un générateur synthétique aux
caractéristiques comparables.

    python -m loadgen.fetch_traces --start 20240101 --end 20240229
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

TRACES = Path(__file__).resolve().parent / "traces"
WIKI = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/{project}/all-access/user/hourly/"
        "{start}00/{end}23")


def fetch_wikimedia(start: str, end: str, project: str = "en.wikipedia") -> Path:
    url = WIKI.format(project=project, start=start, end=end)
    req = urllib.request.Request(url, headers={"User-Agent": "projet8-autoscaler/1.0 (etude academique)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        items = json.loads(r.read())["items"]
    TRACES.mkdir(parents=True, exist_ok=True)
    out = TRACES / "wikimedia_hourly.csv"
    with out.open("w", encoding="utf-8") as fh:
        fh.write("hour,views\n")
        for it in items:
            fh.write(f"{it['timestamp']},{it['views']}\n")
    print(f"{len(items)} heures écrites dans {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="20240101")
    ap.add_argument("--end", default="20240229")
    ap.add_argument("--project", default="en.wikipedia")
    a = ap.parse_args()
    fetch_wikimedia(a.start, a.end, a.project)
