"""Pont k6 -> journal des requêtes / Prometheus (sans binaire k6 : processus simulé)."""
import subprocess
import sys

import pandas as pd
import pytest

from loadgen import k6_runner


def test_parse_line():
    assert k6_runner.parse_line("R,1700000000.125,42,0,/product\n") == (1700000000.125, 42.0, False, "/product")
    assert k6_runner.parse_line("R,1.0,5000,1,/cart [add]") == (1.0, 5000.0, True, "/cart [add]")
    assert k6_runner.parse_line("     execution: local") is None
    assert k6_runner.parse_line("R,abc,1,0,/") is None
    assert k6_runner.parse_line("R,1,2") is None


def test_bridge_writes_request_log(tmp_path, monkeypatch):
    fake = ("import sys\n"
            "print('  k6 banner')\n"
            "print('R,100.000,12,0,/')\n"
            "print('R,100.500,250,1,/cart/checkout')\n")
    real_popen = subprocess.Popen
    monkeypatch.setattr(k6_runner.shutil, "which", lambda _: "k6")
    monkeypatch.setattr(k6_runner.subprocess, "Popen",
                        lambda cmd, **kw: real_popen([sys.executable, "-c", fake], **{**kw, "env": None}))
    profile = tmp_path / "profile.csv"
    profile.write_text("t_s,rps\n0,5\n", encoding="utf-8")
    log = tmp_path / "requests_raw.csv"
    load = k6_runner.K6Load("http://x", profile, log, metrics_port=None, echo=False)
    assert load.wait(timeout=30) == 0
    load.stop()
    df = pd.read_csv(log)
    assert list(df.columns) == ["ts", "lat_ms", "err"]
    assert df["lat_ms"].tolist() == [12.0, 250.0]
    assert df["err"].tolist() == [0, 1]
    assert (load.requests, load.errors) == (2, 1)


def test_missing_k6(monkeypatch, tmp_path):
    monkeypatch.setattr(k6_runner.shutil, "which", lambda _: None)
    with pytest.raises(SystemExit):
        k6_runner.K6Load("http://x", tmp_path / "p.csv", None, metrics_port=None)
