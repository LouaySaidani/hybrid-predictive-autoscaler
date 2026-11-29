"""La démonstration de soutenance s'exécute de bout en bout (version courte, sans pauses)."""
from agent.config import ROOT, load_config, set_dotted
from agent.demo import run_demo


def test_demo_runs_end_to_end(tmp_path, capsys):
    cfg = set_dotted(load_config(ROOT / "configs" / "quick.yaml"), "scenarios.S3.duration_s", 600)
    out = run_demo(cfg, "S3", 1, fast=True, open_figs=False, out=tmp_path)
    text = capsys.readouterr().out
    assert "DEGRADE" in text and "NOMINAL" in text                 # panne injectée puis retour
    assert "Trois stratégies" in text
    for arm in ("hpa", "ia", "hybride"):
        assert (out / f"demo__S3__{arm}__s1" / "summary.json").exists()
