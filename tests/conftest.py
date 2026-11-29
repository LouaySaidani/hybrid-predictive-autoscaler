import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    """Configuration de base, sans fichier de capacité (tests déterministes)."""
    return load_config(ROOT / "configs" / "base.yaml", {"capacity_file": None})


@pytest.fixture(scope="session")
def fast_cfg(cfg):
    """Configuration réduite pour les tests d'intégration (prévision naïve, scénarios courts)."""
    from agent.config import deep_merge

    return deep_merge(cfg, {
        "forecast": {"model": "naive", "train_duration_s": 14400},
        "scenarios": {"S3": {"duration_s": 900}, "S1": {"duration_s": 900}},
        "experiment": {"warmup_s": 60},
    })
