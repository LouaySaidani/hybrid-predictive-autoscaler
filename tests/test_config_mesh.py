"""Choix du modèle de capacité selon le backend et le service mesh."""
import pytest

from agent.config import ConfigError, capacity_path, load_config, mesh_of


def test_simulateur_ignore_le_mesh():
    cfg = load_config("configs/base.yaml")
    assert mesh_of(cfg) == "none"
    assert capacity_path(cfg).name == "capacity_sim.yaml"


@pytest.mark.parametrize("mesh, fichier", [("linkerd", "capacity_k8s_mesh.yaml"), ("none", "capacity_k8s.yaml")])
def test_cluster_choisit_le_modele_du_mesh(mesh, fichier):
    cfg = load_config("configs/k8s.yaml", [f"k8s.mesh={mesh}"])
    assert mesh_of(cfg) == mesh
    assert capacity_path(cfg).name == fichier


def test_campagne_historique_sans_mesh():
    assert mesh_of(load_config("configs/campaign_k8s.yaml")) == "none"
    assert mesh_of(load_config("configs/campaign_k8s_linkerd.yaml")) == "linkerd"


def test_mesh_inconnu_refuse():
    with pytest.raises(ConfigError):
        load_config("configs/k8s.yaml", ["k8s.mesh=istio"])
