# Correspondance livrable 1 ↔ code

| Élément du livrable | Fichier(s) |
|---|---|
| M1 Banc d'essai (EF-01..04) | `deploy/`, `agent/infra.py`, `loadgen/` |
| Service mesh Linkerd (répartition par requête, ajout hors livrable) | `agent/infra.py::install_mesh`, `docs/diagnostic_equilibrage.md` |
| M2 Collecteur, repli metrics.k8s.io (EF-02) | `agent/collector.py` |
| M3 Prévisionniste : SeasonalNaive, QuantileGBM, QuantileLSTM, CQR (EF-05..07) | `agent/forecast/` |
| M4 Contrôleur : MPC (DP exacte, MILP avec budget), RL PPO, modèle de capacité (EF-08..10) | `agent/controllers/`, `agent/capacity.py`, `sim/env.py`, `sim/ppo.py` |
| M5 Garde-fou : HPA fantôme, refroidissement, hystérésis, fenêtre, Δmax (EF-11..13) | `agent/guard.py` |
| M6 Actuateur idempotent, sous-ressource `scale` (EF-14) | `agent/actuator.py` |
| M7 Orchestrateur : boucle, modes, campagnes, journal (EF-15..17) | `agent/loop.py`, `agent/orchestrator.py`, `agent/journal.py` |
| M8 Évaluateur : indicateurs, statistiques, figures (EF-18..19) | `eval/` |
| M9 Analyste LLM, lecture seule, vérification des métriques citées (EF-20) | `agent/explain.py` |
| Contrats I1..I4 (pydantic, schéma JSON versionné, ENF-12) | `agent/contracts.py`, `python -m agent schema` |
| Diagramme d'états NOMINAL / DÉGRADÉ / SÉCURITÉ | `agent/loop.py` (`ControlLoop.step`) |
| Algorithme 1 (MPC par programmation dynamique) | `agent/controllers/mpc.py::solve_dp` |
| Algorithme 2 (garde-fou) | `agent/guard.py::Guard._decide` |
| Équation (1) modèle de capacité | `agent/capacity.py::CapacityModel.required` |
| Équation (2) MPC | `agent/controllers/mpc.py` |
| Simulateur fluide (file, délai de démarrage, latence) | `sim/cluster.py` ; HPA réel émulé : `sim/hpa_emulator.py` |
| MCD / MLD / MPD (SQLite) | `agent/journal.py` (DDL) |
| RBAC moindre privilège (ENF-08) | `deploy/agent/rbac.yaml` |
| Observabilité `/metrics`, `agent_step_seconds` (ENF-10, section 4.9) | `agent/telemetry.py` |
| Diagramme de déploiement (namespaces boutique / monitoring / autoscaler) | `deploy/` |
| Scénarios S1..S6 | `loadgen/profiles.py` |
| Stratégie de tests (unitaires, propriétés, contrat, intégration, conformité HPA, pannes) | `tests/` |
| Plan d'expériences et ablations | `configs/campaign_sim.yaml`, `configs/campaign_k8s.yaml` |
| Critères d'acceptation (section 2.8) | `eval/report.py` (vérification automatique) |
| `make reproduce EXP=<id>` (ENF-07) | `python -m agent reproduce <répertoire>` |
| `make fallback-hpa` | `python -m agent fallback-hpa` |

## Écarts assumés par rapport au livrable (étude de stabilité, rôle T7)

Le livrable indique que les paramètres du garde-fou sont « à régler par T7 dans
l'étude de stabilité ». Les choix retenus après cette étude (voir README,
section Résultats) :

1. **Fenêtre de stabilisation sur les candidats** (`guard.window_on: candidat`) :
   à la baisse, on ne descend pas sous le maximum, sur W, des candidats
   max(r_prop, r_HPA) (et non des seuls r_HPA). C'est le mécanisme de la fenêtre
   de stabilisation du HPA appliqué à l'agent ; il supprime les oscillations dues
   au bruit de prévision (ENF-06). L'option `window_on: hpa` restaure la version
   du livrable.
2. **Paramètres de descente** (refroidissement, Δmax à la baisse) ajustés : avec
   T_cool = 120 s entre deux baisses et Δmax = 1, la descente après une rafale ×8
   prend plus de 10 minutes et le surcoût explose. Valeurs retenues dans
   `configs/base.yaml`.
3. **Délai de 500 ms** : appliqué en temps réel sur le cluster ; dans le
   simulateur (temps virtuel), seul le dépassement injecté (`forecaster_slow`)
   le déclenche, afin que les résultats soient reproductibles.
