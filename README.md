<div align="center">

# Agent hybride d'autoscaling de microservices

**Prévision probabiliste · contrôle prédictif (MPC) · garde-fou réactif HPA**

*Projet 8 — INSAT, RT4, module « Réseaux haut débit et applications »*

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-kind-326CE5?logo=kubernetes&logoColor=white)
![Linkerd](https://img.shields.io/badge/service%20mesh-Linkerd-2BEDA7?logo=linkerd&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-métriques-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-tableau%20de%20bord-F46800?logo=grafana&logoColor=white)
![k6](https://img.shields.io/badge/k6-charge-7D64FF?logo=k6&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest%20%2B%20hypothesis-0A9EDC?logo=pytest&logoColor=white)

</div>

> **« L'IA propose, le garde-fou dispose. »** L'agent prévoit la charge avec des quantiles
> calibrés, calcule le nombre de réplicas de chaque microservice par contrôle prédictif,
> puis un garde-fou impose le plancher réactif du HPA de Kubernetes. Invariant garanti à
> chaque pas de 15 s : **r_final ≥ r_HPA**. L'agent ne peut donc jamais provisionner moins
> que l'autoscaleur standard.

![Tableau de bord Grafana du projet pendant une exécution réelle](docs/images/grafana-s1-hybride.png)

<sub>**Capture réelle** du tableau de bord Grafana du projet (`deploy/monitoring/grafana-dashboard.json`)
pendant une exécution sur le cluster : scénario diurne S1, agent hybride, Online Boutique + Linkerd,
29/11/2026 de 01:14 à 01:40. En haut à droite, la décision de l'agent (trait plein) reste au-dessus du
plancher HPA fantôme (pointillés). En bas à droite, on voit quelle règle du garde-fou a tranché à chaque cycle.</sub>

## En bref

| | |
|---|---|
| **Problème** | Le HPA de Kubernetes réagit au CPU *déjà* consommé (cycle de 15 s, fenêtre de mesure), puis chaque pod met 6 à 26 s à devenir prêt (mesuré sur le banc). Pendant une rafale, les renforts arrivent donc après les violations de SLO. |
| **Idée** | Anticiper avec une prévision probabiliste de la charge, planifier les réplicas sur 5 min (MPC), et garder le HPA comme **plancher** de sécurité, jamais comme concurrent. |
| **Réalisé** | Agent complet (9 modules), simulateur calibré, banc Kubernetes réel (kind, Online Boutique, Linkerd, Prometheus, Grafana, k6), campagnes reproductibles, rapport statistique automatique, démo commentée. |
| **Évalué** | 150 + 27 exécutions dans le simulateur et 18 exécutions de 26 min sur le cluster réel. Trois bras comparés sur la même charge : HPA, IA seule, hybride. |

| Résultat clé | Simulateur | Cluster réel (kind + Linkerd) |
|---|---|---|
| Rafales S3, violations HPA → hybride (MPC) | 8 → 2 (**−88 %**), surcoût +62 % | 4 → 10, surcoût +60 % |
| Rafales S3, hybride avec contrôleur RL (PPO) | 7 → 4 (**−57 %**), surcoût **+3,9 %** | — |
| Charge diurne S1, violations HPA → hybride | 0 → 0, surcoût +7,9 % | 5 → 4, surcoût +5 % |
| Invariant ENF-04 (r_final ≥ r_HPA) | **0 violation** | **0 violation** |
| Latence de décision p99 (ENF-01 ≤ 1 s) | ≤ 954 ms (6 simulations en parallèle) | **≤ 99 ms** |

Le banc réel apporte une conclusion que le simulateur ne montrait pas. Sur un nœud unique, les
réplicas ajoutés par anticipation ne protègent pas le p99. Les requêtes lentes suivent les ajouts et
retraits de pods, et la fenêtre de stabilisation du garde-fou maintient le pic plusieurs minutes.
Analyse complète en [section 5.2](#52-cluster-kind--linkerd).

**Sommaire** : [1. Stratégie](#1-la-stratégie) · [2. Installation](#2-installation) ·
[3. Lancer le projet](#3-lancer-le-projet) · [4. Cluster réel](#4-sur-le-vrai-cluster-kubernetes-kind) ·
[5. Résultats](#5-résultats) · [6. Organisation](#6-organisation-du-dépôt) ·
Démo de soutenance : [docs/DEMO.md](docs/DEMO.md)

---

## 1. La stratégie

### 1.1 Une boucle MAPE-K toutes les 15 s

```mermaid
flowchart LR
    P[("Prometheus<br/>+ API Kubernetes")] -->|"toutes les 15 s"| C["M2 Collecteur<br/>charge λ, CPU, réplicas, p95/p99"]
    C --> F["M3 Prévision<br/>GBM quantile + calibration conforme<br/>q0,5 … q0,99 sur 5 min"]
    F --> M["M4 Contrôleur MPC<br/>réplicas : coût vs risque de SLO"]
    C -->|"CPU mesuré"| H["HPA fantôme<br/>plancher réactif r_HPA"]
    M -->|"r_IA (proposition)"| G{"M5 Garde-fou<br/>max(r_IA, r_HPA)<br/>refroidissement · hystérésis<br/>fenêtre · Δmax"}
    H -->|"r_HPA"| G
    G -->|"r_final"| A["M6 Actuateur<br/>PATCH deployments/scale"]
    A --> K[("Kubernetes")]
    G -. "décision, règle, latence" .-> J[("Journal<br/>Parquet / SQLite")]
```

1. **Prévoir (M3)** : quantiles {0,5 ; 0,9 ; 0,95 ; 0,99} de la charge entrante λ sur
   H = 20 pas (5 min). Un GBM « direct », avec un modèle par couple (horizon, quantile), soit 80
   arbres boostés. Une **calibration conforme** (CQR) corrige la couverture : pour q = 0,95, on
   passe de 0,89-0,91 brut à 0,95-0,965 calibré. Elle est recalibrée en ligne.
2. **Planifier (M4)** : pour chaque service s, la demande au pas k est
   D_k = ⌈(a_s · λ̃_α + b_s) / (ρ · c_s)⌉, évaluée à t + k + d_s pour tenir compte du délai de
   démarrage d_s. Les coefficients (a_s, b_s, d_s) sont **mesurés** par profilage sur le cluster.
   Le MPC minimise Σ w_c·r + w_v·(D − r)⁺ + w_d·Δr² par programmation dynamique exacte, puis
   applique la première décision. Une variante **RL** (PPO) est disponible.
3. **Protéger (M5)** : r = max(r_IA, r_HPA). À la hausse, la réaction est immédiate. À la baisse,
   s'appliquent un refroidissement, une hystérésis, une fenêtre de stabilisation et une baisse
   d'au plus Δmax par pas. Le plancher r_HPA est recalculé par un **HPA fantôme** à partir du CPU
   mesuré. Aucun objet HPA n'existe en mode agent, donc il n'y a jamais deux contrôleurs en conflit.
4. **Dégrader proprement (M7)** : si la prévision ou le contrôleur échoue ou dépasse le délai
   (500 ms dans le simulateur, 1000 ms sur le cluster), l'agent passe en **DÉGRADÉ** et garde le
   plancher HPA seul. Il revient en NOMINAL après 3 cycles corrects. Sans métriques CPU, il passe
   en **SÉCURITÉ** et gèle les réplicas.

### 1.2 Trois bras pour isoler l'apport de chaque couche

| Bras | Décision | Rôle dans l'évaluation |
|---|---|---|
| `hpa` | vrai HPA Kubernetes (CPU 60 %) | référence industrielle |
| `ia` | proposition du MPC appliquée telle quelle | valeur de la prédiction seule |
| `hybride` | MPC + garde-fou (plancher HPA) | la contribution du projet |

![Grafana : les trois bras sur la même charge en rafales, sur le cluster réel](docs/images/grafana-trois-bras-S3.png)

<sub>**Capture réelle** du tableau de bord Grafana `projet8-bras` (`deploy/monitoring/grafana-dashboard-bras.json`) :
les trois exécutions S3 de graine 3 de la campagne, recalées sur la même charge grâce au décalage
temporel par panneau de Grafana. Le HPA garde peu de réplicas et laisse passer la grande rafale
(p99 à 4,5 s vers 01:05). L'IA seule suit chaque rafale et oscille. L'hybride reste à 8 réplicas
presque toute l'exécution, sans pour autant éviter les pics de p99.</sub>

### 1.3 Les modules

| Module | Rôle | Code |
|---|---|---|
| M1 Banc d'essai | kind, Online Boutique, Linkerd, Prometheus, Grafana, k6, profils S1–S6 | `deploy/`, `agent/infra.py`, `loadgen/` |
| M2 Collecteur | PromQL + API K8s, repli metrics-server | `agent/collector.py` |
| M3 Prévision | SeasonalNaive, GBM quantile, LSTM ; calibration conforme (CQR) | `agent/forecast/` |
| M4 Contrôleur | MPC par programmation dynamique (exact), MILP avec budget, PPO | `agent/controllers/`, `agent/capacity.py` |
| M5 Garde-fou | HPA fantôme, refroidissement, hystérésis, fenêtre, Δmax | `agent/guard.py` |
| M6 Actuateur | PATCH idempotent de la sous-ressource `scale` | `agent/actuator.py` |
| M7 Orchestrateur | boucle 15 s, modes NOMINAL/DÉGRADÉ/SÉCURITÉ, campagnes | `agent/loop.py`, `agent/orchestrator.py` |
| M8 Évaluateur | indicateurs, bootstrap, figures, critères d'acceptation | `eval/` |
| M9 Analyste LLM | explications des violations, métriques citées vérifiées | `agent/explain.py` |

Correspondance détaillée livrable ↔ code : [docs/correspondance_livrable.md](docs/correspondance_livrable.md).

Deux **backends** partagent exactement le même code d'agent :

* **`sim`** : simulateur fluide calibré (`sim/cluster.py`). Il modélise le délai de démarrage
  des pods, les files d'attente, une latence M/M/1 par appel, les erreurs, et émule le vrai HPA.
  Aucun cluster n'est nécessaire, et les résultats sont reproductibles grâce aux graines.
* **`k8s`** : cluster kind réel avec Online Boutique (11 microservices gRPC), Linkerd, Prometheus et k6.

```mermaid
flowchart LR
    subgraph H["Poste (hôte)"]
        K6["k6 · modèle ouvert<br/>profils S1 / S3"]
        AG["Agent Python<br/>boucle 15 s"]
    end
    subgraph C["Cluster kind (Docker)"]
        subgraph B["namespace boutique · Linkerd (mTLS, équilibrage par requête)"]
            FE["frontend"] --> PC["productcatalog"]
            FE --> CU["currency"]
            FE --> CA["cart"]
            FE --> RE["recommendation"]
            FE --> CO["checkout"]
        end
        PR[("Prometheus")] --> GR["Grafana"]
        KS["kube-state-metrics<br/>cAdvisor"] --> PR
    end
    K6 -->|"HTTP"| FE
    K6 -->|"latence client :9646"| PR
    PR -->|"PromQL"| AG
    AG -->|"deployments/scale"| B
    AG -->|"/metrics :8000"| PR
```

---

## 2. Installation

Prérequis : **Python 3.11** (3.10 à 3.12 conviennent). Pour le cluster réel,
il faut en plus Docker Desktop (ou Docker sous Linux/WSL2), `kind` et `kubectl`.

```powershell
# Windows (PowerShell)
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-rl.txt        # optionnel : PyTorch CPU (RL, LSTM)
pip install -r requirements-loadgen.txt   # cluster réel uniquement : pont k6 -> Prometheus
```

```bash
# Linux / macOS / WSL2
python3.11 -m venv .venv && source .venv/bin/activate
make install            # + make install-rl (optionnel)
```

> Le dossier est dans OneDrive : pour éviter de synchroniser des milliers de
> fichiers, créez l'environnement virtuel hors de OneDrive (par ex.
> `py -3.11 -m venv C:\venvs\projet8`).

Installer kind et k6 sous Windows : `winget install Kubernetes.kind` et
`winget install k6 --source winget` (Linux/macOS : `brew install k6` ou le paquet
officiel, voir https://grafana.com/docs/k6/latest/set-up/install-k6/).

Pour le cluster réel, installer aussi la CLI **Linkerd** (service mesh, voir section 4).
`python -m agent up` la cherche dans le `PATH`, puis dans `%USERPROFILE%\linkerd.exe`
et `~/.linkerd2/bin/` :

```powershell
# Windows (PowerShell)
Invoke-WebRequest https://github.com/linkerd/linkerd2/releases/download/edge-26.11.2/linkerd2-cli-edge-26.11.2-windows.exe -OutFile "$env:USERPROFILE\linkerd.exe"
```

```bash
# Linux / macOS / WSL2 (script officiel, installe dans ~/.linkerd2/bin)
curl --proto '=https' --tlsv1.2 -sSfL https://run.linkerd.io/install-edge | sh
```

---

## 3. Lancer le projet

Toutes les commandes s'écrivent `python -m agent <commande>` (aide :
`python -m agent -h`). Sous Linux, un `make <cible>` équivalent existe.

### 3.1 Vérifier que tout fonctionne : les tests (≈ 3 min)

```powershell
python -m pytest                          # unitaires, propriétés, contrat, intégration, pannes
python -m pytest --cov                    # couverture (ENF-09)
```

### 3.2 Une expérience dans le simulateur (≈ 1 min)

```powershell
python -m agent sim -s S3 -a all --seed 1
```

Lance le scénario de rafales S3 pour les trois bras (`hpa`, `ia`, `hybride`) et
affiche : fenêtres en violation de SLO, p95/p99, réplicas-heures, inversions par
heure, latence de décision, nombre de violations de l'invariant et règles du
garde-fou déclenchées. Le premier lancement entraîne le prévisionniste (≈ 1 min),
qui est ensuite mis en cache dans `models/`.

Options utiles : `-s S1..S6`, `-a hpa|ia|hybride|all`, `--seed N`,
`--set controller.alpha=0.95` (n'importe quel paramètre de `configs/base.yaml`).

### 3.3 Démonstration rapide avec rapport (≈ 3 min)

```powershell
python -m agent campaign -c configs/quick.yaml -j 4
```

Écrit `runs/demo-rapide/rapport/resultats.md` et les figures PNG.

### 3.4 Campagne complète (plan d'expériences du livrable)

```powershell
python -m agent train                                  # prévision : naïf vs GBM, couverture
python -m agent profile                                # modèle de capacité (rampe S6)
python -m agent campaign -c configs/campaign_sim.yaml -j 6
python -m agent evaluate runs/campagne-sim             # (re)génère le rapport
```

Le plan contient 150 exécutions :
* ablation à trois bras sur S1–S5 avec 5 graines ;
* frontière coût/SLO selon α, avec et sans calibration conforme ;
* étude de stabilité selon T_cool ;
* effet du modèle de prévision (naïf contre GBM).

L'ordre est aléatoire et la campagne reprend là où elle s'est arrêtée.

Sorties dans `runs/campagne-sim/` :
* un dossier par exécution : `config.yaml`, `run.json`, `samples`, `decisions`, `forecasts`, `slo_windows`, `requests` (Parquet) ;
* `summary.csv` ;
* `journal.sqlite`, base au schéma du MPD (tables `experience`, `decision`, `fenetre_slo`, `prevision`…) ;
* `rapport/resultats.md`, les figures et `tableau_ablation.tex`, à inclure dans le rapport final.

### 3.5 Autres commandes

| Commande | Effet |
|---|---|
| `python -m agent train-rl --steps 200000` | entraîne la politique PPO ; ensuite `--set controller.type=rl` |
| `python -m agent explain runs/.../<exécution>` | explique les violations (LLM local Ollama, sinon règles) |
| `python -m agent reproduce runs/.../<exécution>` | rejoue une exécution et compare les indicateurs (ENF-07) |
| `python -m agent schema` | exporte les schémas JSON des contrats I1–I4 dans `docs/schemas/` |
| `python -m agent preflight` | vérifications avant une campagne sur cluster |
| `python -m agent repair-mesh` | redémarre Linkerd et les pods (certificats des proxys expirés) |
| `python -m agent demo [--k8s]` | démonstration commentée (section 3.6) |
| `python -m agent sim --set "faults=[{type: forecaster_error, start_s: 600, end_s: 900}]"` | injection de panne (mode DÉGRADÉ) |

### 3.6 Démonstration commentée (soutenance)

```powershell
python -m agent demo                 # simulateur, ≈ 2 min, aucun cluster requis
python -m agent demo --k8s --prepare # une fois, la veille : prévisionniste de la démo cluster (≈ 1 min)
python -m agent demo --k8s           # vrai cluster : Grafana + Online Boutique s'ouvrent, ≈ 11 min
```

Sur le cluster, la charge S3 est raccourcie : une rafale ×4 vers la 4e minute, puis une ×8 vers la
6e-7e (graine 3). Le tableau de bord Grafana `projet8` montre en direct la charge, la latence, les
réplicas, la décision face au plancher HPA et les règles du garde-fou.

La démo en simulateur se déroule en quatre temps :
1. le profil de rafales ;
2. l'agent hybride en direct, cycle par cycle : charge, prévision, proposition de l'IA, plancher
   HPA, décision, règle. Une panne du prévisionniste est injectée, et l'agent passe en mode DÉGRADÉ
   puis revient en NOMINAL ;
3. les trois bras sur la même charge (tableau + figure) ;
4. le rappel des résultats mesurés sur le cluster.

`--fast` supprime les pauses, et `--no-open` n'ouvre pas les figures. Le déroulé complet de la
soutenance (ce qu'il faut montrer et dire, plan de secours) est dans [docs/DEMO.md](docs/DEMO.md).

---

## 4. Sur le vrai cluster Kubernetes (kind)

```powershell
# 1. Démarrer Docker Desktop, puis déployer le banc (≈ 5-10 min la première fois)
#    (kind, Linkerd, Online Boutique avec proxy Linkerd, metrics-server, Prometheus, Grafana)
python -m agent up
#    Online Boutique : http://localhost:18080   Prometheus : http://localhost:9090   Grafana : http://localhost:3000

# 2. Profilage : coefficients (a_s, b_s) et délai de démarrage d_s réels
#    -> models/capacity_k8s_mesh.yaml (avec Linkerd) ou models/capacity_k8s.yaml (k8s.mesh=none)
python -m agent profile -c configs/k8s.yaml

# 3. Une expérience : k6 rejoue le profil, l'agent pilote les 6 services
python -m agent run -s S3 -a hybride --seed 1        # ou -a hpa / -a ia

# 4. Campagne (≈ 28 min par exécution, 18 exécutions ≈ 8,5 h : à lancer de nuit) et rapport
#    a) vérifications : alimentation, cluster, Linkerd, Prometheus, frontend, ports, modèles,
#       latence de décision mesurée, espace disque, durée estimée (aussi faites au lancement)
python -m agent preflight -c configs/campaign_k8s_linkerd.yaml
#    b) campagne : mise en veille automatique bloquée pendant toute la durée, exécutions non
#       exploitables (veille, métriques perdues, délais dépassés, k6 arrêté, banc en panne)
#       mises de côté dans _invalides/ et refaites automatiquement en fin de campagne (2 fois max.)
python -m agent k8s-campaign -c configs/campaign_k8s_linkerd.yaml
python -m agent evaluate runs/campagne-k8s-linkerd
#    Relancer la même commande reprend là où la campagne s'est arrêtée.
#    Frontend en erreur 500 après une veille > 24 h (certificats Linkerd expirés) :
python -m agent repair-mesh

# 5. Agent dans le cluster (pod + RBAC moindre privilège), puis secours
python -m agent deploy-agent --arm hybride
python -m agent fallback-hpa                          # arrête l'agent, réactive le HPA

python -m agent down                                  # supprime le cluster
```


<table>
<tr>
<td width="50%"><img src="docs/images/online-boutique.png" alt="Online Boutique"/></td>
<td width="50%"><img src="docs/images/grafana-s3-hybride.png" alt="Grafana pendant les rafales S3"/></td>
</tr>
<tr>
<td><sub><b>Capture réelle</b> : l'application testée, Online Boutique (Google, 11 microservices gRPC),
servie par le cluster kind sur http://localhost:18080.</sub></td>
<td><sub><b>Capture réelle</b> : le tableau de bord pendant une exécution en rafales (S3, hybride,
28/11/2026 de 21:40 à 22:07). On y voit le défaut mesuré en section 5.2 : entre les rafales, la
décision reste à 8 réplicas alors que le plancher HPA (pointillés) redescend à 2, et la règle
HYSTERESIS (jaune) domine. Le tableau de bord est importé automatiquement par
<code>python -m agent up</code> (uid <code>projet8</code>).</sub></td>
</tr>
</table>

![Prometheus : les quatre cibles de collecte du banc](docs/images/prometheus-cibles.png)

<sub>**Capture réelle** de Prometheus pendant une exécution : les quatre cibles collectées sont « UP ».
`agent-host` porte les métriques de l'agent (`:8000`), `loadgen` la latence vue client mesurée par k6
(`:9646`), `kube-state-metrics` les réplicas des déploiements, et `kubernetes-cadvisor` le CPU des pods.</sub>

Points importants :

* **service mesh Linkerd (obligatoire pour des résultats valides)**. Un Service Kubernetes
  répartit les *connexions*, pas les *requêtes*. Or le frontend d'Online Boutique garde une
  seule connexion gRPC persistante vers chaque service aval. Sans mesh, les réplicas ajoutés
  par l'autoscaleur, quel qu'il soit, ne reçoivent presque pas de trafic : un pod est bridé à
  95 % pendant que les autres restent inactifs. Linkerd répartit chaque requête entre tous les
  réplicas prêts. Pour la même raison, k6 ouvre une nouvelle connexion à chaque itération.
  Mesures et explications : [docs/diagnostic_equilibrage.md](docs/diagnostic_equilibrage.md).
  Sans mesh : `--set k8s.mesh=none` (c'est le cas de la campagne historique `configs/campaign_k8s.yaml`) ;
* **avant une campagne de nuit** : brancher le chargeur. Le `preflight` refuse de démarrer sur
  batterie, la campagne attend le secteur avant chaque exécution et invalide toute exécution qui
  passe sur batterie. Ne pas fermer le capot (la veille demandée n'est pas bloquée, seule la veille
  automatique l'est), suspendre la synchronisation OneDrive, fermer les applications lourdes ;
* délai de décision sur le cluster : **1000 ms** (`configs/k8s.yaml`, borne d'ENF-01). La
  prédiction du GBM en ligne passe par un parcours vectorisé des 80 modèles
  (`agent/forecast/fast_trees.py`), identique au bit près à scikit-learn : ≈ 15 ms au lieu de
  ≈ 200 à 450 ms. La décision complète prend ≈ 20 à 50 ms ;
* en modes `ia` et `hybride`, **aucun objet HPA** n'existe : le garde-fou recalcule
  la règle HPA (HPA fantôme) ; en mode `hpa`, le vrai HPA est créé ;
* k6 tourne sur l'hôte avec l'exécuteur `ramping-arrival-rate` (modèle ouvert : le
  débit suit le profil quelle que soit la latence) ; `loadgen/k6_runner.py` lit ses
  requêtes au fil de l'eau et exporte la latence vue client sur le port 9646,
  scrapé par Prometheus via `host.docker.internal` ;
* rejouer un profil à la main : `python -m loadgen.k6_runner runs/<exécution>/profile.csv` ;
* droits de l'agent (`deploy/agent/rbac.yaml`) : un `Role` dans `boutique` limité
  à get/list/watch sur `deployments` et `pods`, et get/patch sur `deployments/scale`.

---

## 5. Résultats

### 5.1 Simulateur

Campagne `configs/campaign_sim.yaml` (150 exécutions) et `configs/campaign_rl.yaml`
(27 exécutions). Valeurs : médianes sur les graines. Rapports complets :
`runs/campagne-sim/rapport/resultats.md`, `runs/campagne-rl/rapport/resultats.md`.

**Prévision (M3)**, jeu de test indépendant (`python -m agent train`) : le GBM
bat la référence naïve en perte pinball sur S1, S2 et S3. La calibration
conforme ramène la couverture au niveau visé : pour q = 0,95, la couverture
brute est de 0,89 / 0,91 / 0,90, et la couverture calibrée de **0,95 / 0,965 / 0,952**.

**Ablation avec le contrôleur MPC** (α = 0,9 ; 5 graines) :

| Scénario | Violations HPA → hybride | Surcoût réplicas-h | Commentaire |
|---|---|---|---|
| S1 diurne | 0 → 0 | +7,9 % | charge prévisible, le HPA suffit |
| S2 Azure | 1 → 0 | +17 % | |
| S3 rafales | 8 → 2 (**−88 %**) | +62 % | marge prédictive coûteuse |
| S4 goulot aval | 40 → 16 (**−60 %**) | +22 % | |
| S5 latence injectée | 45 → 46 | +8 % | la latence ajoutée ne se corrige pas en ajoutant des réplicas |

**Ablation avec le contrôleur RL (PPO)** (3 graines) :

| Scénario | Violations HPA / IA seule / hybride | Surcoût hybride |
|---|---|---|
| S1 | 0 / 11 / 0 | +0,3 % |
| S2 | 0 / 6 / 0 | +9,8 % |
| S3 | 7 / 10 / 4 (**−57 %**) | **+3,9 %** |

Les critères du livrable, vérifiés automatiquement par `eval/report.py` :

* **Invariant ENF-04** (r_final ≥ r_HPA) : **0 violation** sur l'ensemble des décisions
  hybrides. Il est aussi prouvé par les tests de propriétés (hypothesis).
* **Critère 2** (l'hybride n'est jamais significativement pire que le HPA) : **atteint** dans les deux campagnes.
* **Critère 1** (S3 : au moins −30 % de violations pour au plus +15 % de surcoût) : **atteint avec le RL**
  (−57 %, +3,9 %, IC large avec 3 graines). Il n'est **pas atteint avec le MPC à α = 0,9** :
  −88 % de violations, mais +62 % de surcoût. La frontière coût/SLO
  (`fig_frontiere.png`) montre ce compromis, et l'avantage de la calibration conforme,
  dont la courbe domine la version non calibrée.
* **ENF-06** (≤ 4 inversions/h/service hors rafales) : RL hybride 1,6 en médiane et 3,3 au maximum.
  MPC hybride 4,8, contre 3,8 pour le HPA : la fenêtre de stabilisation sur les candidats
  a fait passer la valeur de 7 à 24 à environ 5.
* **ENF-01** (latence de décision ≤ 1 s au p99) : environ 320 ms en médiane, 954 ms au pire, mesurés
  avec 6 simulations en parallèle sur le poste.
* **Pannes** : la panne du prévisionniste mène au mode DÉGRADÉ (plancher seul), avec retour en
  NOMINAL après 3 cycles. La perte des métriques CPU mène au mode SÉCURITÉ (gel). Le HPA fantôme
  et le vrai HPA donnent moins d'un réplica d'écart sur au moins 95 % des pas (tests d'intégration).

### 5.2 Cluster kind + Linkerd

La campagne `configs/campaign_k8s_linkerd.yaml` compte 18 exécutions : S1 et S3, 3 bras, 3 graines,
26 min chacune. Elle s'est déroulée du 28 au 29/11/2026, avec le contrôleur MPC à α = 0,9. Le rapport
complet est dans `runs/campagne-k8s-linkerd/rapport/resultats.md`. Valeurs : médiane [IC 95 % bootstrap]
sur les graines.

| Scénario | Bras | Violations (fenêtres 1 min sur 24) | Réplicas-h | p95 (ms) | Inversions/h |
|---|---|---|---|---|---|
| S1 | HPA | 5 [0 ; 16] | 10,72 | 168 | 2,9 |
| S1 | IA seule | 1 [0 ; 6] | 9,97 | 134 | 4,2 |
| S1 | Hybride | 4 [0 ; 7] | 11,27 | 252 | 3,3 |
| S3 | HPA | 4 [3 ; 7] | 7,12 | 240 | 4,2 |
| S3 | IA seule | 5 [5 ; 9] | 7,77 | 149 | 23,3 |
| S3 | Hybride | 10 [5 ; 11] | 11,08 | 151 | 7,1 |


![Prometheus : la nuit de campagne entière](docs/images/prometheus-campagne-nuit.png)

<sub>**Capture réelle** de Prometheus (heures UTC) : la nuit de campagne, du 28/11 13:45 au 29/11 00:45
UTC. En haut, la charge émise par k6 ; en bas, le total des réplicas prêts des 6 services pilotés. On
distingue les exécutions de 26 min qui se suivent : rampes diurnes S1 et rafales S3.</sub>

![Prometheus : décision de l'agent et plancher HPA pendant les rafales](docs/images/prometheus-decision-plancher.png)

<sub>**Capture réelle** de Prometheus (heures UTC), exécution S3 hybride de graine 3. En haut, la
charge ; en bas, `agent_replicas_final` (vert) et `agent_replicas_floor` (bleu-vert) pour le frontend.
La décision reste à 8 réplicas pendant que le plancher HPA redescend à 2 ou 3 entre les rafales :
c'est l'effet de la fenêtre de stabilisation expliqué ci-dessous.</sub>

* **Critère 1** (S3) : **non atteint**. L'hybride viole plus souvent que le HPA (10 fenêtres contre 4)
  et coûte 60 % de réplicas-heures en plus.
* **Critère 2** : **atteint au sens statistique**, car les IC se recouvrent largement avec 3 graines.
  Sur S3, la tendance est pourtant défavorable à l'hybride.
* **ENF-04** : 0 violation. **ENF-01** : p99 de la décision ≤ 99 ms. **ENF-06** (hors rafales,
  donc S1) : 3,3 inversions/h en médiane, 3,75 au maximum.

Ce qu'expliquent les journaux de décision :

* **Surcoût de l'hybride.** La fenêtre de stabilisation du garde-fou (`guard.window_on: candidat`,
  W = 180 s) retient le maximum des propositions de l'IA. Ces propositions oscillent (23 inversions/h
  pour l'IA seule sur S3). La baisse est ensuite limitée à un réplica par pas, avec 60 s de
  refroidissement. Après chaque rafale, l'hybride reste donc plusieurs minutes au pic : par exemple
  8 réplicas de productcatalog à 7 req/s, quand l'IA seule redescend à 2. La règle `HYSTERESIS`
  décide 280 des 576 décisions de S3/hybride/s3. Le simulateur montrait le même surcoût (+62 %).
* **Violations à faible charge.** Une fenêtre est en violation dès que **p99 > 600 ms**. À environ
  7 req/s, elle compte environ 400 requêtes : 5 requêtes lentes suffisent. Ces requêtes lentes se
  concentrent dans les 45 s qui suivent un ajout ou un retrait de pods. À faible charge, le taux de
  violation monte aussi avec le nombre total de réplicas, tous bras confondus : 4 % jusqu'à
  10 réplicas, 24 à 34 % au-delà de 15. Pendant ce temps, le nœud n'est pas saturé (moins d'un cœur
  sur 16, 4 Go sur 8). Sur un banc à un seul nœud, sur-provisionner ne protège donc pas le p99,
  et peut même le dégrader.
* **Qualité des mesures.** 5 exécutions de la première passe ont été mises de côté a posteriori et
  refaites ; elles sont conservées dans `_invalides/` avec leur raison :
  - 3 tournaient sur batterie (processeur bridé, veille connectée) ;
  - 1 a subi un blocage d'environ 75 s pendant une installation Windows Update ;
  - 1 a vu la boucle de l'agent gelée 21 s.

  Depuis, la campagne attend le secteur avant chaque exécution et invalide toute exécution qui passe
  sur batterie. Le seuil de retard de la boucle est descendu à un pas (15 s). Le coût CPU par requête
  (≈ 30 à 46 m/(req/s) sur un poste au repos) reste un bon indicateur de contention du poste.

**Test de `guard.window_on: hpa` dans le simulateur** (5 graines, S1 et S3 ; deux profils de
charge : celui du simulateur et celui du cluster) :

| Profil de charge | Hybride S3 : surcoût réplicas-h, `candidat` → `hpa` | Violations S3 (médiane) | Inversions/h S3 | Inversions/h S1 |
|---|---|---|---|---|
| simulateur | +59 % → **+28 %** | 2 → 2 | 12 → 22 | 4,8 → **7,3** |
| cluster | +59 % → **+23 %** | 0 → 0 | 7 → 21 | 3,75 → 3,75 |

Stabiliser sur le seul plancher HPA divise le surcoût par plus de deux, sans perdre en violations.
En contrepartie, les inversions doublent pendant les rafales, et ENF-06 est dépassé sur S1 avec le
profil du simulateur. C'est pour cette raison que la fenêtre sur les candidats avait été retenue
(section 5.1). Le critère 1 reste non atteint (+23 % > +15 %). Le simulateur ne reproduit pas non
plus l'effet observé sur le cluster : là-bas, les requêtes lentes suivent les ajouts et retraits de
pods, et doubler les inversions risquerait donc d'y dégrader le p99. Cette variante n'a pas été
rejouée sur le cluster.

Autres pistes : lisser la proposition de l'IA avant le garde-fou, ou utiliser le contrôleur RL,
qui atteignait le critère 1 dans le simulateur.

---

## 6. Organisation du dépôt

```
agent/        modules M2 à M7, M9, contrats, configuration, CLI, démo (demo.py)
sim/          simulateur fluide, émulateur HPA, environnement RL, PPO
eval/         indicateurs, statistiques, figures, rapport
loadgen/      profils S1–S6, scénario k6, téléchargement de traces
deploy/       kind, Prometheus, kube-state-metrics, Grafana (+ tableau de bord), RBAC, pod agent
configs/      base.yaml (tous les paramètres), quick, campaign_sim, k8s, campaign_k8s
tests/        unitaires, propriétés (hypothesis), contrat, intégration, pannes
docs/         correspondance livrable ↔ code, schémas JSON, DEMO.md, images/ (captures réelles Grafana, Prometheus, Online Boutique)
Makefile, Dockerfile, .github/workflows/ci.yml
```
