# Démonstration de soutenance : déroulé

Durée visée : **15 min**, soit 5 min de diaporama, 8 min de démo et 2 min de résultats, puis les
questions. Deux démos sont prêtes :

| Commande | Durée | Besoin | Montre |
|---|---|---|---|
| `python -m agent demo` | ≈ 2 min | rien (simulateur) | la stratégie, cycle par cycle, la panne et les 3 bras |
| `python -m agent demo --k8s` | ≈ 11 min | cluster démarré | le vrai banc : k6, Online Boutique, Linkerd, Grafana en direct |

Diaporama de soutenance : artefact « Soutenance — Agent hybride d'autoscaling », 15 diapositives avec
notes de l'orateur, exportable en PDF ou PowerPoint.

---

## 1. Préparation

**La veille**

```powershell
python -m pytest -q                       # tout doit passer
python -m agent demo --fast --no-open     # répétition du simulateur (≈ 45 s)
python -m agent demo --k8s --prepare      # entraîne le prévisionniste de la démo cluster (≈ 1 min, une fois)
```

La démo cluster utilise une charge S3 raccourcie : une rafale ×4 vers la 4e minute, puis une ×8 vers la
6e-7e (graine 3). Dans le profil de la campagne, la première rafale n'arrive qu'à 6 min.

**30 minutes avant**

1. Brancher le chargeur. Sur batterie, Windows bride le processeur : la démo cluster continue,
   mais affiche « mesures indicatives ».
2. Fermer les applications lourdes, suspendre OneDrive et Windows Update.
3. Démarrer Docker Desktop, puis vérifier le banc :
   ```powershell
   python -m agent status
   python -m agent preflight          # tout en [OK] ; frontend en 500 -> python -m agent repair-mesh
   ```
4. Ouvrir à l'avance, dans le navigateur :
   * Grafana : http://localhost:3000/d/projet8 (période « Last 15 minutes », rafraîchissement 5 s) ;
   * Online Boutique : http://localhost:18080 ;
   * le README sur GitHub (captures et figures de secours).
5. Terminal : police agrandie (Ctrl + molette), fenêtre de 110 colonnes au moins.

---

## 2. Déroulé

### Étape 1 : le problème (diaporama, 2 min)

> « Le HPA de Kubernetes réagit au CPU déjà consommé. Il le mesure toutes les 15 s, puis chaque nouveau
> pod met 6 à 26 s à devenir prêt (mesuré sur notre banc). Pendant une rafale, les renforts arrivent
> donc trop tard, et la latence explose. Notre idée : prévoir la charge, planifier les réplicas à
> l'avance, mais sans jamais faire moins bien que le HPA. »

### Étape 2 : la stratégie en direct (simulateur, 3 min)

```powershell
python -m agent demo
```

À commenter pendant le défilement :

* **le profil de charge** (sparkline) : une base faible et des rafales ×2, ×4, ×8 ;
* **chaque ligne est un cycle de 15 s** pour le frontend : la charge, la prévision q0,9, ce que
  propose l'IA (MPC), le plancher calculé par le HPA fantôme, puis la décision finale et la règle
  qui l'a imposée.
  * `IA` : la proposition de l'IA est appliquée.
  * `PLANCHER` : le HPA impose plus que l'IA.
  * `HYSTERESIS`, `REFROID` : le garde-fou freine une baisse.
* **la panne injectée** (vers la minute 21) : « le prévisionniste tombe en panne, l'agent passe en
  DÉGRADÉ, le plancher HPA prend le relais, puis il revient en NOMINAL après 3 cycles corrects ».
  C'est la propriété de sûreté : r_final ≥ r_HPA, 0 violation.
* **le tableau des trois bras** sur exactement la même charge. Le HPA a des violations. L'IA seule
  en a moins, mais oscille (inversions/h élevées). L'hybride n'a aucune violation, pour un coût
  plus élevé.
* **la figure** qui s'ouvre : le HPA monte en retard, l'IA oscille, l'hybride anticipe.

### Étape 3 : le vrai banc (cluster, 6-8 min)

```powershell
python -m agent demo --k8s --minutes 6
```

Pendant les 2 min d'échauffement :

* montrer **Online Boutique** dans le navigateur : « une vraie application de 11 microservices gRPC,
  dans un cluster kind, chaque pod avec son proxy Linkerd » ;
* expliquer **Linkerd** : sans mesh, un Service Kubernetes répartit les *connexions* et non les
  requêtes, donc les réplicas ajoutés ne reçoivent pas de trafic (voir docs/diagnostic_equilibrage.md) ;
* montrer **Grafana** : charge k6 (modèle ouvert), latence vue client avec les seuils SLO, réplicas
  prêts, décision de l'agent face au plancher, règles appliquées.

Quand les rafales arrivent : montrer la charge qui monte, les réplicas qui suivent, et le panneau
« décision vs plancher HPA » où le trait plein reste au-dessus des pointillés.

### Étape 4 : les résultats et leur lecture honnête (2 min)

Diapositive des résultats, ou section 5 du README :

* **simulateur** : sur les rafales, −88 % de violations avec le MPC, mais +62 % de coût. Le RL
  atteint le critère 1 (−57 % de violations pour +3,9 %) ;
* **cluster réel** : invariant respecté (0 violation), décision en moins de 100 ms. En revanche,
  sur S3, l'hybride fait moins bien que le HPA (10 fenêtres contre 4, +60 % de coût) ;
* **pourquoi** : la fenêtre de stabilisation garde le pic plusieurs minutes (capture Grafana S3),
  et sur un nœud unique, les réplicas en plus ne protègent pas le p99. Les requêtes lentes suivent
  les ajouts et retraits de pods ;
* **ce qu'on en retient** : le garde-fou garantit la sûreté, et l'efficacité dépend du réglage de
  la stabilisation. Testé dans le simulateur, `window_on: hpa` divise le surcoût par plus de deux,
  mais double les inversions.

---

## 3. Plan de secours

| Problème | Réaction |
|---|---|
| Docker / cluster ne démarre pas | Démo simulateur seule, puis captures réelles du README (`docs/images/`). |
| Frontend en erreur 500 (« service in fail-fast ») | `python -m agent repair-mesh` (≈ 2 min) : certificats Linkerd expirés après une longue veille. |
| `preflight` signale un port occupé (9646 / 8000) | Fermer l'ancienne démo ou l'ancien k6 (`Get-Process k6, python`). |
| Grafana vide | Vérifier la période (« Last 15 minutes ») ; `python -c "from agent.infra import import_grafana_dashboard as f; f()"`. |
| PC sur batterie | Brancher. La démo continue, en signalant « mesures indicatives ». |
| Manque de temps | `python -m agent demo --fast` (≈ 45 s), puis la figure. |

---

## 4. Questions probables

**Pourquoi garder le HPA comme plancher plutôt que de faire confiance à l'IA ?**
Une prévision peut se tromper, ou le modèle peut tomber en panne. Le plancher garantit que l'agent
ne provisionne jamais moins que l'outil standard (invariant ENF-04). Il est vérifié à chaque
décision, par des tests de propriétés (hypothesis) et dans les journaux : 0 violation.

**Pourquoi des quantiles et une calibration conforme ?**
Provisionner sur la moyenne sous-dimensionne une fois sur deux. Le quantile α règle le compromis
coût/risque, et la calibration conforme garantit que q0,95 couvre vraiment 95 % des cas (0,89
brut, 0,95 calibré). La frontière coût/SLO montre que la version calibrée domine.

**Pourquoi un MPC ?**
Le délai de démarrage d_s impose de décider à t pour la charge à t + d_s. Le MPC optimise sur 5 min
le coût, le risque de SLO et les changements (programmation dynamique exacte, < 100 ms).

**Pourquoi l'hybride est-il moins bon que le HPA sur le cluster en S3 ?**
Les journaux de décision le montrent. La fenêtre de stabilisation sur les candidats garde le
maximum des propositions de l'IA pendant 180 s, puis la baisse est limitée à 1 réplica par pas. À
faible charge, l'agent reste donc à 8 réplicas quand l'IA seule redescend à 2. Sur un nœud unique,
plus de réplicas et plus de changements de réplicas dégradent le p99. C'est un résultat mesuré,
diagnostiqué et documenté. Piste : stabiliser sur le seul plancher HPA, ou le contrôleur RL.

**Les mesures sur un portable sont-elles fiables ?**
Elles ont été contrôlées. 5 exécutions faussées (batterie, Windows Update, gel du poste) ont été
détectées a posteriori et refaites. La campagne attend désormais le secteur et invalide toute
exécution qui passe sur batterie. Chaque bras a 3 graines, avec des IC bootstrap.

**Que se passe-t-il si Prometheus tombe ?**
L'agent bascule sur metrics-server pour le CPU. Sans aucune métrique CPU, il passe en mode SÉCURITÉ
et gèle les réplicas (aucune baisse). Ces cas sont couverts par les tests de pannes.
