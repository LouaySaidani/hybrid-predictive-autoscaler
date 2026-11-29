# Diagnostic : pourquoi ajouter des réplicas ne réduisait pas la latence

*Campagne `campagne-k8s` (2026-11-24, 18 exécutions) et tests de diagnostic (2026-11-25).*

## 1. Le symptôme

Sur le cluster kind, les trois stratégies (HPA, IA seule, hybride) obtiennent le même
nombre de fenêtres en violation du SLO (S1 : 14–15 sur 24 ; S3 : 4 sur 24), alors que
l'hybride provisionne nettement plus de réplicas (+23 % en S1, +76 % en S3). Au pic de S1
(≈ 54 req/s), l'hybride a 8 frontends contre 6 pour le HPA, sans gain de latence.

Ce n'est pas un effet de la machine : les violations sont uniformes de 16 h à minuit, et le
nœud kind n'utilise que ≈ 2 cœurs sur 16.

## 2. Les tests

Charge constante de 54 req/s (pic de S1), 5 min, mesures sur une fenêtre stable de 192 s.
Mêmes réplicas finaux dans tous les tests : frontend 8, currencyservice 6,
productcatalogservice 4, recommendationservice 3, cartservice 2, checkoutservice 1.
CPU et bridage (CFS throttling) lus directement dans les cgroups du nœud kind.

| Test | Historique des réplicas | Connexions k6 | Linkerd | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---|---|---|---|---|
| A | pods déjà en place avant la charge | keep-alive | non | 16 | 188 | 397 |
| C | **comme la campagne** : 1 réplica, charge, puis montée en échelle | keep-alive | non | 992 | 2 306 | 2 930 |
| D | comme la campagne | 1 connexion par itération | non | 511 | 2 264 | 2 918 |
| E | comme la campagne | 1 connexion par itération | **oui** | **45** | **123** | **220** |

Répartition du CPU entre les pods d'un même service :

| Test | frontend (8 pods) | currencyservice (6 pods) | productcatalogservice (4 pods) |
|---|---|---|---|
| C | 1 pod à 197 m (bridé à 99 %), 7 pods entre 0 et 15 m | 1 pod à 154 m (bridé à 41 %), 5 pods à ≈ 1 m | 1 pod à 85 m, 3 pods à ≈ 0 m |
| D | 8 pods entre 65 et 71 m ✅ | 1 pod à 198 m (bridé à 95 %), 5 pods à ≈ 1 m | 1 pod à 164 m (bridé à 43 %), 3 pods à ≈ 0 m |
| E | 8 pods entre 139 et 155 m ✅ | 6 pods entre 102 et 128 m ✅ | 4 pods entre 85 et 94 m ✅ |

## 3. La cause

Un Service Kubernetes (kube-proxy) répartit les **connexions TCP**, pas les **requêtes** :

1. **k6 → frontend** : les connexions keep-alive ouvertes au début du run, quand il n'y avait
   qu'un frontend, y restent attachées. Les frontends ajoutés ensuite ne reçoivent presque rien
   (test C).
2. **frontend → services gRPC** : chaque frontend ouvre une seule connexion HTTP/2 persistante
   par service aval, vers le pod qui existait à ce moment-là. Les réplicas ajoutés ensuite
   restent inutilisés (test D), alors que le pod d'origine est bridé par sa limite CPU.

Chaque exécution de la campagne commençant à `r_min`, les réplicas ajoutés par **les trois
stratégies** étaient en grande partie inutiles. La campagne compare donc des décisions de
dimensionnement qui n'avaient presque pas d'effet sur la latence. Elle ne permet de conclure ni
que l'IA est meilleure que le HPA, ni qu'elle est moins bonne. En revanche, elle valide la
fiabilité de l'agent : invariant r_final ≥ r_HPA jamais violé, latence de décision ≤ 0,52 s,
anticipation de la montée de charge, oscillations divisées par 2 par le garde-fou.

Le simulateur suppose une répartition parfaite entre réplicas, ce qui explique l'écart entre
les résultats simulés et ceux du cluster.

## 4. Les corrections

1. **k6** : `noVUConnectionReuse: true` (`loadgen/k6_boutique.js`). Chaque itération ouvre
   une nouvelle connexion, comme un nouveau visiteur.
2. **Service mesh Linkerd** (proxy injecté dans le namespace `boutique`) : le proxy répartit
   chaque requête gRPC entre tous les réplicas prêts, y compris ceux qui viennent d'être créés,
   sans modifier le code d'Online Boutique.

Le proxy consomme du CPU, qui est compté par le HPA et par le collecteur. Les coefficients de
capacité ont donc été remesurés avec le mesh (`models/capacity_k8s_mesh.yaml`) ; par exemple,
le coefficient a du frontend passe de 8,3 à 21,8 m par req/s.

Validation : `configs/campaign_k8s_mesh.yaml` (S3 raccourci, graine 1, trois stratégies),
résultats dans `runs/campagne-k8s-mesh/`.

| S3, graine 1, avec Linkerd | Violations (fenêtres de 1 min) | p95 (ms) | p99 (ms) | Erreurs | Réplicas-heures | Inversions/h |
|---|---|---|---|---|---|---|
| HPA | 3 / 14 | 371 | 1 174 | 0,5 % | 6,30 | 3,6 |
| IA seule | 7 / 14 | 2 548 | 5 002 | 3,3 % | 3,41 | 14,3 |
| **Hybride** | **1 / 14** | **88** | **179** | 0,1 % | **5,60** | 6,4 |

Une fois la répartition de charge corrigée, l'hybride a 67 % de violations en moins que le HPA,
pour un coût inférieur de 11 %. L'IA seule est la moins chère, mais elle sous-dimensionne et
viole le SLO : c'est le garde-fou (plancher HPA, fenêtre de stabilisation) qui transforme la
prévision en gain réel. Limite : une seule graine sur un S3 raccourci. Ce résultat est
indicatif et n'est pas statistiquement établi.

## 5. Leçon

Un autoscaler, même prédictif, n'améliore la latence que si les nouveaux réplicas reçoivent du
trafic. Avec des protocoles à connexions persistantes (HTTP keep-alive, gRPC), cela impose un
équilibrage **par requête** (L7 : service mesh ou équilibrage côté client) et pas seulement
**par connexion** (L4 : kube-proxy).
