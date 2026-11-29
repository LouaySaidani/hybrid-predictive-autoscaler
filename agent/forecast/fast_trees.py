"""Prédiction rapide d'un lot de HistGradientBoostingRegressor sur UNE ligne (ENF-01).

En ligne, le GBM « direct » évalue H x Q = 80 modèles de 120 arbres sur une seule
ligne : scikit-learn fait alors 9 600 appels Cython (≈ 200 ms, dont l'essentiel
en surcoût d'appel). Ici, tous les arbres sont empilés dans des tableaux NumPy et
parcourus simultanément, niveau par niveau (≈ 1 ms).

Résultat identique au bit près à ``model.predict`` : même règle de partage que
``sklearn/ensemble/_hist_gradient_boosting/_predictor.pyx`` (NaN -> côté
``missing_go_to_left``, sinon ``x <= seuil`` -> gauche) et même ordre de sommation
(prédiction de base, puis ajout des arbres itération par itération).
"""
from __future__ import annotations

import numpy as np


class FastForest:
    def __init__(self, models: list):
        if not models:
            raise ValueError("aucun modèle")
        feats, thr, mgl, left, right, leaf, value = [], [], [], [], [], [], []
        n_iter = max(len(m._predictors) for m in models)
        # nœud 0 : feuille de valeur nulle, utilisée pour compléter les modèles à moins d'itérations
        feats.append(np.zeros(1, np.int64)); thr.append(np.zeros(1)); mgl.append(np.zeros(1, bool))
        left.append(np.zeros(1, np.int64)); right.append(np.zeros(1, np.int64)); leaf.append(np.ones(1, bool))
        value.append(np.zeros(1))
        offset = 1
        roots = np.zeros((len(models), n_iter), np.int64)
        base = np.zeros(len(models))
        max_depth = 0
        for j, m in enumerate(models):
            if getattr(m, "n_trees_per_iteration_", 1) != 1 or getattr(m, "is_categorical_", None) is not None:
                raise ValueError("modèle non pris en charge (catégoriel ou multi-sorties)")
            base[j] = float(np.asarray(m._baseline_prediction).ravel()[0])
            for i, preds in enumerate(m._predictors):
                nodes = preds[0].nodes
                if nodes["is_categorical"].any():
                    raise ValueError("nœud catégoriel non pris en charge")
                n = len(nodes)
                roots[j, i] = offset
                feats.append(nodes["feature_idx"].astype(np.int64))
                thr.append(nodes["num_threshold"].astype(np.float64))
                mgl.append(nodes["missing_go_to_left"].astype(bool))
                left.append(nodes["left"].astype(np.int64) + offset)
                right.append(nodes["right"].astype(np.int64) + offset)
                leaf.append(nodes["is_leaf"].astype(bool))
                value.append(nodes["value"].astype(np.float64))
                max_depth = max(max_depth, int(nodes["depth"].max()))
                offset += n
        self.feat = np.concatenate(feats)
        self.thr = np.concatenate(thr)
        self.mgl = np.concatenate(mgl)
        self.left = np.concatenate(left)
        self.right = np.concatenate(right)
        self.leaf = np.concatenate(leaf)
        self.value = np.concatenate(value)
        self.roots = roots.ravel()
        self.shape = roots.shape
        self.base = base
        self.max_depth = max_depth

    def predict_row(self, x: np.ndarray) -> np.ndarray:
        """Prédictions des M modèles pour une ligne x (n_features,) -> (M,)."""
        x = np.ascontiguousarray(x, dtype=np.float64).ravel()
        idx = self.roots.copy()
        for _ in range(self.max_depth + 1):
            is_leaf = self.leaf[idx]
            if is_leaf.all():
                break
            v = x[self.feat[idx]]
            nan = np.isnan(v)
            go_left = np.where(nan, self.mgl[idx], v <= self.thr[idx])
            nxt = np.where(go_left, self.left[idx], self.right[idx])
            idx = np.where(is_leaf, idx, nxt)
        vals = self.value[idx].reshape(self.shape)
        out = self.base.copy()
        for i in range(self.shape[1]):              # même ordre de sommation que scikit-learn
            out += vals[:, i]
        return out
