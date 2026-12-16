"""Modelo que estima la probabilidad de que un reclamo resulte FUNDADO.

Validación temporal: se entrena con reclamos presentados hasta 2024 y se evalúa
en los presentados en 2025 (lo que vería el modelo en producción).

Solo se usan variables conocidas al momento de presentar el reclamo. Se excluyen:
* TRASLADADO: es un estado posterior a la presentación y, en estos datos, todo reclamo trasladado
  queda "Pendiente", así que es constante en la población modelada (fuga + variable inútil).
* N_CLASIF: el número de causas puede completarse durante la investigación (los pendientes tienen
  más causas registradas en promedio), así que no se garantiza que exista al presentar.

Pregunta que responde: entre los reclamos que llegan a una decisión de fondo (se excluye el 38 %
concluido anticipadamente, una selección no aleatoria), ¿qué tan asociado está cada atributo con
que la propia institución reclamada califique el reclamo como fundado? Es autocalificación: el peso
del establecimiento refleja en parte cómo califica cada institución, no el mérito del reclamo.
El modelo describe asociaciones históricas; no dice por qué un reclamo resulta fundado.
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from .features import CATEGORICAS

NUMERICAS = ["DIA_SEMANA"]
FEATURES = CATEGORICAS + NUMERICAS
SIN_ESTABLECIMIENTO = [c for c in FEATURES if c != "CO_ADMIN_SUCE"]


@dataclass
class Particion:
    train: pd.DataFrame
    test: pd.DataFrame


def particion_temporal(df: pd.DataFrame, anio_test: int = 2025) -> Particion:
    d = df[df["Y_FUNDADO"].notna() & df["FE_PRESEN_RECLA"].notna()]
    train = d[d["ANIO_PRESEN"].between(2021, anio_test - 1)]
    test = d[d["ANIO_PRESEN"] == anio_test]
    return Particion(train, test)


def _cat(X: pd.DataFrame, categorias: dict | None = None,
         features: list[str] = FEATURES) -> tuple[pd.DataFrame, dict]:
    X = X[features].copy()
    categorias = categorias or {}
    for c in [c for c in CATEGORICAS if c in features]:
        s = X[c].astype("string").fillna("Sin dato")
        if c not in categorias:
            vc = s.value_counts()
            categorias[c] = list(vc[vc >= 30].index) + ["Otro"]
        s = s.where(s.isin(categorias[c]), "Otro")
        X[c] = pd.Categorical(s, categories=categorias[c])
    return X, categorias


def metricas(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "prevalencia": float(np.mean(y)),
    }


def ic_bootstrap(y: np.ndarray, p: np.ndarray, n: int = 500, seed: int = 7) -> dict[str, list[float]]:
    """IC 95 % por bootstrap (remuestreo de reclamos del test) para ROC-AUC, PR-AUC y Brier."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    res = {"roc_auc": [], "pr_auc": [], "brier": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        m = metricas(y[i], p[i])
        for k in res:
            res[k].append(m[k])
    return {k: [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)]
            for k, v in res.items()}


def baseline_logistica(part: Particion, features: list[str] = FEATURES) -> tuple[object, dict]:
    Xtr, cats = _cat(part.train, features=features)
    Xte, _ = _cat(part.test, cats, features)
    ct = ColumnTransformer([
        ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=30),
         [c for c in CATEGORICAS if c in features]),
    ], remainder="passthrough")
    m = make_pipeline(ct, LogisticRegression(max_iter=2000, C=0.5))
    m.fit(Xtr, part.train["Y_FUNDADO"])
    return m, metricas(part.test["Y_FUNDADO"].values, m.predict_proba(Xte)[:, 1])


def lightgbm(part: Particion, seed: int = 7,
             features: list[str] = FEATURES) -> tuple[lgb.LGBMClassifier, dict, dict, pd.DataFrame]:
    Xtr, cats = _cat(part.train, features=features)
    Xte, _ = _cat(part.test, cats, features)
    ytr = part.train["Y_FUNDADO"].values
    # validación interna: último 15 % temporal del entrenamiento para early stopping
    orden = np.argsort(part.train["FE_PRESEN_RECLA"].values)
    corte = int(len(orden) * 0.85)
    i_fit, i_val = orden[:corte], orden[corte:]
    m = lgb.LGBMClassifier(
        n_estimators=3000, learning_rate=0.03, num_leaves=63, min_child_samples=100,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        cat_smooth=20, random_state=seed, deterministic=True, n_jobs=4, verbose=-1,
    )
    m.fit(Xtr.iloc[i_fit], ytr[i_fit], eval_set=[(Xtr.iloc[i_val], ytr[i_val])],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    p = m.predict_proba(Xte)[:, 1]
    return m, metricas(part.test["Y_FUNDADO"].values, p), cats, Xte
