"""Comparación de establecimientos sin castigar a quien tiene pocos casos.

Dos herramientas complementarias:

* Contracción bayesiana (empirical Bayes, Beta-Binomial): la media posterior acerca las tasas
  de establecimientos pequeños a la media nacional.
* Funnel plot en escala logit con ajuste por sobredispersión (Spiegelhalter, 2005, Stat Med 24:1185-1202):
  con cientos de miles de reclamos, los límites binomiales puros son tan estrechos que casi todo
  establecimiento "se desvía". Se estima la varianza entre establecimientos (tau^2) con
  z-scores winsorizados y se amplían los límites en consecuencia.

El objetivo es descriptivo (variabilidad entre instituciones), no señalar establecimientos: el
repositorio no publica un ranking con identificadores. Ojo al leerlo: el "fundado" lo decide la propia
institución reclamada, así que una tasa alta puede reflejar más disposición a reconocer fallas, y no hay
ajuste por tipo de casos.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def ajustar_beta(k: pd.Series, n: pd.Series) -> tuple[float, float]:
    p = k / n
    m, v = p.mean(), p.var()
    comun = m * (1 - m) / v - 1
    return max(m * comun, 0.5), max((1 - m) * comun, 0.5)


def tasas(df: pd.DataFrame, grupo: str = "CO_ADMIN_SUCE", min_n: int = 20) -> pd.DataFrame:
    """Tasa cruda y posterior (Beta-Binomial) de reclamos fundados por establecimiento."""
    d = df[df["Y_FUNDADO"].notna()]
    g = d.groupby(grupo)["Y_FUNDADO"].agg(k="sum", n="count")
    g = g[g["n"] >= min_n].copy()
    a, b = ajustar_beta(g["k"], g["n"])
    g["tasa_cruda"] = g["k"] / g["n"]
    g["tasa_bayes"] = (g["k"] + a) / (g["n"] + a + b)
    g["ic95_inf"] = stats.beta.ppf(0.025, g["k"] + a, g["n"] - g["k"] + b)
    g["ic95_sup"] = stats.beta.ppf(0.975, g["k"] + a, g["n"] - g["k"] + b)
    g.attrs.update(prior_a=a, prior_b=b, media=g["k"].sum() / g["n"].sum())
    return g


def _logit(p):
    return np.log(p / (1 - p))


def _expit(x):
    return 1 / (1 + np.exp(-x))


@dataclass
class Funnel:
    """Funnel en escala logit: los límites son asimétricos en proporción y nunca salen de (0, 1)."""
    p0: float
    phi: float   # factor de sobredispersión (1 = binomial puro)
    tau2: float  # varianza entre establecimientos en escala logit

    def limites(self, n: np.ndarray, z: float, sobredispersion: bool = True) -> tuple[np.ndarray, np.ndarray]:
        n = np.asarray(n, dtype=float)
        var = 1 / (n * self.p0 * (1 - self.p0)) + (self.tau2 if sobredispersion else 0.0)
        y0, se = _logit(self.p0), np.sqrt(var)
        return _expit(y0 - z * se), _expit(y0 + z * se)


def funnel_sobredispersion(k: pd.Series, n: pd.Series, winsor: float = 0.10) -> Funnel:
    """Efectos aleatorios aditivos de Spiegelhalter (2005) sobre el logit de la proporción.

    Usar logit evita que, con una media de ~20 %, el límite inferior se pegue a 0 y el gráfico
    solo pueda señalar establecimientos "por encima".
    """
    k, n = np.asarray(k, float), np.asarray(n, float)
    p0 = k.sum() / n.sum()
    y = _logit((k + 0.5) / (n + 1))  # corrección de continuidad para tasas de 0 % o 100 %
    s = np.sqrt(1 / (n * p0 * (1 - p0)))
    z = (y - _logit(p0)) / s
    lo, hi = np.quantile(z, [winsor, 1 - winsor])
    zw = np.clip(z, lo, hi)
    m = len(z)
    phi = float(np.mean(zw ** 2))
    w = 1 / s ** 2
    tau2 = (m * phi - (m - 1)) / (w.sum() - (w ** 2).sum() / w.sum())
    return Funnel(p0=float(p0), phi=phi, tau2=float(max(tau2, 0.0)))


def clasificar(g: pd.DataFrame, f: Funnel, z: float = 1.96, sobredispersion: bool = True) -> pd.Series:
    inf, sup = f.limites(g["n"].values, z, sobredispersion)
    return pd.Series(np.select([g["tasa_cruda"] > sup, g["tasa_cruda"] < inf],
                               ["Por encima", "Por debajo"], "Dentro"), index=g.index)
