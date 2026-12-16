"""Análisis de supervivencia del tiempo hasta el resultado del reclamo.

Evento = el reclamo obtiene resultado. Censura = sigue sin resultado al corte de datos.

Por qué importa la censura: si la tasa "fuera de plazo" se calcula solo con los reclamos ya
resueltos, los reclamos de cohortes recientes que siguen pendientes (justamente los más lentos)
quedan fuera y la tasa parece mejorar con el tiempo aunque no haya mejorado. Kaplan-Meier usa a
todos los reclamos: el pendiente aporta información hasta el día en que se le dejó de observar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter

from .features import PLAZO_LEGAL_DIAS_HABILES, dias_habiles

# Registros que no son reclamos atendidos por quien los declara: se excluyen del análisis de plazos.
ESTADOS_EXCLUIDOS = {"Trasladado", "Acumulado", "Archivado por duplicidad"}


def preparar(df: pd.DataFrame, fecha_corte: pd.Timestamp) -> pd.DataFrame:
    futuro = df["FE_RESULT_RECL"] > fecha_corte  # fecha de resultado posterior al corte: error de registro
    d = df[df["FE_PRESEN_RECLA"].notna() & ~futuro
           & ~df["DE_ESTADO_RECLAMO"].isin(ESTADOS_EXCLUIDOS)].copy()
    d["EVENTO"] = d["FE_RESULT_RECL"].notna().astype(int)
    fin = d["FE_RESULT_RECL"].fillna(fecha_corte)
    d["T"] = dias_habiles(d["FE_PRESEN_RECLA"], fin).clip(lower=0)
    # No se recortan tiempos largos: un reclamo pendiente desde 2022 es justamente un incumplimiento.
    return d[d["T"].notna()]


def km_por_grupo(d: pd.DataFrame, grupo: str, top: int = 6) -> dict[str, KaplanMeierFitter]:
    modelos = {}
    for g in d[grupo].value_counts().head(top).index:
        s = d[d[grupo] == g]
        modelos[g] = KaplanMeierFitter(label=str(g)).fit(s["T"], s["EVENTO"])
    return modelos


def prob_fuera_de_plazo(km: KaplanMeierFitter, plazo: int = PLAZO_LEGAL_DIAS_HABILES) -> float:
    """P(sin resultado al cumplirse el plazo) = S(plazo), con S de Kaplan-Meier."""
    return float(km.predict(plazo))


def _ic_s(km: KaplanMeierFitter, plazo: int) -> tuple[float, float]:
    ci = km.confidence_interval_survival_function_
    fila = ci[ci.index <= plazo].iloc[-1]
    return float(fila.iloc[0]), float(fila.iloc[1])


def incumplimiento_por_cohorte(d: pd.DataFrame, por: list[str],
                               plazo: int = PLAZO_LEGAL_DIAS_HABILES, min_n: int = 30) -> pd.DataFrame:
    """Proporción de reclamos sin resultado al día hábil `plazo`, por cohorte, con Kaplan-Meier.

    Devuelve también la tasa ingenua (fuera de plazo entre los ya resueltos) para mostrar el sesgo.
    """
    filas = []
    for clave, s in d.groupby(por, observed=True):
        if len(s) < min_n:
            continue
        km = KaplanMeierFitter().fit(s["T"], s["EVENTO"])
        inf, sup = _ic_s(km, plazo)
        res = s[s["EVENTO"] == 1]
        clave = clave if isinstance(clave, tuple) else (clave,)
        filas.append({**dict(zip(por, clave, strict=True)),
                      "n": len(s), "pendientes": int((s["EVENTO"] == 0).sum()),
                      "incumplimiento_km": prob_fuera_de_plazo(km, plazo), "ic95_inf": inf, "ic95_sup": sup,
                      "ingenua_solo_resueltos": float((res["T"] > plazo).mean()) if len(res) else np.nan})
    return pd.DataFrame(filas)


def entidades_cronicas(d: pd.DataFrame, entidad: str = "CO_ADMIN_DECLA",
                       anios: tuple[int, int] = (2022, 2025),
                       umbral: float = 0.5, min_n: int = 30) -> pd.Index:
    """Entidades que declaran a la mayoría de sus reclamos sin resultado años después.

    Se miden con los reclamos de `anios` (todos con mucho más de 30 días hábiles de seguimiento). Un
    reclamo de 2022 que sigue "En trámite" en 2026 más probablemente es un registro no actualizado que
    un reclamo de verdad en curso: estas entidades se tratan como un problema de calidad del registro.
    """
    s = d[d["ANIO_PRESEN"].between(*anios)]
    g = s.groupby(entidad)["EVENTO"].agg(["mean", "size"])
    return g[(g["size"] >= min_n) & (1 - g["mean"] >= umbral)].index


def sensibilidad_por_cohorte(d: pd.DataFrame, por: list[str], cronicas: pd.Index,
                             entidad: str = "CO_ADMIN_DECLA",
                             plazo: int = PLAZO_LEGAL_DIAS_HABILES) -> pd.DataFrame:
    """Rango plausible de la proporción sin resultado registrado al día `plazo`.

    * cota_inferior: los pendientes se cuentan como resueltos a tiempo (lo más favorable).
    * sin_cronicas: Kaplan-Meier sin las entidades con registros crónicamente sin actualizar.
    * km_todas: Kaplan-Meier con todas las entidades (pendientes = sin resultado registrado).
    """
    todas = incumplimiento_por_cohorte(d, por, plazo)
    sin = incumplimiento_por_cohorte(d[~d[entidad].isin(cronicas)], por, plazo)
    inf = (d.assign(tarde=(d["EVENTO"] == 1) & (d["T"] > plazo)).groupby(por, observed=True)["tarde"].mean()
           .rename("cota_inferior").reset_index())
    out = todas.rename(columns={"incumplimiento_km": "km_todas"}).merge(
        sin[[*por, "n", "incumplimiento_km", "ic95_inf", "ic95_sup"]].rename(columns={
            "n": "n_sin_cronicas", "incumplimiento_km": "sin_cronicas",
            "ic95_inf": "sin_cronicas_ic95_inf", "ic95_sup": "sin_cronicas_ic95_sup"}), on=por)
    return out.merge(inf, on=por)


def cox(d: pd.DataFrame, covariables: list[str], n: int = 60_000, seed: int = 7) -> CoxPHFitter:
    s = d.sample(min(n, len(d)), random_state=seed)
    X = pd.get_dummies(s[covariables].fillna("Sin dato"), drop_first=True, dtype=float)
    X = X.loc[:, X.sum() > 200]
    X["T"], X["EVENTO"] = s["T"].values, s["EVENTO"].values
    return CoxPHFitter(penalizer=0.01).fit(X, "T", "EVENTO")
