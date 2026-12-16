"""Variables derivadas compartidas por el análisis y los modelos."""
from __future__ import annotations

from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

# DS 002-2019-SA, art. 11: "El plazo máximo de atención de los reclamos no excede de treinta
# días hábiles, contados desde el día siguiente de su recepción".
PLAZO_LEGAL_DIAS_HABILES = 30

FUNDADO = {"Fundado", "Fundado Parcial"}
NO_FUNDADO = {"Infundado", "Improcedente"}

CATEGORICAS = [
    "DE_TIPO_INSTITUCION", "DE_MEDIO_PRESENTACION", "DE_MEDIO_RECEPCION",
    "DE_SERVICIO", "DE_COMPETENCIA", "DE_CLASIF_1", "CO_ADMIN_SUCE",
]


@lru_cache(maxsize=1)
def feriados_peru(desde: int = 2015, hasta: int = 2030) -> np.ndarray:
    """Feriados nacionales del Perú (librería `holidays`), como datetime64[D].

    Incluye los feriados incorporados recientemente (6 de agosto y 9 de diciembre desde 2022,
    7 de junio desde 2024).
    No incluye los "días no laborables" que el Ejecutivo declara cada año para el sector público.
    """
    dias = holidays.Peru(years=range(desde, hasta + 1))
    return np.array(sorted(dias.keys()), dtype="datetime64[D]")


def dias_habiles(inicio: pd.Series, fin: pd.Series) -> pd.Series:
    """Días hábiles transcurridos según el art. 11 del DS 002-2019-SA; NaN si falta una fecha.

    Se cuentan los días hábiles (lunes a viernes, sin feriados nacionales) del intervalo
    (inicio, fin]: desde el día siguiente a la recepción hasta el día del resultado inclusive.
    Un reclamo cumple el plazo si este valor es <= 30.
    """
    ok = inicio.notna() & fin.notna()
    out = pd.Series(np.nan, index=inicio.index)
    a = inicio[ok].values.astype("datetime64[D]") + np.timedelta64(1, "D")
    b = fin[ok].values.astype("datetime64[D]") + np.timedelta64(1, "D")
    out[ok] = np.busday_count(a, b, holidays=feriados_peru())
    return out


def agregar_variables(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ANIO_PRESEN"] = df["FE_PRESEN_RECLA"].dt.year
    df["MES_PRESEN"] = df["FE_PRESEN_RECLA"].dt.to_period("M").dt.to_timestamp()
    df["DIA_SEMANA"] = df["FE_PRESEN_RECLA"].dt.dayofweek
    df["N_CLASIF"] = df[["DE_CLASIF_1", "DE_CLASIF_2", "DE_CLASIF_3"]].notna().sum(axis=1)
    # Reclamo trasladado a otra entidad: en estos datos siempre queda "Pendiente" para quien lo declara.
    df["TRASLADADO"] = df["DE_TIPO_ADMIN_DERIVA"].notna().astype(int)
    df["DIAS_HABILES_RESULTADO"] = dias_habiles(df["FE_PRESEN_RECLA"], df["FE_RESULT_RECL"])
    # Solo describe a los reclamos YA resueltos. No es la tasa de incumplimiento: ignora los pendientes
    # (censura). La tasa correcta está en survival.incumplimiento_por_cohorte.
    df["RESUELTO_FUERA_DE_PLAZO"] = (df["DIAS_HABILES_RESULTADO"] > PLAZO_LEGAL_DIAS_HABILES).where(
        df["DIAS_HABILES_RESULTADO"].notna())
    res = df["DE_RESULTADO"]
    df["Y_FUNDADO"] = np.where(res.isin(FUNDADO), 1.0, np.where(res.isin(NO_FUNDADO), 0.0, np.nan))
    return df
