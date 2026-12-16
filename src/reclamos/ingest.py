"""Lectura, limpieza y consolidación de los archivos anuales de reclamos de SUSALUD.

Fuente: http://datos.susalud.gob.pe/dataset/reclamos (datos abiertos).
Uso:  python -m reclamos.ingest <carpeta con RECLAMOS_*.xlsx> data/processed/reclamos.parquet
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FECHAS = ["FE_PRESEN_RECLA", "FE_RESULT_RECL", "FE_NOTIFI_RESULT"]
CODIGOS = ["CO_ADMIN_DECLA", "CO_UGIPRESS", "CO_ADMIN_SUCE", "CO_ADMIN_DERIVA",
           "CO_UNICO_RECLAMO", "CO_RECLAMO_PRIMIG"]
NULOS = {"-", "- ", "", "nan", "NaN", "None"}
ESTABLECIMIENTOS = ["CO_ADMIN_DECLA", "CO_UGIPRESS", "CO_ADMIN_SUCE", "CO_ADMIN_DERIVA"]
IDS_RECLAMO = ["CO_UNICO_RECLAMO", "CO_RECLAMO_PRIMIG"]


def _limpiar_texto(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    s = s.str.replace(r"\s+", " ", regex=True)
    return s.mask(s.isin(NULOS))


def _a_fecha(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.extract(r"(\d{8})", expand=False)
    return pd.to_datetime(s, format="%Y%m%d", errors="coerce")


def normalizar_categoria(x: str | None) -> str | None:
    """Unifica variantes de escritura (espacios dobles, puntos finales, tildes erróneas)."""
    if x is None or pd.isna(x):
        return None
    x = re.sub(r"\s+", " ", str(x)).strip().rstrip(".")
    x = x.replace("teléfonico", "telefónico").replace("Teléfonico", "Telefónico")
    return x


def leer_anio(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, dtype=str)
    df.columns = [c.strip().upper() for c in df.columns]
    df["ARCHIVO"] = path.name
    return df


def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        df[c] = _limpiar_texto(df[c])
    for c in FECHAS:
        df[c] = _a_fecha(df[c])
    for c in df.columns:
        if c.startswith("DE_"):
            df[c] = df[c].map(normalizar_categoria).astype("string")
    df["ID_PERIODO"] = pd.to_numeric(df["ID_PERIODO"], errors="coerce").astype("Int64")
    df["ANIO"] = (df["ID_PERIODO"] // 100).astype("Int64")
    df["MES"] = (df["ID_PERIODO"] % 100).astype("Int64")
    # Un mismo reclamo puede reportarse en varios periodos (se actualiza su estado).
    # Nos quedamos con la última versión declarada de cada (administrado, código único).
    df = df.sort_values("ID_PERIODO")
    df = df.drop_duplicates(["CO_ADMIN_DECLA", "CO_UNICO_RECLAMO"], keep="last")
    # Fechas imposibles: resultado antes de la presentación
    malo = df["FE_RESULT_RECL"] < df["FE_PRESEN_RECLA"]
    df.loc[malo, ["FE_RESULT_RECL", "FE_NOTIFI_RESULT"]] = pd.NaT
    return df.reset_index(drop=True)


def seudonimizar(df: pd.DataFrame, seed: int = 2026) -> pd.DataFrame:
    """Reemplaza los códigos de establecimiento por seudónimos (E0001, E0002...) y quita los ids de reclamo.

    El mismo código recibe el mismo seudónimo en todas las columnas, así que el análisis por
    establecimiento sigue siendo posible. No es anonimización fuerte (los datos crudos son públicos):
    el fin es que el repositorio no publique un ranking nominal de establecimientos.
    """
    df = df.drop(columns=[c for c in IDS_RECLAMO if c in df.columns])
    cols = [c for c in ESTABLECIMIENTOS if c in df.columns]
    codigos = sorted(set(pd.concat([df[c].dropna() for c in cols]).astype(str)))
    orden = np.random.default_rng(seed).permutation(len(codigos))
    mapa = {c: f"E{i + 1:04d}" for c, i in zip(codigos, orden, strict=True)}
    for c in cols:
        df[c] = df[c].map(mapa).astype("string")
    return df


def consolidar(raw_dir: Path) -> pd.DataFrame:
    archivos = sorted(raw_dir.glob("RECLAMOS_*.xlsx"))
    if not archivos:
        raise FileNotFoundError(f"No hay archivos RECLAMOS_*.xlsx en {raw_dir}")
    df = pd.concat([leer_anio(p) for p in archivos], ignore_index=True)
    return seudonimizar(limpiar(df))


def main(argv: list[str]) -> None:
    raw, out = Path(argv[1]), Path(argv[2])
    df = consolidar(raw)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{len(df):,} reclamos únicos -> {out}")


if __name__ == "__main__":
    main(sys.argv)
