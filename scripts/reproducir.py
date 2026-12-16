"""Reproduce todo el proyecto con un solo comando.

    uv run python scripts/reproducir.py                      # desde el Parquet incluido en el repo
    uv run python scripts/reproducir.py --crudo data/raw     # desde los Excel ya descargados
    uv run python scripts/reproducir.py --descargar          # descarga los Excel de SUSALUD y parte de cero

Pasos: [ingesta] -> análisis (figuras + reports/metrics.json) -> pruebas.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
URL_BASE = "http://datos.susalud.gob.pe/sites/default/files/"


def esperados() -> dict[str, str]:
    out = {}
    for linea in (RAIZ / "data/raw/SHA256SUMS").read_text(encoding="utf-8").splitlines():
        h, nombre = linea.split(maxsplit=1)
        out[nombre.lstrip("*")] = h
    return out


def descargar(destino: Path) -> None:
    destino.mkdir(parents=True, exist_ok=True)
    for nombre in esperados():
        p = destino / nombre
        if not p.exists():
            print(f"Descargando {nombre}...", flush=True)
            urllib.request.urlretrieve(URL_BASE + nombre, p)


def verificar_hashes(crudo: Path) -> None:
    for nombre, h in esperados().items():
        p = crudo / nombre
        if not p.exists():
            sys.exit(f"Falta {p}. Descárgalo de http://datos.susalud.gob.pe/dataset/reclamos")
        if hashlib.sha256(p.read_bytes()).hexdigest() != h:
            print(f"AVISO: {nombre} no coincide con la versión usada en el análisis publicado "
                  "(SUSALUD pudo actualizar el archivo); los números pueden variar.")


def correr(*args: str) -> None:
    print("\n$", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=RAIZ, check=True,
                   env={**os.environ, "PYTHONPATH": str(RAIZ / "src")})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crudo", type=Path, help="carpeta con los RECLAMOS_*.xlsx de SUSALUD")
    ap.add_argument("--descargar", action="store_true", help="descarga los Excel en data/raw y parte de cero")
    a = ap.parse_args()
    if a.descargar:
        a.crudo = RAIZ / "data/raw"
        descargar(a.crudo)
    if a.crudo:
        verificar_hashes(a.crudo)
        correr("-m", "reclamos.ingest", str(a.crudo), "data/processed/reclamos.parquet")
    correr("scripts/run_analysis.py")
    correr("-m", "pytest", "-q")


if __name__ == "__main__":
    main()
