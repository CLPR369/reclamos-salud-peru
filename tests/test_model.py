"""Pruebas contra fuga: partición temporal y variables disponibles al presentar el reclamo."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reclamos.model import (  # noqa: E402
    FEATURES,
    SIN_ESTABLECIMIENTO,
    ic_bootstrap,
    metricas,
    particion_temporal,
)

POSTERIORES = {"TRASLADADO", "N_CLASIF", "DE_RESULTADO", "DE_ESTADO_RECLAMO", "DE_ETAPA_RECLAMO",
               "FE_RESULT_RECL", "FE_NOTIFI_RESULT", "DE_MOTIVO_CONCL_ANTIC", "DE_COMUN_RESULT",
               "DIAS_HABILES_RESULTADO", "RESUELTO_FUERA_DE_PLAZO", "CO_ADMIN_DERIVA", "DE_TIPO_ADMIN_DERIVA"}


def test_variables_no_incluyen_informacion_posterior_a_la_presentacion():
    assert not set(FEATURES) & POSTERIORES
    assert "CO_ADMIN_SUCE" not in SIN_ESTABLECIMIENTO


def test_particion_temporal_no_mezcla_el_futuro():
    fechas = pd.date_range("2021-01-01", "2026-06-30", freq="7D")
    df = pd.DataFrame({"FE_PRESEN_RECLA": fechas, "ANIO_PRESEN": fechas.year,
                       "Y_FUNDADO": np.resize([0.0, 1.0, np.nan], len(fechas))})
    part = particion_temporal(df, 2025)
    assert part.train["FE_PRESEN_RECLA"].max() < part.test["FE_PRESEN_RECLA"].min()
    assert (part.test["ANIO_PRESEN"] == 2025).all()
    assert part.train["Y_FUNDADO"].notna().all() and part.test["Y_FUNDADO"].notna().all()


def test_ic_bootstrap_contiene_la_estimacion():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(y * 0.3 + rng.random(2000) * 0.7, 0, 1)
    ic = ic_bootstrap(y, p, n=200)
    auc = metricas(y, p)["roc_auc"]
    assert ic["roc_auc"][0] < auc < ic["roc_auc"][1]
    assert ic["roc_auc"][1] - ic["roc_auc"][0] < 0.1
