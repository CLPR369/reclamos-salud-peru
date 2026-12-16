"""Pruebas del análisis de plazos con datos sintéticos de tiempos de respuesta conocidos."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reclamos.features import agregar_variables, feriados_peru  # noqa: E402
from reclamos.survival import (  # noqa: E402
    entidades_cronicas,
    incumplimiento_por_cohorte,
    preparar,
    sensibilidad_por_cohorte,
)

PLAZO = 30


def _cohorte(n: int, escala: float, seguimiento_max: float, seed: int) -> pd.DataFrame:
    """Tiempos exponenciales con censura administrativa uniforme (entrada escalonada)."""
    rng = np.random.default_rng(seed)
    t = rng.exponential(escala, n)
    c = rng.uniform(0, seguimiento_max, n)
    return pd.DataFrame({"T": np.minimum(t, c), "EVENTO": (t <= c).astype(int), "G": "a"})


def test_km_recupera_la_verdad_con_censura_y_la_tasa_ingenua_la_subestima():
    escala = 25.0
    verdad = np.exp(-PLAZO / escala)  # P(T > 30) para una exponencial
    d = _cohorte(40_000, escala, seguimiento_max=120, seed=1)
    r = incumplimiento_por_cohorte(d, ["G"], plazo=PLAZO).iloc[0]
    assert abs(r["incumplimiento_km"] - verdad) < 0.01
    assert r["ic95_inf"] <= verdad <= r["ic95_sup"]
    # la tasa calculada solo con resueltos queda muy por debajo: es el sesgo que corrige KM
    assert r["ingenua_solo_resueltos"] < verdad - 0.05


def test_sin_censura_antes_del_plazo_km_es_la_proporcion_simple():
    # Si todo reclamo se observa al menos 30 días, S(30) = pendientes o resueltos tarde / total
    d = pd.DataFrame({"T": [5, 10, 31, 40, 200, 300], "EVENTO": [1, 1, 1, 1, 0, 0], "G": "a"})
    r = incumplimiento_por_cohorte(d, ["G"], plazo=PLAZO, min_n=1).iloc[0]
    assert np.isclose(r["incumplimiento_km"], 4 / 6)
    assert np.isclose(r["ingenua_solo_resueltos"], 2 / 4)
    assert r["pendientes"] == 2


def test_resultado_justo_en_el_dia_30_cumple():
    d = pd.DataFrame({"T": [30, 30, 31, 31], "EVENTO": [1, 1, 1, 1], "G": "a"})
    r = incumplimiento_por_cohorte(d, ["G"], plazo=PLAZO, min_n=1).iloc[0]
    assert np.isclose(r["incumplimiento_km"], 0.5)


def _reclamos() -> pd.DataFrame:
    return pd.DataFrame({
        "FE_PRESEN_RECLA": pd.to_datetime(["2025-01-06"] * 5),
        "FE_RESULT_RECL": pd.to_datetime(["2025-01-10", None, None, "2222-01-01", "2025-01-20"]),
        "DE_ESTADO_RECLAMO": ["Concluido", "En trámite", "Trasladado", "Concluido", "Concluido"],
        "DE_RESULTADO": ["Fundado", "Pendiente", "Pendiente", "Infundado", "Infundado"],
        "DE_CLASIF_1": "x", "DE_CLASIF_2": None, "DE_CLASIF_3": None, "DE_TIPO_ADMIN_DERIVA": None,
    })


def test_preparar_censura_pendientes_y_excluye_trasladados_y_fechas_futuras():
    corte = pd.Timestamp("2025-06-30")
    d = preparar(agregar_variables(_reclamos()), corte)
    assert len(d) == 3  # sale el trasladado y el resultado con fecha 2222
    pendiente = d[d["EVENTO"] == 0]
    assert len(pendiente) == 1
    assert pendiente["T"].iloc[0] > PLAZO  # censurado al corte, no descartado


def test_feriados_incluyen_los_incorporados_recientemente():
    f = set(feriados_peru().astype(str))
    assert {"2022-08-06", "2022-12-09", "2024-06-07", "2025-07-28"} <= f


def test_sensibilidad_separa_entidades_con_registro_cronico():
    rng = np.random.default_rng(3)
    filas = []
    for e in range(10):
        cronica = e == 0  # una entidad que nunca actualiza: 80 % "pendiente" años después
        for _ in range(200):
            pend = cronica and rng.random() < 0.8
            filas.append({"CO_ADMIN_DECLA": f"E{e}", "ANIO_PRESEN": 2023, "G": "a",
                          "EVENTO": 0 if pend else 1, "T": 700 if pend else rng.integers(1, 40)})
    d = pd.DataFrame(filas)
    cron = entidades_cronicas(d)
    assert list(cron) == ["E0"]
    r = sensibilidad_por_cohorte(d, ["G"], cron).iloc[0]
    assert r["cota_inferior"] <= r["sin_cronicas"] <= r["km_todas"]
    assert r["km_todas"] - r["sin_cronicas"] > 0.05  # la entidad crónica infla la cifra
