import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reclamos.benchmark import tasas  # noqa: E402
from reclamos.features import agregar_variables, dias_habiles  # noqa: E402
from reclamos.ingest import limpiar, normalizar_categoria, seudonimizar  # noqa: E402


def test_dias_habiles_excluye_fin_de_semana():
    a = pd.Series(pd.to_datetime(["2025-01-03"]))  # viernes
    b = pd.Series(pd.to_datetime(["2025-01-06"]))  # lunes
    assert dias_habiles(a, b).iloc[0] == 1


def test_dias_habiles_descuenta_feriados_de_peru():
    # Viernes 25/07/2025 -> miércoles 30/07/2025: lunes 28 y martes 29 son feriados (Fiestas Patrias)
    a = pd.Series(pd.to_datetime(["2025-07-25"]))
    b = pd.Series(pd.to_datetime(["2025-07-30"]))
    assert dias_habiles(a, b).iloc[0] == 1


def test_dias_habiles_cuenta_desde_el_dia_siguiente():
    # Recibido un sábado y resuelto el lunes siguiente: 1 día hábil (el lunes), como dice el art. 11
    a = pd.Series(pd.to_datetime(["2025-01-04"]))
    b = pd.Series(pd.to_datetime(["2025-01-06"]))
    assert dias_habiles(a, b).iloc[0] == 1
    # Mismo día: 0
    assert dias_habiles(b, b).iloc[0] == 0


def test_dias_habiles_nan_si_falta_fecha():
    a = pd.Series(pd.to_datetime(["2025-01-03", None]))
    b = pd.Series(pd.to_datetime([None, "2025-01-06"]))
    assert dias_habiles(a, b).isna().all()


def test_normalizar_categoria():
    assert normalizar_categoria("Negar  o demora.") == "Negar o demora"
    assert normalizar_categoria(None) is None


def _crudo():
    return pd.DataFrame({
        "ID_PERIODO": ["202501", "202502", "202501"],
        "CO_ADMIN_DECLA": ["1", "1", "2"],
        "CO_UNICO_RECLAMO": ["A", "A", "B"],
        "FE_PRESEN_RECLA": ["20250105", "20250105", "20250110"],
        "FE_RESULT_RECL": ["-", "20250120", "20250101"],
        "FE_NOTIFI_RESULT": ["-", "20250121", "-"],
        "DE_RESULTADO": ["Pendiente", "Fundado", "Infundado"],
        "DE_CLASIF_1": ["x", "x", "y"], "DE_CLASIF_2": ["-", "-", "-"], "DE_CLASIF_3": ["-", "-", "-"],
        "DE_TIPO_ADMIN_DERIVA": ["-", "-", "IPRESS"],
    })


def test_limpiar_deduplica_y_conserva_ultima_version():
    df = limpiar(_crudo())
    assert len(df) == 2
    assert df.loc[df["CO_UNICO_RECLAMO"] == "A", "DE_RESULTADO"].item() == "Fundado"


def test_limpiar_anula_resultado_anterior_a_presentacion():
    df = limpiar(_crudo())
    assert pd.isna(df.loc[df["CO_UNICO_RECLAMO"] == "B", "FE_RESULT_RECL"].item())


def test_variables_objetivo():
    df = agregar_variables(limpiar(_crudo()))
    y = df.set_index("CO_UNICO_RECLAMO")["Y_FUNDADO"]
    assert y["A"] == 1 and y["B"] == 0
    assert df.set_index("CO_UNICO_RECLAMO").loc["B", "TRASLADADO"] == 1


def test_ranking_bayesiano_contrae_hacia_la_media():
    rng = np.random.default_rng(0)
    filas = []
    for i in range(50):
        n = 200 if i else 25
        p = 1.0 if i == 0 else 0.2
        filas += [{"CO_ADMIN_SUCE": str(i), "Y_FUNDADO": float(rng.random() < p)} for _ in range(n)]
    rk = tasas(pd.DataFrame(filas), min_n=20)
    chico = rk.loc["0"]
    assert chico["tasa_bayes"] < chico["tasa_cruda"]
    assert 0 <= chico["ic95_inf"] <= chico["tasa_bayes"] <= chico["ic95_sup"] <= 1


def test_seudonimizar_es_consistente_entre_columnas_y_quita_ids():
    df = pd.DataFrame({"CO_ADMIN_DECLA": ["111", "222", "111"], "CO_ADMIN_SUCE": ["111", "111", "333"],
                       "CO_UGIPRESS": [None, None, None], "CO_ADMIN_DERIVA": [None, "222", None],
                       "CO_UNICO_RECLAMO": ["A", "B", "C"], "CO_RECLAMO_PRIMIG": ["A", "B", "C"]})
    s = seudonimizar(df)
    assert "CO_UNICO_RECLAMO" not in s and "CO_RECLAMO_PRIMIG" not in s
    assert s.loc[0, "CO_ADMIN_DECLA"] == s.loc[0, "CO_ADMIN_SUCE"] == s.loc[2, "CO_ADMIN_DECLA"]
    assert s.loc[1, "CO_ADMIN_DECLA"] == s.loc[1, "CO_ADMIN_DERIVA"]
    assert not set(s["CO_ADMIN_SUCE"]) & {"111", "222", "333"}
    assert s.equals(seudonimizar(df))  # determinista
