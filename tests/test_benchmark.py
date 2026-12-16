"""Pruebas del funnel plot con sobredispersión usando establecimientos sintéticos."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reclamos.benchmark import clasificar, funnel_sobredispersion  # noqa: E402


def _establecimientos(tau: float, m: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = rng.integers(50, 5000, m)
    p = np.clip(rng.normal(0.2, tau, m), 0.01, 0.99)
    k = rng.binomial(n, p)
    return pd.DataFrame({"k": k, "n": n, "tasa_cruda": k / n})


def test_binomial_puro_no_detecta_sobredispersion():
    g = _establecimientos(tau=0.0)
    f = funnel_sobredispersion(g["k"], g["n"])
    assert f.phi < 1.3 and f.tau2 < 0.005
    # con 400 establecimientos sanos, ~5 % cae fuera del 95 %
    assert (clasificar(g, f, 1.96) != "Dentro").mean() < 0.10


def test_con_variabilidad_real_estima_tau_y_reduce_falsas_alarmas():
    g = _establecimientos(tau=0.08)
    f = funnel_sobredispersion(g["k"], g["n"])
    assert f.phi > 5
    assert 0.3 < np.sqrt(f.tau2) < 0.7  # ~0.08 / (0.2 * 0.8) en escala logit
    fuera_binomial = (clasificar(g, f, 1.96, sobredispersion=False) != "Dentro").mean()
    fuera_ajustado = (clasificar(g, f, 1.96, sobredispersion=True) != "Dentro").mean()
    assert fuera_binomial > 0.5 and fuera_ajustado < 0.15


def test_limites_quedan_dentro_de_0_y_1_y_pueden_senalar_por_debajo():
    g = _establecimientos(tau=0.08)
    f = funnel_sobredispersion(g["k"], g["n"])
    inf, sup = f.limites(np.array([30, 300, 3000]), 3.09)
    assert (inf > 0).all() and (sup < 1).all()
    assert (inf < f.p0).all() and (sup > f.p0).all()
    bajo = pd.DataFrame({"k": [0], "n": [3000], "tasa_cruda": [0.0]})
    assert clasificar(bajo, f, 1.96).iloc[0] == "Por debajo"
