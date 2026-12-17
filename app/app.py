"""Dashboard interactivo: reclamos en salud del Perú (SUSALUD).

Ejecutar: streamlit run app/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import pyarrow as pa
import pyarrow.parquet as pq
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from lifelines import KaplanMeierFitter  # noqa: E402

from reclamos import survival  # noqa: E402
from reclamos.features import PLAZO_LEGAL_DIAS_HABILES, agregar_variables  # noqa: E402

st.set_page_config(page_title="Reclamos en salud · Perú", page_icon="🩺", layout="wide")


@st.cache_data
def cargar() -> pd.DataFrame:
    # Texto leído como categorías: usa una fracción de la memoria (necesario en Streamlit Community Cloud).
    ruta = RAIZ / "data/processed/reclamos.parquet"
    texto = [f.name for f in pq.read_schema(ruta)
             if pa.types.is_string(f.type) or pa.types.is_large_string(f.type)]
    df = agregar_variables(pq.read_table(ruta, read_dictionary=texto).to_pandas())
    return df[df["FE_PRESEN_RECLA"].between("2021-01-01", "2026-06-30")]


df = cargar()
metricas = json.loads((RAIZ / "reports/metrics.json").read_text(encoding="utf-8"))

st.title("🩺 Reclamos en salud del Perú")
st.caption("Datos abiertos de SUSALUD, 2021 a junio de 2026. Proyecto de Christian Polo Rosas.")

with st.sidebar:
    st.header("Filtros")
    tipo = st.multiselect("Tipo de institución", sorted(df["DE_TIPO_INSTITUCION"].dropna().unique()),
                          default=["IPRESS", "IAFAS"])
    servicios = st.multiselect("Servicio", sorted(df["DE_SERVICIO"].dropna().unique()))
    anios = st.slider("Año de presentación", 2021, 2026, (2021, 2026))

f = df[df["DE_TIPO_INSTITUCION"].isin(tipo) & df["ANIO_PRESEN"].between(*anios)]
if servicios:
    f = f[f["DE_SERVICIO"].isin(servicios)]

resueltos = f[f["Y_FUNDADO"].notna()]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Reclamos", f"{len(f):,}")
c2.metric("% fundados", f"{resueltos['Y_FUNDADO'].mean():.1%}" if len(resueltos) else "-")
c3.metric("Mediana días hábiles a resultado", f"{f['DIAS_HABILES_RESULTADO'].median():.0f}")
sv = survival.preparar(f, pd.Timestamp(metricas["fecha_corte"]))
s30 = (survival.prob_fuera_de_plazo(KaplanMeierFitter().fit(sv["T"], sv["EVENTO"]))
       if len(sv) else float("nan"))
c4.metric(f"% sin resultado registrado al día hábil {PLAZO_LEGAL_DIAS_HABILES}", f"{s30:.1%}",
          help="Kaplan-Meier: cuenta a los pendientes (censura). "
               "Incluye entidades que no actualizan su registro.")

t1, t2, t3, t4 = st.tabs(["Tendencia", "Causas", "Tiempos de respuesta", "Modelo predictivo"])
with t1:
    s = f.groupby(["MES_PRESEN", "DE_TIPO_INSTITUCION"]).size().reset_index(name="reclamos")
    fig = px.line(s, x="MES_PRESEN", y="reclamos", color="DE_TIPO_INSTITUCION",
                  labels={"MES_PRESEN": "", "DE_TIPO_INSTITUCION": "Tipo"})
    st.plotly_chart(fig, width="stretch")
with t2:
    c = (f.groupby("DE_CLASIF_1").agg(reclamos=("Y_FUNDADO", "size"), fundados=("Y_FUNDADO", "mean"))
         .sort_values("reclamos", ascending=False).head(15).reset_index())
    fig = px.bar(c[::-1], x="reclamos", y="DE_CLASIF_1", color="fundados", orientation="h",
                 color_continuous_scale="Blues", labels={"DE_CLASIF_1": "", "fundados": "% fundados"})
    fig.update_layout(height=600)
    st.plotly_chart(fig, width="stretch")
with t3:
    d = f[f["DIAS_HABILES_RESULTADO"].between(0, 120)]
    fig = px.histogram(d, x="DIAS_HABILES_RESULTADO", nbins=120,
                       labels={"DIAS_HABILES_RESULTADO": "Días hábiles hasta el resultado"})
    fig.add_vline(PLAZO_LEGAL_DIAS_HABILES, line_dash="dash", annotation_text="Plazo legal")
    st.plotly_chart(fig, width="stretch")
    st.image(str(RAIZ / "reports/figures/08_sin_resultado_cohorte.png"))
    st.image(str(RAIZ / "reports/figures/03_kaplan_meier_servicio.png"))
with t4:
    m = metricas["modelo"]
    st.markdown(f"Entrenado con **{m['n_train']:,}** reclamos (2021-2024) y evaluado en **{m['n_test']:,}** "
                f"reclamos de 2025. ROC-AUC **{m['lightgbm']['roc_auc']:.3f}**, "
                f"regresión logística **{m['logistica']['roc_auc']:.3f}**. Sin el código de establecimiento "
                f"el AUC baja a **{m['sin_establecimiento']['lightgbm']['roc_auc']:.3f}**. "
                "Las importancias describen asociaciones, no causas.")
    st.image(str(RAIZ / "reports/figures/05_modelo_evaluacion.png"))
    st.image(str(RAIZ / "reports/figures/06_shap_importancia.png"))
    st.image(str(RAIZ / "reports/figures/07_funnel_establecimientos.png"))
