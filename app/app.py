"""Dashboard interactivo: reclamos en salud del Perú (SUSALUD).

Ejecutar: streamlit run app/app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
PLAZO_LEGAL_DIAS_HABILES = 30

TABLERO = RAIZ / "data/processed/tablero"

# Paleta: fondo morado oscuro con acentos cian, magenta y ámbar.
FONDO, PANEL, TEXTO, TENUE = "#0F0B24", "#1B1540", "#ECE9FF", "#A49CC8"
CIAN, MAGENTA, VIOLETA, AMBAR, CORAL, VERDE = "#22D3EE", "#E040FB", "#8B5CF6", "#FBBF24", "#FB7185", "#34D399"
SERIES = [CIAN, MAGENTA, AMBAR, VIOLETA, CORAL, VERDE]
REJILLA = "rgba(236,233,255,0.08)"

st.set_page_config(page_title="Reclamos en salud · Perú", page_icon="🩺", layout="wide")

st.markdown(f"""
<style>
.stApp {{ background: radial-gradient(1200px 600px at 10% -10%, #2A1660 0%, {FONDO} 55%) fixed; }}
section[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #1B1540 0%, #120D2E 100%); }}
.block-container {{ padding-top: 2rem; }}
h1 {{ letter-spacing: -0.5px; }}
.subtitulo {{ color: {TENUE}; margin-top: -0.6rem; margin-bottom: 1.2rem; }}
.tarjeta {{ background: linear-gradient(145deg, #231B52 0%, #17123A 100%); border-radius: 18px;
           padding: 18px 20px; border: 1px solid rgba(139,92,246,0.25); height: 100%;
           box-shadow: 0 8px 24px rgba(0,0,0,0.35); min-height: 168px; }}
.tarjeta .num {{ font-size: 0.8rem; color: {TENUE}; font-weight: 600; letter-spacing: 1px; }}
.tarjeta .valor {{ font-size: 2.1rem; font-weight: 700; margin: 4px 0 0 0; }}
.tarjeta .etiqueta {{ color: {TENUE}; font-size: 0.85rem; }}
.nota {{ color: {TENUE}; font-size: 0.82rem; }}
div[data-testid="stPlotlyChart"] {{ background: linear-gradient(145deg, #1E1747 0%, #15103A 100%);
    border-radius: 18px; padding: 10px 6px 4px 6px; border: 1px solid rgba(139,92,246,0.18); }}
button[data-baseweb="tab"] p {{ font-size: 0.95rem; }}
.modebar-container {{ display: none; }}
</style>
""", unsafe_allow_html=True)


def transparente(color: str, alfa: float) -> str:
    return f"rgba({int(color[1:3], 16)},{int(color[3:5], 16)},{int(color[5:7], 16)},{alfa})"


def estilo(fig: go.Figure, titulo: str = "", alto: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=titulo, font=dict(size=15, color=TEXTO), x=0.02),
        height=alto, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXTO, size=12), margin=dict(l=10, r=10, t=50 if titulo else 20, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.18), colorway=SERIES,
        hoverlabel=dict(bgcolor=PANEL, font_color=TEXTO))
    fig.update_xaxes(gridcolor=REJILLA, zeroline=False, linecolor=REJILLA)
    fig.update_yaxes(gridcolor=REJILLA, zeroline=False, linecolor=REJILLA)
    return fig


def anillo(col, num: str, valor: float, etiqueta: str, color: str) -> None:
    pct = 0 if pd.isna(valor) else valor * 100
    texto = "-" if pd.isna(valor) else f"{valor:.1%}"
    col.markdown(
        f'<div class="tarjeta"><div class="num">{num}</div><div style="display:flex;align-items:center;gap:16px">'
        f'<div style="width:92px;height:92px;border-radius:50%;flex:none;'
        f'background:conic-gradient({color} {pct:.1f}%, rgba(236,233,255,0.08) 0);'
        f'display:flex;align-items:center;justify-content:center;box-shadow:0 0 18px {color}55">'
        f'<div style="width:74px;height:74px;border-radius:50%;background:#1A1442;display:flex;'
        f'align-items:center;justify-content:center;font-weight:700;font-size:1.05rem">{texto}</div></div>'
        f'<div class="etiqueta">{etiqueta}</div></div></div>', unsafe_allow_html=True)


def tarjeta(col, num: str, valor: str, etiqueta: str, color: str) -> None:
    col.markdown(f'<div class="tarjeta"><div class="num">{num}</div>'
                 f'<div class="valor" style="color:{color}">{valor}</div>'
                 f'<div class="etiqueta">{etiqueta}</div></div>', unsafe_allow_html=True)


@st.cache_resource
def cargar() -> pd.DataFrame:
    # Tabla liviana que genera run_analysis.py (Streamlit Community Cloud tiene poca memoria).
    return pd.read_parquet(TABLERO / "panel.parquet")


def sin_resultado_al_plazo(t: pd.Series, evento: pd.Series, plazo: int = PLAZO_LEGAL_DIAS_HABILES) -> float:
    """S(plazo) de Kaplan-Meier: cuenta a los pendientes como censurados."""
    ok = t.notna()
    t, e = t[ok].to_numpy().astype(int), evento[ok].to_numpy().astype(bool)
    if not len(t):
        return float("nan")
    en_riesgo = np.bincount(t, minlength=plazo + 1)[::-1].cumsum()[::-1][: plazo + 1]
    eventos = np.bincount(t[e], minlength=plazo + 1)[: plazo + 1]
    return float(np.prod(1 - np.divide(eventos, en_riesgo, out=np.zeros(plazo + 1), where=en_riesgo > 0)))


@st.cache_resource
def tablas() -> dict:
    return {"cohorte": pd.read_parquet(RAIZ / "data/processed/sin_resultado_cohorte.parquet"),
            "km": pd.read_parquet(TABLERO / "km_servicio.parquet"),
            "funnel": pd.read_parquet(TABLERO / "funnel_puntos.parquet"),
            "limites": json.loads((TABLERO / "funnel_limites.json").read_text(encoding="utf-8")),
            "modelo": json.loads((TABLERO / "modelo_curvas.json").read_text(encoding="utf-8"))}


df = cargar()
T = tablas()
metricas = json.loads((RAIZ / "reports/metrics.json").read_text(encoding="utf-8"))

st.title("🩺 Reclamos en salud del Perú")
st.markdown('<div class="subtitulo">Datos abiertos de SUSALUD, 2021 a junio de 2026 · Proyecto de Christian '
            'Polo Rosas · <a href="https://github.com/CLPR369/reclamos-salud-peru">código y metodología</a>'
            '</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Filtros")
    tipo = st.multiselect("Tipo de institución", sorted(df["tipo"].dropna().unique()),
                          default=["IPRESS", "IAFAS"])
    servicios = st.multiselect("Servicio", sorted(df["servicio"].dropna().unique()), placeholder="Todos")
    anios = st.slider("Año de presentación", 2021, 2026, (2021, 2026))
    st.markdown('<p class="nota">Las cifras miden resultados <b>registrados</b> en el sistema de SUSALUD, '
                'no incumplimientos legales comprobados. "Fundado" lo declara la propia institución reclamada. '
                'El indicador 04 incluye a las entidades que no actualizan su registro. '
                'El panel no muestra establecimientos.</p>',
                unsafe_allow_html=True)

f = df[df["tipo"].isin(tipo) & df["anio"].between(*anios)]
if servicios:
    f = f[f["servicio"].isin(servicios)]

resueltos = f[f["fundado"].notna()]
fundados = resueltos["fundado"].mean() if len(resueltos) else float("nan")
s30 = sin_resultado_al_plazo(f["T"], f["EVENTO"])

k1, k2, k3, k4 = st.columns(4)
tarjeta(k1, "01", f"{len(f):,}", "reclamos en la selección", CIAN)
tarjeta(k3, "03", f"{f['dias'].median():.0f}", "días hábiles hasta el resultado (mediana)",
        AMBAR)
anillo(k2, "02", fundados, "declarados fundados", MAGENTA)
anillo(k4, "04", s30, f"sin resultado registrado al día hábil {PLAZO_LEGAL_DIAS_HABILES}", CORAL)

st.write("")
t1, t2, t3, t4 = st.tabs(["Tendencia", "Causas", "Tiempos de respuesta", "Modelo y variabilidad"])

with t1:
    s = f.groupby(["mes", "tipo"], observed=True).size().reset_index(name="reclamos")
    fig = go.Figure()
    for i, (nombre, g) in enumerate(s.groupby("tipo", observed=True)):
        c = SERIES[i % len(SERIES)]
        fig.add_scatter(x=g["mes"], y=g["reclamos"], name=str(nombre), mode="lines",
                        line=dict(color=c, width=2.5, shape="spline", smoothing=0.6),
                        fill="tozeroy", fillcolor=transparente(c, 0.15))
    st.plotly_chart(estilo(fig, "Reclamos presentados por mes", 420), width="stretch")
    a = f.groupby("anio").size()
    fig = go.Figure(go.Bar(x=a.index.astype(str), y=a.values, marker=dict(
        color=a.values, colorscale=[[0, VIOLETA], [1, MAGENTA]], cornerradius=8)))
    st.plotly_chart(estilo(fig, "Reclamos por año (2021 y 2022 con cobertura incompleta)", 300),
                    width="stretch")

with t2:
    c = (f.groupby("causa", observed=True)
         .agg(reclamos=("fundado", "size"), fundados=("fundado", "mean"))
         .sort_values("reclamos", ascending=False).head(15).reset_index())[::-1]
    fig = go.Figure(go.Bar(
        x=c["reclamos"], y=c["causa"].astype(str).str.slice(0, 70), orientation="h",
        marker=dict(color=c["fundados"], colorscale=[[0, VIOLETA], [0.5, MAGENTA], [1, AMBAR]],
                    cornerradius=6, colorbar=dict(title="% fundados", tickformat=".0%")),
        customdata=c["fundados"], hovertemplate="%{y}<br>%{x:,} reclamos<br>%{customdata:.0%} fundados"
                                                "<extra></extra>"))
    st.plotly_chart(estilo(fig, "15 causas más frecuentes (color: % declarado fundado)", 620), width="stretch")

with t3:
    izq, der = st.columns(2)
    d = f[f["dias"].between(0, 90)]
    h = d["dias"].round().value_counts().sort_index()
    fig = go.Figure(go.Bar(x=h.index, y=h.values, marker=dict(
        color=[CIAN if x <= PLAZO_LEGAL_DIAS_HABILES else CORAL for x in h.index], cornerradius=3)))
    fig.add_vline(PLAZO_LEGAL_DIAS_HABILES, line_dash="dash", line_color=TENUE,
                  annotation_text="Plazo legal", annotation_font_color=TENUE)
    fig.update_xaxes(title="Días hábiles hasta el resultado")
    izq.plotly_chart(estilo(fig, "Reclamos resueltos según días hábiles", 420), width="stretch")

    km = T["km"]
    fig = go.Figure()
    for i, (nombre, g) in enumerate(km.groupby("servicio")):
        corto = {"Oficinas o áreas administrativas de IAFAS o IPRESS o UGIPRESS": "Oficinas administrativas",
                 "Servicios Médicos de Apoyo": "Apoyo al diagnóstico"}.get(nombre, nombre)
        fig.add_scatter(x=g["dia"], y=g["sin_resultado"], name=corto, mode="lines",
                        line=dict(color=SERIES[i % len(SERIES)], width=2.5))
    fig.add_vline(PLAZO_LEGAL_DIAS_HABILES, line_dash="dash", line_color=TENUE)
    fig.update_yaxes(tickformat=".0%", title="Aún sin resultado")
    fig.update_xaxes(title="Días hábiles desde la presentación")
    estilo(fig, "Curvas por servicio (IPRESS 2022-2026, regla central)", 420)
    fig.update_layout(legend=dict(orientation="v", x=0.55, y=0.98, font=dict(size=11)))
    der.plotly_chart(fig,
                     width="stretch")

    co = T["cohorte"]
    fig = go.Figure()
    for i, (nombre, g) in enumerate(co.groupby("DE_TIPO_INSTITUCION")):
        c = [CIAN, MAGENTA][i % 2]
        rgba = transparente(c, 0.15)
        fig.add_scatter(x=g["ANIO_PRESEN"], y=g["km_todas"], mode="lines", line=dict(width=0),
                        showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=g["ANIO_PRESEN"], y=g["cota_inferior"], mode="lines", line=dict(width=0),
                        fill="tonexty", fillcolor=rgba, name=f"{nombre}: rango", hoverinfo="skip")
        fig.add_scatter(x=g["ANIO_PRESEN"], y=g["sin_cronicas"], name=f"{nombre}: cifra central",
                        mode="lines+markers", line=dict(color=c, width=3),
                        marker=dict(size=9, symbol=["circle"] * (len(g) - 1) + ["circle-open"]),
                        hovertemplate="%{x}: %{y:.1%}<extra></extra>")
    for _, g in co.groupby("DE_TIPO_INSTITUCION"):
        ultimo = g.sort_values("ANIO_PRESEN").iloc[-1]
        fig.add_annotation(x=ultimo["ANIO_PRESEN"], y=ultimo["sin_cronicas"], text="2026 provisional",
                           showarrow=False, yshift=16, font=dict(size=11, color=TENUE))
    fig.update_yaxes(tickformat=".0%", title="Sin resultado al día hábil 30")
    fig.update_xaxes(dtick=1, title="Año de presentación (2026 provisional)")
    st.plotly_chart(estilo(fig, "Reclamos sin resultado registrado al vencer el plazo legal, por cohorte", 420),
                    width="stretch")
    st.markdown('<p class="nota">Banda: desde contar a los pendientes como resueltos a tiempo hasta contarlos '
                'como sin resultado (Kaplan-Meier, todas las entidades). La cifra central excluye a las '
                'entidades con registro crónicamente sin actualizar. No es una evaluación de cumplimiento '
                'legal.</p>', unsafe_allow_html=True)

with t4:
    m, cm = metricas["modelo"], T["modelo"]
    st.markdown(f"Entrenado con **{m['n_train']:,}** reclamos (2021-2024) y evaluado en **{m['n_test']:,}** "
                f"de 2025. ROC-AUC **{m['lightgbm']['roc_auc']:.3f}** (regresión logística "
                f"**{m['logistica']['roc_auc']:.3f}**); sin el código de establecimiento, "
                f"**{m['sin_establecimiento']['lightgbm']['roc_auc']:.3f}**. Describe asociaciones, no causas.")
    a, b, c = st.columns(3)
    diag = dict(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=TENUE, dash="dash", width=1),
                showlegend=False, hoverinfo="skip")
    fig = go.Figure([go.Scatter(**diag), go.Scatter(
        x=cm["roc"]["fpr"], y=cm["roc"]["tpr"], mode="lines", fill="tozeroy", line=dict(color=CIAN, width=3),
        fillcolor="rgba(34,211,238,0.12)", name=f"AUC {m['lightgbm']['roc_auc']:.3f}")])
    fig.update_xaxes(title="Falsos positivos")
    fig.update_yaxes(title="Verdaderos positivos")
    fig.update_layout(showlegend=False)
    a.plotly_chart(estilo(fig, f"Curva ROC 2025 · AUC {m['lightgbm']['roc_auc']:.3f}", 340), width="stretch")
    fig = go.Figure([go.Scatter(
        x=cm["pr"]["recall"], y=cm["pr"]["precision"], mode="lines", line=dict(color=MAGENTA, width=3),
        name=f"PR-AUC {m['lightgbm']['pr_auc']:.3f}")])
    fig.add_hline(cm["prevalencia"], line_dash="dash", line_color=TENUE,
                  annotation_text=f"Prevalencia {cm['prevalencia']:.0%}", annotation_font_color=TENUE)
    fig.update_xaxes(title="Exhaustividad (recall)")
    fig.update_yaxes(title="Precisión")
    fig.update_layout(showlegend=False)
    b.plotly_chart(estilo(fig, f"Precisión y exhaustividad · PR-AUC {m['lightgbm']['pr_auc']:.3f}", 340),
                   width="stretch")
    fig = go.Figure([go.Scatter(**diag), go.Scatter(
        x=cm["calibracion"]["predicha"], y=cm["calibracion"]["observada"], mode="lines+markers",
        line=dict(color=AMBAR, width=3), marker=dict(size=9), name="Modelo")])
    fig.update_xaxes(title="Probabilidad predicha")
    fig.update_yaxes(title="Frecuencia observada")
    fig.update_layout(showlegend=False)
    c.plotly_chart(estilo(fig, f"Calibración (Brier {m['lightgbm']['brier']:.3f})", 340), width="stretch")

    nombres = {"CO_ADMIN_SUCE": "Establecimiento", "DE_CLASIF_1": "Causa principal", "DE_SERVICIO": "Servicio",
               "DE_MEDIO_RECEPCION": "Medio de recepción", "DE_COMPETENCIA": "Competencia",
               "DE_TIPO_INSTITUCION": "Tipo de institución", "DE_MEDIO_PRESENTACION": "Medio de presentación",
               "DIA_SEMANA": "Día de la semana"}
    imp = pd.Series(cm["shap"]).sort_values()
    izq, der = st.columns(2)
    fig = go.Figure(go.Bar(x=imp.values, y=[nombres.get(i, i) for i in imp.index], orientation="h",
                           marker=dict(color=imp.values, colorscale=[[0, VIOLETA], [1, MAGENTA]],
                                       cornerradius=6)))
    fig.update_xaxes(title="Impacto medio en log-odds (|SHAP|)")
    izq.plotly_chart(estilo(fig, "Variables más asociadas a un reclamo fundado", 380), width="stretch")

    p, lim = T["funnel"], T["limites"]
    fig = go.Figure()
    for zona, color in [("Dentro", "rgba(164,156,200,0.45)"), ("Por encima", CORAL), ("Por debajo", CIAN)]:
        g = p[p["zona"] == zona]
        fig.add_scatter(x=g["n"], y=g["tasa"], mode="markers", name=zona,
                        marker=dict(color=color, size=7), hovertemplate="%{x:,} reclamos · %{y:.0%}<extra></extra>")
    for clave, estilo_linea in [("95", "dash"), ("99.8", "dot")]:
        for lado in ("inf", "sup"):
            fig.add_scatter(x=lim["n"], y=lim[f"{lado}_{clave}"], mode="lines", showlegend=False,
                            hoverinfo="skip", line=dict(color=TENUE, width=1, dash=estilo_linea))
    fig.add_hline(lim["media"], line_color=TENUE, line_width=1)
    fig.update_xaxes(type="log", title="Reclamos con decisión (escala log)",
                     tickvals=[30, 100, 300, 1000, 3000, 10000], ticktext=["30", "100", "300", "1k", "3k", "10k"])
    fig.update_yaxes(tickformat=".0%", title="Proporción fundados", range=[-0.02, 1.02])
    der.plotly_chart(estilo(fig, "Variabilidad entre establecimientos (sin identificarlos)", 380),
                     width="stretch")
    st.markdown('<p class="nota">Límites de 95 % y 99,8 % ajustados por sobredispersión. El "fundado" lo decide '
                'la propia institución: una tasa alta puede reflejar más disposición a reconocer fallas. Sin ajuste '
                'por tipo de casos; no es un ranking de calidad.</p>', unsafe_allow_html=True)
