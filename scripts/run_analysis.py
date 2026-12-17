"""Ejecuta el análisis completo y genera figuras, métricas y tablas para el dashboard.

Uso: python scripts/run_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from reclamos import benchmark, model, survival  # noqa: E402
from reclamos.features import PLAZO_LEGAL_DIAS_HABILES, agregar_variables  # noqa: E402

FIG = RAIZ / "reports" / "figures"
PROC = RAIZ / "data" / "processed"
FIG.mkdir(parents=True, exist_ok=True)

# Mismo estilo que el dashboard: panel morado oscuro con acentos cian, magenta y ámbar.
AZUL, NARANJA, GRIS = "#22D3EE", "#FB7185", "#A49CC8"
PANEL, TEXTO, TENUE, LINEA = "#15103A", "#ECE9FF", "#A49CC8", "#6B6394"
SERIES = ["#22D3EE", "#E040FB", "#FBBF24", "#8B5CF6", "#FB7185", "#34D399"]
plt.rcParams.update({
    "figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "font.size": 10, "figure.facecolor": PANEL, "axes.facecolor": PANEL, "savefig.facecolor": PANEL,
    "text.color": TEXTO, "axes.labelcolor": TEXTO, "axes.titlecolor": TEXTO, "xtick.color": TENUE,
    "ytick.color": TENUE, "axes.edgecolor": LINEA, "axes.grid": True, "grid.color": "#2A2357",
    "grid.linewidth": 0.6, "legend.labelcolor": TEXTO, "axes.prop_cycle": plt.cycler(color=SERIES)})


TABLERO = RAIZ / "data" / "processed" / "tablero"
TABLERO.mkdir(parents=True, exist_ok=True)


def guardar(nombre: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG / nombre, bbox_inches="tight")
    plt.close()


def corto(s: str, n: int = 55) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def main() -> None:
    df = agregar_variables(pd.read_parquet(PROC / "reclamos.parquet"))
    df = df[df["FE_PRESEN_RECLA"].between("2021-01-01", "2026-06-30")]
    corte = df["FE_PRESEN_RECLA"].max()
    out: dict = {"n_reclamos": int(len(df)), "fecha_corte": str(corte.date()),
                 "establecimientos": int(df["CO_ADMIN_SUCE"].nunique())}

    # 1. Serie mensual
    serie = (df.groupby(["MES_PRESEN", "DE_TIPO_INSTITUCION"]).size().unstack(fill_value=0))
    serie.to_parquet(PROC / "serie_mensual.parquet")
    ax = serie[["IPRESS", "IAFAS"]].plot(figsize=(9, 3.6), color=[AZUL, "#E040FB"], lw=2)
    ax.set(title="Reclamos en salud presentados por mes", xlabel="", ylabel="Reclamos")
    ax.legend(["Establecimientos (IPRESS)", "Aseguradoras (IAFAS)"], frameon=False)
    guardar("01_serie_mensual.png")

    # 2. Causas principales
    causas = df["DE_CLASIF_1"].value_counts().head(12)
    causas.rename("n").to_frame().to_parquet(PROC / "causas_top.parquet")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh([corto(c, 70) for c in causas.index[::-1]], causas.values[::-1], color=AZUL)
    ax.set(title="12 causas más frecuentes de reclamo (2021-2026)", xlabel="Reclamos")
    guardar("02_causas.png")

    # 3. Supervivencia: tiempo hasta el resultado
    d = survival.preparar(df, corte)
    # Tabla liviana para el dashboard (Streamlit Community Cloud tiene poca memoria): sin identificadores.
    panel = pd.DataFrame({
        "tipo": df["DE_TIPO_INSTITUCION"], "servicio": df["DE_SERVICIO"], "causa": df["DE_CLASIF_1"],
        "anio": df["ANIO_PRESEN"].astype("int16"), "mes": df["MES_PRESEN"],
        "fundado": df["Y_FUNDADO"].astype("float32"),
        "dias": df["DIAS_HABILES_RESULTADO"].astype("float32")})
    panel = panel.join(d[["T", "EVENTO"]].astype({"T": "float32", "EVENTO": "float32"}))
    for c in ("tipo", "servicio", "causa"):
        panel[c] = panel[c].astype("category")
    panel.reset_index(drop=True).to_parquet(TABLERO / "panel.parquet", index=False)
    coh = d[d["ANIO_PRESEN"].between(2022, 2026) & d["DE_TIPO_INSTITUCION"].isin(["IPRESS", "IAFAS"])]
    cronicas = survival.entidades_cronicas(coh)
    # Misma regla que el titular: sin las entidades con registro crónicamente sin actualizar.
    ipress = coh[coh["DE_TIPO_INSTITUCION"] == "IPRESS"]
    kms = survival.km_por_grupo(ipress[~ipress["CO_ADMIN_DECLA"].isin(cronicas)], "DE_SERVICIO", top=6)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for _, km in kms.items():
        km.plot_survival_function(ax=ax, ci_show=False, lw=2)
    ax.axvline(PLAZO_LEGAL_DIAS_HABILES, color=TENUE, ls="--", lw=1)
    ax.text(PLAZO_LEGAL_DIAS_HABILES + 1, 0.9, "Plazo legal\n30 días hábiles", fontsize=9)
    ax.set(xlim=(0, 90), title="Reclamos aún sin resultado registrado según días hábiles (IPRESS 2022-2026)",
           xlabel="Días hábiles desde la presentación", ylabel="Proporción sin resultado (Kaplan-Meier)")
    ax.legend(frameon=False, fontsize=8)
    fig.text(0.5, -0.02, "Sin las entidades con registro crónicamente sin actualizar "
             "(misma regla que el titular).",
             ha="center", fontsize=8, color=TENUE)
    guardar("03_kaplan_meier_servicio.png")
    curvas = []
    for nombre, km in kms.items():
        sf = km.survival_function_.iloc[:, 0]
        t = np.arange(0, 91)
        curvas.append(pd.DataFrame({"servicio": nombre, "dia": t,
                                    "sin_resultado": sf.reindex(sf.index.union(t)).ffill().loc[t].values}))
    pd.concat(curvas).to_parquet(TABLERO / "km_servicio.parquet", index=False)
    serv = survival.sensibilidad_por_cohorte(ipress[ipress["DE_SERVICIO"].isin(list(kms))], ["DE_SERVICIO"],
                                             cronicas)
    out["sin_resultado_dia30_por_servicio_ipress"] = {
        r.DE_SERVICIO: {"cota_inferior": round(r.cota_inferior, 4),
                        "sin_entidades_cronicas": round(r.sin_cronicas, 4),
                        "km_todas": round(r.km_todas, 4)} for r in serv.itertuples()}

    # Sensibilidad de la definición de "registro crónico" (umbral y definición sin circularidad).
    por = ["DE_TIPO_INSTITUCION", "ANIO_PRESEN"]
    umbrales = {}
    for nombre, kw in [("umbral_30", {"umbral": 0.3}), ("umbral_50", {"umbral": 0.5}),
                       ("umbral_70", {"umbral": 0.7}), ("solo_cohorte_2022", {"anios": (2022, 2022)})]:
        c = survival.entidades_cronicas(coh, **kw)
        sv = survival.sensibilidad_por_cohorte(coh[coh["ANIO_PRESEN"].between(2023, 2025)], por, c)
        umbrales[nombre] = {"entidades": int(len(c)), **{
            f"{r.DE_TIPO_INSTITUCION} {int(r.ANIO_PRESEN)}": round(r.sin_cronicas, 4)
            for r in sv.itertuples()}}
    out["sensibilidad_definicion_cronicas"] = umbrales

    # Reclamos sin resultado registrado al día hábil 30, por cohorte de presentación.
    # 2021 se excluye: es el primer año del registro y su cobertura es incompleta (~1 200 reclamos/mes
    # frente a ~14 000 desde 2023), con reclamos que se declaran tarde y de forma selectiva.
    # Se reporta un rango: los pendientes antiguos se concentran en pocas entidades que parecen no
    # actualizar su registro, así que no todo pendiente es un reclamo sin respuesta.
    inc = survival.sensibilidad_por_cohorte(coh, por, cronicas)
    inc["ANIO_PRESEN"] = inc["ANIO_PRESEN"].astype(int)
    conc = (coh[coh["EVENTO"] == 0].groupby(por)["CO_ADMIN_DECLA"]
            .agg(lambda x: x.value_counts().head(5).sum() / len(x)).rename("pendientes_top5").reset_index())
    inc = inc.merge(conc, on=por, how="left")
    inc.to_parquet(PROC / "sin_resultado_cohorte.parquet", index=False)
    cron = coh[coh["CO_ADMIN_DECLA"].isin(cronicas)]
    out["sin_resultado_dia30_por_cohorte"] = {
        "entidades_cronicas": cron.groupby("DE_TIPO_INSTITUCION")["CO_ADMIN_DECLA"].nunique().to_dict(),
        **{t: {int(r.ANIO_PRESEN): {
            "n": int(r.n), "pendientes": int(r.pendientes),
            "pendientes_en_5_entidades": round(r.pendientes_top5, 4),
            "km_todas": round(r.km_todas, 4), "ic95": [round(r.ic95_inf, 4), round(r.ic95_sup, 4)],
            "sin_entidades_cronicas": round(r.sin_cronicas, 4),
            "cota_inferior_pendientes_a_tiempo": round(r.cota_inferior, 4),
            "ingenua_solo_resueltos": round(r.ingenua_solo_resueltos, 4)}
            for r in g.itertuples()} for t, g in inc.groupby("DE_TIPO_INSTITUCION")}}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, tipo in zip(axs, ["IPRESS", "IAFAS"], strict=True):
        c = AZUL if tipo == "IPRESS" else "#E040FB"
        g = inc[inc["DE_TIPO_INSTITUCION"] == tipo].sort_values("ANIO_PRESEN")
        x = g["ANIO_PRESEN"].values
        ax.fill_between(x, g["cota_inferior"], g["km_todas"], color=c, alpha=0.15,
                        label="Rango plausible")
        ax.plot(x, g["km_todas"], "-", color=c, lw=1, alpha=0.7, label="Todas las entidades")
        ax.plot(x, g["sin_cronicas"], "-", color=c, lw=2.5, label="Sin entidades con registro crónico")
        ax.plot(x[:-1], g["sin_cronicas"].values[:-1], "o", color=c, ms=6)
        ax.plot(x[-1:], g["sin_cronicas"].values[-1:], "o", mfc=PANEL, mec=c, ms=7, mew=2)
        ax.annotate("2026\nprovisional", (x[-1], g["sin_cronicas"].values[-1]), textcoords="offset points",
                    xytext=(-8, 12), ha="center", fontsize=8, color=GRIS)
        ax.set(title=tipo, xlabel="Año de presentación", xticks=x)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axs[0].set_ylabel("Reclamos sin resultado registrado\nal día hábil 30")
    axs[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Reclamos sin resultado registrado al cumplirse el plazo legal (30 días hábiles)",
                 fontweight="bold")
    fig.text(0.5, -0.03, "Banda: entre contar los pendientes como resueltos a tiempo (cota inferior) y como "
             "sin resultado (Kaplan-Meier, todas las entidades). No es una evaluación de cumplimiento legal.",
             ha="center", fontsize=8, color=TENUE)
    guardar("08_sin_resultado_cohorte.png")

    cox = survival.cox(d, ["DE_TIPO_INSTITUCION", "DE_SERVICIO", "DE_MEDIO_PRESENTACION", "DE_COMPETENCIA"])
    hr = cox.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
    hr = hr.sort_values("exp(coef)")
    out["cox_concordancia"] = round(float(cox.concordance_index_), 4)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    y = np.arange(len(hr))
    ax.errorbar(hr["exp(coef)"], y, xerr=[hr["exp(coef)"] - hr["exp(coef) lower 95%"],
                hr["exp(coef) upper 95%"] - hr["exp(coef)"]], fmt="o", color=AZUL, ms=4)
    ax.axvline(1, color=TENUE, lw=0.8)
    ax.set_yticks(y, [corto(i, 60) for i in hr.index])
    ax.set_xscale("log")
    ax.set(title="Modelo de Cox: qué acelera (>1) o retrasa (<1) la respuesta",
           xlabel="Hazard ratio (escala log)")
    guardar("04_cox_hazard_ratios.png")

    # 4. Modelo predictivo: ¿el reclamo resultará fundado?
    part = model.particion_temporal(df, 2025)
    _, m_log = model.baseline_logistica(part)
    gbm, m_gbm, _, Xte = model.lightgbm(part)
    _, m_log_sin = model.baseline_logistica(part, model.SIN_ESTABLECIMIENTO)
    gbm_sin, m_gbm_sin, _, Xte_sin = model.lightgbm(part, features=model.SIN_ESTABLECIMIENTO)
    yte = part.test["Y_FUNDADO"].values
    p = gbm.predict_proba(Xte)[:, 1]
    m_gbm["ic95_bootstrap"] = model.ic_bootstrap(yte, p)
    m_gbm_sin["ic95_bootstrap"] = model.ic_bootstrap(yte, gbm_sin.predict_proba(Xte_sin)[:, 1])
    resultado = df.loc[df["DE_RESULTADO"].notna(), "DE_RESULTADO"]
    out["modelo"] = {"n_train": len(part.train), "n_test": len(part.test),
                     "variables": model.FEATURES,
                     "excluidos_concluido_anticipadamente": round(
                         float((resultado == "Concluido anticipadamente").mean()), 4),
                     "logistica": m_log, "lightgbm": m_gbm,
                     "sin_establecimiento": {"logistica": m_log_sin, "lightgbm": m_gbm_sin},
                     "mejor_iteracion": int(gbm.best_iteration_ or gbm.n_estimators)}

    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    fpr, tpr, _ = roc_curve(yte, p)
    axs[0].plot(fpr, tpr, color=AZUL, lw=2, label=f"Con establecimiento AUC={m_gbm['roc_auc']:.3f}")
    axs[0].plot([0, 1], [0, 1], color=GRIS, ls="--")
    axs[0].set(title="Curva ROC (test 2025)", xlabel="Falsos positivos", ylabel="Verdaderos positivos")
    axs[0].plot([], [], " ", label=f"Sin establecimiento AUC={m_gbm_sin['roc_auc']:.3f}")
    axs[0].legend(frameon=False)
    pr, rc, _ = precision_recall_curve(yte, p)
    axs[1].plot(rc, pr, color=AZUL, lw=2, label=f"PR-AUC={m_gbm['pr_auc']:.3f}")
    axs[1].axhline(yte.mean(), color=GRIS, ls="--", label=f"Prevalencia={yte.mean():.2f}")
    axs[1].set(title="Precisión-exhaustividad", xlabel="Recall", ylabel="Precisión")
    axs[1].legend(frameon=False)
    fp, mp = calibration_curve(yte, p, n_bins=10, strategy="quantile")
    axs[2].plot(mp, fp, "o-", color=AZUL)
    axs[2].plot([0, 1], [0, 1], color=GRIS, ls="--")
    axs[2].set(title=f"Calibración (Brier={m_gbm['brier']:.3f})", xlabel="Probabilidad predicha",
               ylabel="Frecuencia observada")
    guardar("05_modelo_evaluacion.png")
    idx_roc = np.unique(np.linspace(0, len(fpr) - 1, 300).astype(int))
    idx_pr = np.unique(np.linspace(0, len(pr) - 1, 300).astype(int))
    curvas_modelo = {"roc": {"fpr": fpr[idx_roc].round(4).tolist(), "tpr": tpr[idx_roc].round(4).tolist()},
                     "pr": {"recall": rc[idx_pr].round(4).tolist(),
                            "precision": pr[idx_pr].round(4).tolist()},
                     "calibracion": {"predicha": mp.round(4).tolist(), "observada": fp.round(4).tolist()},
                     "prevalencia": round(float(yte.mean()), 4)}

    muestra = Xte.sample(min(5000, len(Xte)), random_state=7)
    sv = shap.TreeExplainer(gbm).shap_values(muestra)
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.Series(np.abs(sv).mean(axis=0), index=muestra.columns).sort_values()
    out["shap_importancia"] = imp.round(4)[::-1].to_dict()
    curvas_modelo["shap"] = imp.round(4)[::-1].to_dict()
    (TABLERO / "modelo_curvas.json").write_text(json.dumps(curvas_modelo), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp.index, imp.values, color=AZUL)
    ax.set(title="Importancia de variables (media |SHAP|)\nasociación, no causalidad",
           xlabel="Impacto medio en log-odds")
    guardar("06_shap_importancia.png")

    # 5. Variabilidad entre establecimientos (IPRESS): funnel plot con sobredispersión.
    # No se publica un ranking con identificadores: solo la distribución.
    g = benchmark.tasas(df[df["DE_TIPO_INSTITUCION"] == "IPRESS"], min_n=30)
    f = benchmark.funnel_sobredispersion(g["k"], g["n"])
    fuera = {}
    for nombre, sd in [("binomial", False), ("sobredispersion", True)]:
        for z, etiqueta in [(1.96, "95"), (3.09, "99.8")]:
            c = benchmark.clasificar(g, f, z, sd)
            fuera[f"{nombre}_{etiqueta}"] = {k: int((c == k).sum()) for k in ("Por encima", "Por debajo")}
    out["benchmark"] = {"establecimientos": int(len(g)), "media": round(f.p0, 4), "phi": round(f.phi, 2),
                        "tau_logit": round(float(np.sqrt(f.tau2)), 4), "fuera_de_limites": fuera}
    senal = benchmark.clasificar(g, f, 3.09, True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colores = senal.map({"Por encima": NARANJA, "Dentro": GRIS, "Por debajo": AZUL})
    ax.scatter(g["n"], g["tasa_cruda"], s=10, c=colores, alpha=0.7)
    n = np.logspace(np.log10(g["n"].min()), np.log10(g["n"].max()), 200)
    for z, ls in [(1.96, "--"), (3.09, ":")]:
        for sd, col in [(False, LINEA), (True, TEXTO)]:
            inf, sup = f.limites(n, z, sd)
            ax.plot(n, sup, color=col, lw=0.8, ls=ls)
            ax.plot(n, inf, color=col, lw=0.8, ls=ls)
    ax.axhline(f.p0, color=TEXTO, lw=1)
    ax.set_xscale("log")
    ax.set(ylim=(-0.02, 1.02), xlabel="Reclamos resueltos (escala log)", ylabel="Proporción fundados",
           title="Variabilidad entre establecimientos en la proporción de reclamos fundados\n"
                 "claras: límites 95 % y 99.8 % con sobredispersión (logit); tenues: binomiales")
    fig.text(0.5, -0.04, "El 'fundado' lo decide la propia institución: una tasa alta puede reflejar más "
             "disposición a reconocer fallas.\nSin ajuste por tipo de casos. No es un ranking de calidad.",
             ha="center", fontsize=8, color=TENUE)
    guardar("07_funnel_establecimientos.png")
    # Para el dashboard: solo tamaño, tasa y zona, sin identificadores ni seudónimos.
    puntos = pd.DataFrame({"n": g["n"].values, "tasa": g["tasa_cruda"].values, "zona": senal.values})
    puntos.sample(frac=1, random_state=7).to_parquet(TABLERO / "funnel_puntos.parquet", index=False)
    lim = {"n": n.round(2).tolist(), "media": round(f.p0, 4)}
    for z, etiqueta in [(1.96, "95"), (3.09, "99.8")]:
        inf, sup = f.limites(n, z, True)
        lim[f"inf_{etiqueta}"], lim[f"sup_{etiqueta}"] = np.round(inf, 4).tolist(), np.round(sup, 4).tolist()
    (TABLERO / "funnel_limites.json").write_text(json.dumps(lim), encoding="utf-8")

    texto = json.dumps(out, indent=2, ensure_ascii=False, default=str)
    (RAIZ / "reports" / "metrics.json").write_text(texto, encoding="utf-8")
    print("Métricas en reports/metrics.json")


if __name__ == "__main__":
    main()
