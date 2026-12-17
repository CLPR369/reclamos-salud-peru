# 🩺 Reclamos en salud del Perú: tiempos de respuesta, predicción y variabilidad entre establecimientos

[![CI](https://github.com/CLPR369/reclamos-salud-peru/actions/workflows/ci.yml/badge.svg)](https://github.com/CLPR369/reclamos-salud-peru/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![Licencia](https://img.shields.io/badge/c%C3%B3digo-MIT-green)
[![Dashboard](https://img.shields.io/badge/dashboard-en%20l%C3%ADnea-E040FB)](https://reclamos-salud-peru.streamlit.app/)

> **In English.** Survival analysis, predictive modelling and funnel plots on **688k patient complaints** filed with
> Peru's health services regulator (SUSALUD open data, 2021 to mid-2026). Key result: about **1 in 10 complaints
> against health facilities has no recorded outcome when the 30-business-day legal deadline expires** (10-12% in
> 2023-2025, robust to sensitivity checks). At insurers, pending cases are **concentrated in 5 institutions**
> (94-99% of each 2022-2025 cohort), a pattern consistent with records not being updated (unverified); excluding
> them, 2-8% lack an outcome. Methods: Kaplan-Meier with right-censoring and Peruvian holidays, sensitivity bounds,
> temporal validation of LightGBM vs logistic regression (ROC-AUC 0.767, 0.700 without facility ID, bootstrap CIs),
> SHAP, and Spiegelhalter overdispersion-adjusted funnel plots on the logit scale. Fully reproducible
> (`uv.lock`, one command, SHA-256 checked sources, 22 tests, CI).

Análisis de **688 mil reclamos** presentados por usuarios de servicios de salud en el Perú entre enero de 2021 y junio
de 2026, a partir de los [datos abiertos de SUSALUD](http://datos.susalud.gob.pe/dataset/reclamos). Responde tres
preguntas que importan a una oficina de **calidad y seguridad del paciente**:

1. **¿Se responde a tiempo?** Proporción de reclamos sin resultado registrado al vencer el plazo legal de 30 días hábiles, con análisis de supervivencia y un rango de sensibilidad.
2. **¿Qué se asocia a que un reclamo sea declarado fundado?** Modelo con validación temporal y explicabilidad (SHAP).
3. **¿Cuánto varían los establecimientos entre sí?** *Funnel plot* con ajuste por sobredispersión, sin publicar un ranking.

**Glosario.** **IPRESS**: establecimientos que atienden (hospitales, clínicas, centros de salud). **IAFAS**: quienes
financian o aseguran (SIS, EsSalud, EPS, aseguradoras privadas). **UGIPRESS**: unidades que gestionan IPRESS.
**Fundado**: la institución reclamada reconoce que el reclamo tiene razón, total o parcialmente.

## Hallazgos principales

<p align="center"><img src="reports/figures/08_sin_resultado_cohorte.png" width="95%"></p>

| | Resultado |
|---|---|
| Establecimientos (IPRESS) | **Alrededor de 1 de cada 10 reclamos no tiene resultado registrado al día hábil 30**: 10.5 %, 10.1 % y 12.4 % en las cohortes 2023, 2024 y 2025 (rango de sensibilidad 8-14 %). La cohorte 2026 sigue abierta. |
| Aseguradoras (IAFAS) | Los reclamos sin resultado están **concentrados en 5 IAFAS**, que reúnen entre el 94 % y el 99 % de los pendientes de cada cohorte 2022-2025. El patrón es compatible con registros que no se actualizan, pero **no está verificado**: también podría tratarse de reclamos sin atender. Sin esas entidades, la proporción queda entre 2 % y 8 % desde 2023, según el criterio usado. |
| Por qué importa medirlo bien | Calcular el porcentaje solo con reclamos ya resueltos esconde a los pendientes. En IPRESS 2025 daría 8.6 % en lugar de 12.4 %. |
| Servicio más lento (IPRESS) | **Hospitalización**: 21 % sin resultado registrado al día hábil 30 (rango 13-24 %), frente a 12 % en consulta externa (rango 8-12 %), con la misma regla que el titular. Muchos reclamos se resuelven al filo del plazo. |
| Modelo predictivo | ROC-AUC **0.767** (IC 95 % 0.764-0.770) en 2025, entrenado con 2021-2024; **0.700 sin el código de establecimiento**. Prevalencia de fundados 26 %. |
| Variabilidad institucional | El establecimiento es la variable más asociada a que un reclamo sea declarado fundado. Con límites ajustados por sobredispersión, 23 de 347 establecimientos quedan por encima y 23 por debajo del límite de 99.8 % (con límites binomiales ingenuos serían 236). |

*Alcance: las cifras miden resultados **registrados** en el sistema de SUSALUD, no incumplimientos legales comprobados
(ver [Limitaciones](#limitaciones)).*

La lectura para gestión: alrededor de uno de cada diez reclamos en establecimientos sigue sin resultado registrado al
vencer el plazo, y la hospitalización es el servicio más rezagado. Antes de sacar conclusiones sobre las aseguradoras
habría que verificar con las propias entidades por qué tantos reclamos figuran pendientes.

<p align="center"><a href="https://reclamos-salud-peru.streamlit.app/"><img src="reports/figures/00_dashboard.png" width="90%"></a><br><em><a href="https://reclamos-salud-peru.streamlit.app/">Abrir el dashboard interactivo</a> (Streamlit).</em></p>

<p align="center"><img src="reports/figures/03_kaplan_meier_servicio.png" width="85%"></p>

## Metodología

### 1. Ingesta y limpieza (`src/reclamos/ingest.py`)
- Consolida los 6 archivos anuales (Excel) en un único Parquet.
- Un mismo reclamo se re-declara cada mes mientras cambia de estado: se **deduplica por (administrado, código único)** conservando la última versión.
- Normaliza categorías mal escritas, convierte fechas `AAAAMMDD` y anula fechas de resultado anteriores a la presentación.
- Reemplaza los códigos de establecimiento por seudónimos (`E0001`...) y elimina los identificadores de reclamo (ver *Datos y ética*).

### 2. Tiempo hasta el resultado (`src/reclamos/survival.py`)
- **Plazo legal:** 30 días hábiles "contados desde el día siguiente de su recepción" ([DS 002-2019-SA](https://busquedas.elperuano.pe/dispositivo/NL/1736853-1), art. 11). El tiempo se mide en días hábiles del intervalo (presentación, resultado], sin fines de semana ni **feriados nacionales del Perú** (librería `holidays`).
- **Evento:** el reclamo tiene resultado registrado. **Censura:** sigue pendiente al corte (30/06/2026).
- **Métrica:** S(30) de Kaplan-Meier por tipo de institución y año de presentación, con IC 95 %. En las cohortes 2022-2025 todo reclamo tiene más de 30 días hábiles de seguimiento, así que S(30) equivale a contar a los pendientes como "sin resultado"; Kaplan-Meier importa sobre todo para la cohorte 2026, aún abierta. Lo que corrige el sesgo de la tasa ingenua es **no excluir a los pendientes**.
- **Sensibilidad por entidad.** Se marcan como de *registro crónico* las entidades con al menos 30 reclamos presentados entre 2022 y 2025 y la mitad o más todavía sin resultado: 23 entidades, 5 con reclamos de IAFAS y 20 con reclamos de IPRESS (algunas declaran de ambos tipos). Un reclamo de 2022 que sigue "En trámite" en 2026 es más probablemente un registro sin actualizar que un caso en curso, aunque esto no se ha verificado con las entidades. Se reporta un rango: desde contar a los pendientes como resueltos a tiempo (cota inferior) hasta contarlos como sin resultado (todas las entidades); la cifra central excluye a las entidades de registro crónico.
- **¿Depende del criterio?** Como las entidades se eligen por su propio resultado, se probaron otros umbrales y una definición tomada solo de la cohorte 2022, que no se superpone con las cohortes reportadas. La cifra de IPRESS es estable; la de IAFAS depende del criterio:

  | Criterio de registro crónico | Entidades | IPRESS 2023 / 2024 / 2025 | IAFAS 2023 / 2024 / 2025 |
  |---|---|---|---|
  | ≥30 % sin resultado | 37 | 10.4 / 9.9 / 11.9 % | 4.4 / 2.6 / 2.1 % |
  | **≥50 % sin resultado (central)** | 23 | **10.5 / 10.1 / 12.4 %** | **4.6 / 2.6 / 2.1 %** |
  | ≥70 % sin resultado | 9 | 10.8 / 10.6 / 13.1 % | 7.6 / 5.5 / 4.6 % |
  | Definida solo con la cohorte 2022 | 11 | 10.4 / 10.3 / 13.3 % | 7.6 / 5.5 / 4.6 % |
- **Cohortes 2022-2026.** 2021 se excluye: es el primer año del registro y su cobertura es incompleta (unos 1 200 reclamos al mes frente a unos 14 000 desde 2023). 2022 también arranca con cobertura baja, por eso no entra en el titular.
- Se excluyen 4 397 registros trasladados a otra entidad, acumulados o archivados por duplicidad (no los resuelve quien los declara) y 1 197 con fecha de resultado posterior al corte (errores de registro).
- Curvas de Kaplan-Meier por servicio, con la misma regla que el titular. Como análisis exploratorio se ajusta un modelo de Cox (índice de concordancia 0.59, bajo); no se usa para conclusiones porque falta verificar el supuesto de riesgos proporcionales y modelar riesgos competitivos.

### 3. Modelo predictivo (`src/reclamos/model.py`)
- **Pregunta:** entre los reclamos que llegan a una decisión de fondo, ¿qué atributos se asocian a que la institución lo declare *fundado o fundado parcial* frente a *infundado o improcedente*? Se excluyen los pendientes y el 38 % concluido anticipadamente (desistimiento, trato directo), que es una selección no aleatoria.
- **Autocalificación:** quien decide si el reclamo es fundado es la propia institución reclamada. Que el establecimiento sea la variable más importante refleja en parte **cómo califica cada institución**, no el mérito del reclamo.
- **Solo variables conocidas al presentar el reclamo:** tipo de institución, medio de presentación y de recepción, servicio, competencia, causa principal, establecimiento y día de la semana. Se retiraron *trasladado* (es un estado posterior y era constante) y *número de causas* (puede completarse durante la investigación). Una prueba automática lo verifica.
- **Validación temporal estricta:** entrenamiento 2021-2024 (231 mil), prueba en 2025 (96 mil), early stopping con el último 15 % temporal del entrenamiento. El establecimiento entra como categoría aprendida solo con el entrenamiento; los establecimientos nuevos o con menos de 30 casos se agrupan en "Otro".
- **Resultados con IC 95 % por bootstrap:** LightGBM ROC-AUC 0.767 (0.764-0.770), PR-AUC 0.548, Brier 0.161; regresión logística 0.766. Sin el código de establecimiento: 0.700 (0.696-0.704). La ganancia del modelo complejo es mínima; en producción preferiría la logística por interpretabilidad.
- Explicabilidad con **SHAP**, que mide asociación con la predicción, no causalidad.

<p align="center"><img src="reports/figures/05_modelo_evaluacion.png" width="95%"></p>
<p align="center"><img src="reports/figures/06_shap_importancia.png" width="60%"></p>

### 4. Variabilidad entre establecimientos (`src/reclamos/benchmark.py`)
Una tasa cruda de 100 % con 3 reclamos no dice lo mismo que 30 % con 3 000. Con 347 establecimientos y cientos de miles
de reclamos, los límites binomiales de un *funnel plot* son tan estrechos que 236 establecimientos "se desvían" al 99.8 %:
la variación real entre instituciones es mucho mayor que el azar binomial (factor de sobredispersión φ = 55.9). Siguiendo
a Spiegelhalter (2005), se estima la varianza entre establecimientos con z-scores winsorizados al 10 % **en escala
logit** (τ = 0.64), lo que da límites asimétricos que nunca salen de 0-100 %. Con ese ajuste, 23 establecimientos quedan
por encima y 23 por debajo del límite de 99.8 %.

**Cautelas.** No hay ajuste por tipo de casos. Como el "fundado" lo decide la propia institución, una tasa alta puede
reflejar más disposición a reconocer fallas y no peor calidad. Por eso **el repositorio no publica un ranking** ni los
códigos reales de los establecimientos.

<p align="center"><img src="reports/figures/07_funnel_establecimientos.png" width="80%"></p>

## Datos y ética

- **Fuente:** [Reclamos, SUSALUD Datos Abiertos](http://datos.susalud.gob.pe/dataset/reclamos), publicado por la
  Superintendencia Nacional de Salud. Versión usada: archivos `RECLAMOS_2021_v3` a `RECLAMOS_2026` (dataset modificado
  el 17/09/2026, descargado a fines de noviembre de 2026). Las huellas SHA-256 de cada archivo están en `data/raw/SHA256SUMS`.
- **Licencia de los datos:** la ficha del dataset no especifica una licencia ("License Not Specified"), pero el
  [portal de datos abiertos de SUSALUD](http://datos.susalud.gob.pe/nosotros) declara que su información se publica para
  ser "reutilizada libremente por personas o instituciones públicas o privadas, sin limitaciones". Se citan la fuente y la
  versión. La licencia MIT de este repositorio cubre **solo el código**; los datos derivados conservan las condiciones de
  SUSALUD.
- **Norma:** Reglamento para la Gestión de Reclamos y Denuncias de los Usuarios de las IAFAS, IPRESS y UGIPRESS,
  [DS 002-2019-SA](https://busquedas.elperuano.pe/dispositivo/NL/1736853-1), art. 11 (plazo máximo de 30 días hábiles).
- **Datos personales:** el dataset no contiene datos de pacientes (ni nombre, edad, sexo ni texto del reclamo). El
  Parquet publicado reemplaza los códigos de establecimiento por seudónimos y elimina los identificadores de reclamo.
  **No es anonimización:** como los datos crudos son públicos, cualquiera puede revertir los seudónimos. El propósito es
  que este repositorio no difunda un ranking nominal con una métrica que no ajusta por casuística.
- **Exclusiones:** el 38 % de los reclamos con resultado se concluyó anticipadamente y no entra al modelo de fundado;
  2021 no entra al análisis de plazos; 5 591 registros quedan fuera del análisis de supervivencia (trasladados,
  acumulados, duplicados o con fecha de resultado imposible).
- **Uso responsable:** los resultados describen patrones agregados del registro. No son una fiscalización, no prueban
  incumplimientos legales y no deben usarse para evaluar a un establecimiento individual ni para decidir sobre un reclamo.

## Cómo reproducir

Requiere [uv](https://docs.astral.sh/uv/). Python 3.11 y todas las versiones están fijadas en `.python-version` y `uv.lock`.

```bash
git clone https://github.com/CLPR369/reclamos-salud-peru.git
cd reclamos-salud-peru
uv sync --extra dev
uv run python scripts/reproducir.py              # análisis + pruebas desde el Parquet incluido (~2 min)
uv run python scripts/reproducir.py --descargar  # descarga los Excel de SUSALUD y parte de cero (~10 min)
```
`--descargar` verifica las huellas SHA-256: si SUSALUD actualizó un archivo, avisa que los números pueden variar. Sin uv:
`pip install -r requirements.txt` y `python scripts/reproducir.py`. Las figuras quedan en `reports/figures` y las
métricas en `reports/metrics.json`.

### Dashboard interactivo

En línea: **https://reclamos-salud-peru.streamlit.app/**. Para correrlo en local:

```bash
uv run streamlit run app/app.py
```
Filtros por tipo de institución, servicio y año; tendencia mensual, causas, tiempos de respuesta y resultados del modelo.
No muestra ni permite ordenar establecimientos. Su indicador de "sin resultado registrado" incluye a todas las entidades
(cota superior del rango).

## Estructura

```
├── app/app.py                 Dashboard en Streamlit (en línea en reclamos-salud-peru.streamlit.app)
├── CHANGELOG.md               Cambios entre versiones
├── data/processed/            Datos limpios y seudonimizados (Parquet) y tablas agregadas
├── data/raw/SHA256SUMS        Huellas de los archivos fuente
├── reports/figures/           Figuras generadas (00: captura del dashboard)
├── reports/metrics.json       Métricas del análisis y del modelo
├── scripts/reproducir.py      Un comando: descarga o ingesta (opcional), análisis y pruebas
├── scripts/run_analysis.py    Análisis completo
├── src/reclamos/              ingest · features · survival · model · benchmark
└── tests/                     22 pruebas: censura, feriados, sensibilidad, fuga temporal, funnel · CI en GitHub Actions
```

## Limitaciones
- La cobertura de reporte crece entre 2021 y 2023; las comparaciones de volumen entre años deben leerse con cuidado.
- Los días hábiles descuentan feriados nacionales, pero no los "días no laborables" que el Ejecutivo declara para el sector público; esto puede inflar levemente los tiempos de las IPRESS públicas.
- El dataset guarda el último estado declarado de cada reclamo. Si una entidad declara tarde sus resultados, parte de los pendientes de las cohortes recientes (sobre todo 2026) podría estar ya resuelta.
- El plazo se mide hasta la fecha de resultado, no hasta la notificación al usuario.
- El dataset no incluye el texto del reclamo ni la región del establecimiento; un siguiente paso es cruzarlo con RENIPRESS para análisis geográfico y por sector (público, privado, EsSalud).
- El modelo describe patrones históricos de autocalificación; no evalúa si una decisión fue correcta.
- La concentración de pendientes en pocas IAFAS e IPRESS se interpreta como posible falta de actualización del registro, pero no se ha contrastado con SUSALUD ni con las entidades.
- Las cifras son de resultados registrados, no de incumplimientos legales comprobados. Este análisis no es una fiscalización.
- `--descargar` depende de que SUSALUD mantenga los archivos y su formato; si cambian, las huellas SHA-256 lo detectan.

## Próximamente
1. **v1.1** (cuando se publique 2026 completo).
2. **Análisis por sector** (público, privado, EsSalud) cruzando con RENIPRESS, que además permitirá medir el efecto de los días no laborables.

Los cambios entre versiones están en [CHANGELOG.md](CHANGELOG.md).

## Autor
**Christian Polo Rosas**, Bachiller en Bioingeniería (UTEC). Trabajo en calidad y seguridad del paciente en el sector salud.
Proyecto personal de ciencia de datos aplicada a la gestión de la calidad en salud.

Datos: Superintendencia Nacional de Salud (SUSALUD), Plataforma de Datos Abiertos. Código bajo licencia MIT.
