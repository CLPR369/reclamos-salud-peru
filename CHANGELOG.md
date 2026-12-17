# Cambios

## 1.0.0 (diciembre de 2026): primera versión pública

Hubo versiones internas previas que no se publicaron.

**Tiempos de respuesta**
- La métrica se llama ahora "sin resultado registrado al día hábil 30" y no "incumplimiento": mide el registro, no un incumplimiento legal comprobado.
- Se cuentan los reclamos pendientes (Kaplan-Meier con censura). La primera versión interna calculaba el porcentaje solo con reclamos resueltos, lo que escondía a los pendientes y hacía parecer que la situación mejoraba sola.
- Días hábiles desde el día siguiente a la recepción (DS 002-2019-SA, art. 11) y sin feriados nacionales.
- Sensibilidad por entidad: los pendientes antiguos se concentran en pocas entidades (hipótesis no verificada: registros sin actualizar). Se reporta un rango, la cifra central sin esas entidades y una tabla con otros criterios.
- Hospitalización y demás servicios con la misma regla que el titular.
- 2021 excluido por cobertura incompleta; 2022 fuera del titular; 2026 marcado como provisional.

**Establecimientos**
- Se retiró el ranking con códigos de establecimiento; el Parquet usa seudónimos.
- Funnel plot con ajuste por sobredispersión de Spiegelhalter en escala logit (antes, límites binomiales que marcaban a casi todos).

**Modelo**
- Solo variables conocidas al presentar el reclamo; se retiraron "trasladado" y "número de causas".
- AUC con y sin código de establecimiento, con IC 95 % por bootstrap.
- Interpretación como asociación y autocalificación institucional, condicionada a los reclamos con decisión de fondo.

**Reproducibilidad**
- Captura del dashboard en la portada.
- Python 3.11 fijado, `uv.lock`, `scripts/reproducir.py` (con opción `--descargar` y verificación SHA-256).
- 22 pruebas con datos sintéticos: censura, feriados, sensibilidad por entidad, fuga temporal, funnel.
