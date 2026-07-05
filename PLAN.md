# PLAN.md
# EVA02 — Diagnóstico y análisis predictivo sobre un conjunto de datos de mediciones

> Este plan sustituye al PLAN.md original (genérico) por una versión concreta,
> anclada en hallazgos reales del dataset (ver `data/processed/data_profile.json`,
> generado por `scripts/profile_data.py`). La estructura de etapas exigida por el
> profesor se conserva íntegra; lo que cambia es que cada etapa ya trae las
> decisiones técnicas (qué variable objetivo, qué modelos, qué targets de
> clustering y forecasting) justificadas con datos, no como huecos por llenar.
>
> El formato de reporte (secciones, tono, uso de fórmulas) se basa en
> `Guía eda 1.md` (la guía EDA de referencia del profesor sobre el dataset
> Walmart Sales), extendida con las etapas nuevas que pide esta actividad
> (supervisado, no supervisado, forecasting, evaluación, discusión).

---

## 0. Qué es este dataset (hallazgos del profiling, no supuestos)

Archivo: `data/raw/2107_electrical_data.csv` (438.6 MB, gitignored — no se
sube al repo, solo se documenta cómo obtenerlo).

- **632,952 filas × 120 columnas.** Una fila por marca de tiempo cada 5
  minutos, `measured_on` de **2017-11-01 00:00:00** a **2023-11-07 23:55:00**
  (~6 años de operación continua).
- **24 inversores fotovoltaicos** (`inv_01`...`inv_24`), cada uno con 5
  variables eléctricas: `dc_current`, `dc_voltage`, `ac_current`,
  `ac_voltage`, `ac_power` → 24×5 = 120 columnas de medición.
- **No hay variables categóricas nativas ni de clima/irradiancia.** Solo
  series eléctricas + tiempo. Cualquier variable categórica del EDA (turno
  del día, estación del año, "inversor anómalo sí/no") la construimos
  nosotros — se documenta explícitamente como *feature engineering*, no
  como dato original.
- **Irregularidades reales de nombres de columna** (documentadas y
  toleradas en `src/eva02/data.py::column_map`):
  - `inv_05` no tiene columna `dc_voltage` (el sensor nunca existió;
    ese inversor queda con 4 variables en vez de 5).
  - `inv_15` tiene un typo en su columna de potencia: `ac_power_iinv`
    en lugar de `ac_power_inv`.
- **Series temporales prácticamente sin huecos:** 0 timestamps
  duplicados, 0 filas duplicadas completas, solo **6 saltos** mayores al
  intervalo modal de 5 min en 6 años (el mayor de 1h05min) — 72 filas
  “faltantes” sobre 633,024 esperadas (0.011%). Es una serie de altísima
  calidad temporal, ideal para forecasting.
- **Nulos: bajos y desiguales entre inversores.** `inv_03` no tiene ni un
  solo nulo; `inv_01`/`inv_02` tienen 0.058%; los otros 21 inversores
  tienen 0.273% (probables caídas de comunicación SCADA simultáneas).
  Ninguna columna está 100% vacía, ninguna es constante. Los nulos
  durante horas de producción (`daytime`) son solo 0.17% de esas filas.
- **`ac_power` por inversor:** media ~5.8–7.1 (kW), máximo esperado
  ~30.1 (consistente con inversores de ~30 kW nominales) en **22 de 24**
  inversores. **`inv_04` y `inv_07` tienen máximos anómalos de 103.7 y
  105.3** — muy por encima del resto de la flota → candidatos claros a
  error de sensor/unidad, no a producción real. Esto se trata
  explícitamente en la etapa de outliers (Etapa 3), no se ignora.
- **~53–59% de las lecturas de `ac_power` son exactamente 0** por
  inversor — coherente con la noche. Un umbral simple (potencia total de
  planta > 1% del máximo histórico) marca **45.5%** de las filas como
  "horario de producción", el resto como noche/crepúsculo.
- **Correlación entre inversores muy alta** (media par-a-par = 0.919,
  mínima = 0.816): todos comparten la misma señal dominante (el sol),
  pero la variación restante (8–18%) es justo lo que permite detectar
  inversores que rinden distinto al resto de la flota.
- **Z-score de producción media por inversor:** `inv_06` (-2.11),
  `inv_07` (-1.97), `inv_02` (-1.66), `inv_04` (-1.21) rinden
  sistemáticamente por debajo de la flota. Nótese que `inv_04` e
  `inv_07` son los mismos que tienen los máximos anómalos: es probable
  que su bajo promedio esté mezclado con errores de sensor puntuales, lo
  cual es en sí mismo un hallazgo interesante a discutir.
- **IQR ingenuo sobre la potencia total de planta no encuentra ningún
  outlier** (Q1 = 0 por las horas nocturnas, lo que infla el rango
  aceptado hasta cubrir prácticamente todo el rango diurno). Esto es un
  hallazgo metodológico importante: **el IQR clásico no sirve tal cual
  para datos con ciclo día/noche** — hay que condicionar el análisis de
  outliers a "horario de producción" o comparar cada punto contra su
  franja horaria/estación esperada, no contra la serie completa. Se
  explica así en el reporte (Etapa 2 y 3), en vez de aplicar la receta
  genérica sin pensarla.

**Oportunidades de análisis que esto habilita** (y que fundamentan las
decisiones de la Etapa 4):

1. Estimar la potencia esperada de la planta a partir de variables de
   tiempo/eléctricas → **regresión**.
2. Detectar lecturas anómalas o inversores con falla → **clasificación**.
3. Agrupar los 24 inversores por perfil de desempeño → **clustering**.
4. Pronosticar la energía futura de la planta → **forecasting** (la
   serie es perfecta para esto: 6 años, 5 min de resolución, casi sin
   huecos).

---

## 1. Arquitectura del repositorio

```
Mineria/
├── data/
│   ├── raw/2107_electrical_data.csv     (gitignored — dato del profesor)
│   └── processed/                        (gitignored — cache parquet + profiling)
├── notebooks/
│   └── EVA02_diagnostico_analisis_predictivo.ipynb   (entregable principal)
├── reports/
│   ├── EVA02_Reporte.pdf                 (entregable — generado desde reports/report.md)
│   ├── report.md                         (fuente del reporte, formato "plantilla")
│   └── figures/                          (figuras exportadas del notebook, reusadas en el PDF)
├── src/eva02/
│   ├── data.py        (carga + parsing de columnas, ya implementado y probado)
│   ├── features.py     (features de tiempo/solares, features de flota/residuo)
│   ├── viz.py           (paleta y helpers de gráficos consistentes)
│   └── models.py        (entrenar/evaluar: wrappers delgados sobre sklearn)
├── scripts/
│   └── profile_data.py  (perfilado inicial, ya ejecutado — no forma parte del entregable)
├── requirements.txt
├── .gitignore
├── README.md
└── PLAN.md
```

Principio: el notebook **cuenta la historia** (EDA con interpretación,
decisiones justificadas, resultados discutidos); la lógica que se repetiría
entre celdas (parsing de columnas, construcción de features, entrenamiento/
evaluación de modelos) vive en `src/eva02` e importa desde ahí. Esto es lo
que pide "buena arquitectura" sin volver el notebook una caja negra: cada
función de `src/eva02` es corta, nombrada por lo que hace, y se usa
directamente en el notebook con una celda que muestra la llamada.

El repo es independiente del repo de nivel superior en `C:\Users\bruno`
(se inicializó `git init` dentro de `Mineria/`, no se toca el repo externo).
El CSV crudo **no se sube** al repositorio (438 MB, y no nos pertenece
redistribuir el dato del profesor); el README explica cómo obtenerlo y
dónde colocarlo para que el notebook corra de cero.

---

## 2. Librerías

`requirements.txt` ya instalado en `.venv/`: pandas, numpy, matplotlib,
seaborn, scikit-learn, scipy, statsmodels, xgboost, lightgbm, plotly,
pyarrow, jupyterlab. Se añadirá `xhtml2pdf` (pura Python, sin dependencias
de sistema) cuando se genere el PDF del reporte, ya que no hay `pandoc` ni
LaTeX instalados en esta máquina.

---

## ETAPA 1 — Comprensión del problema

Respondidas con datos reales (sección 0): 632,952 registros, 120
variables (24 inversores × 5 métricas eléctricas + tiempo), todas
numéricas salvo `measured_on` (datetime). Sí existe variable temporal
(`measured_on`, 5 min de resolución, 6 años). Sí existen múltiples
dispositivos (24 inversores de una misma planta fotovoltaica). Oportunidades:
regresión (estimación de potencia esperada), clasificación (detección de
anomalías/fallas), clustering (perfiles de desempeño por inversor) y
forecasting (energía futura de la planta).

---

## ETAPA 2 — Exploración de Datos (EDA)

Todo lo pedido por el profesor (`info()`, `describe()`, nulos con heatmap,
duplicados, histogramas + KDE, boxplots, IQR, correlación + heatmap,
scatterplots/pairplot, variables categóricas, análisis temporal) se hace
en el notebook, pero con foco en preguntas específicas del dataset:

- **Univariado:** distribución de `ac_power`/`ac_current`/`dc_voltage`
  por inversor (fuertemente bimodal: pico en 0 por la noche + cola
  continua durante el día — se interpreta explícitamente, no se trata
  como "no normal" sin más).
- **Nulos:** heatmap por columna/inversor, apoyado en los porcentajes ya
  calculados (0%, 0.058%, 0.273%).
- **Outliers:** IQR condicionado a horario de producción (no sobre la
  serie completa — ver hallazgo de la sección 0), boxplots por inversor
  de `ac_power` en horario diurno, y una revisión puntual de los máximos
  anómalos de `inv_04`/`inv_07`.
- **Correlación:** heatmap de 24×24 entre inversores (ya sabemos
  media=0.919), y correlación entre las 5 métricas de un mismo inversor
  (relación físicamente esperada `ac_power ≈ ac_current × ac_voltage` —
  sirve para validar consistencia interna del sensor).
- **Categóricas construidas:** franja horaria (madrugada/día/tarde/
  noche), estación del año (por hemisferio/fecha), bandera de anomalía —
  frecuencias y gráficos de barra.
- **Temporal:** perfil diario promedio (curva típica de producción solar),
  tendencia anual (¿hay degradación año a año, típica de paneles
  fotovoltaicos, ~0.5–1%/año?), estacionalidad (verano vs invierno).

---

## ETAPA 3 — Preparación de datos

- **Duplicados:** 0 encontrados — se documenta la verificación, no hay
  nada que eliminar.
- **Nulos:** dado que son <0.3% por columna y concentrados en pocas
  filas simultáneas (caída de comunicación), se interpolan linealmente
  en el tiempo para la serie usada en forecasting (continuidad temporal),
  y se eliminan las filas con nulo remanente para el modelado tabular
  (supervisado/no supervisado), justificando la pérdida despreciable de
  datos (<0.3%).
- **Outliers:** los máximos anómalos de `inv_04`/`inv_07` (>100 cuando el
  resto de la flota topa en ~30) se tratan como error de sensor y se
  **capan** (clip) al percentil 99.9 de la flota — se documenta la
  decisión y su efecto antes/después. El resto de "outliers" (picos de
  producción en días muy despejados) **se mantienen**: son producción
  real, no error.
- **Escalamiento:** `StandardScaler` para K-Means/PCA (sensible a escala);
  los modelos de árbol (Decision Tree/Random Forest/Gradient Boosting)
  no lo requieren, se documenta por qué.
- **Codificación:** One-Hot para las categóricas construidas (franja
  horaria, estación) donde se usen como *feature* de un modelo.
- **Selección de variables:** para el modelo de "potencia esperada" no
  se usan las variables `ac_current`/`ac_voltage` del mismo inversor que
  se predice (fuga trivial, `power = V × I`); se usan variables de
  calendario y agregados de la flota. Se justifica cada exclusión.
- **División:** para supervisado tabular, `train_test_split` aleatorio
  con `random_state=42`. Para forecasting, **split temporal** (los
  últimos ~12 meses como test, nunca aleatorio — evita fuga de futuro a
  pasado).

---

## ETAPA 4 — Desarrollo del análisis

### A. Aprendizaje supervisado

**Regresión — variable objetivo: potencia AC total de la planta
(`plant_ac_power`, suma de los 24 inversores por timestamp).**
Justificación: es la variable con mayor valor operativo (rendimiento
global de la planta), evita la fuga trivial de predecir la potencia de
un inversor a partir de su propio voltaje/corriente, y es agregable a
cualquier horizonte (5 min, diario, mensual) para conectar con la etapa
de forecasting.
Features: hora del día y día del año (con codificación seno/coseno, sin
asumir estacionalidad lineal), promedio de `dc_current`/`dc_voltage` de
la flota, franja horaria, estación.
Modelos: Regresión Lineal, Árbol de Decisión, Random Forest, Gradient
Boosting. Métricas: MAE, RMSE, R². Se compara tabla final y se
interpreta importancia de variables (Random Forest / Gradient Boosting).

**Clasificación — variable objetivo: `es_anomalo` (0/1) por lectura
inversor-timestamp**, construida en la etapa de EDA/preparación como
`|ac_power_inversor − mediana_flota_mismo_timestamp| > k × MAD_flota`
(umbral robusto, no sensible a la asimetría día/noche). Esto formaliza
como *target* supervisado el mismo hallazgo cualitativo de la sección 0
(inversores `inv_06`/`inv_07`/`inv_02`/`inv_04` rinden distinto a la
flota), y tiene valor práctico directo: un clasificador de este tipo
podría correr en tiempo real sin necesitar recalcular la mediana de
toda la flota en cada instante. Modelos: Logistic Regression, Decision
Tree, Random Forest, SVM. Métricas: Accuracy, Precision, Recall,
F1-score, matriz de confusión (con atención al desbalance de clases,
esperable: pocas lecturas serán anómalas).

### B. Aprendizaje no supervisado

**Clustering de los 24 inversores** (no de las filas crudas) según un
perfil de desempeño agregado: energía diaria promedio relativa a la
flota, factor de capacidad, variabilidad (std/mean), correlación con la
señal de planta, % de nulos, % de lecturas fuera de rango. Esto da una
tabla de 24 filas × features de perfil — tamaño perfecto para K-Means +
codo + silhouette, y con interpretación operativa directa: agrupar
inversores en "alto rendimiento / rendimiento normal / bajo rendimiento",
útil para priorizar mantenimiento. Se aplica PCA a 2 componentes para
visualizar los clusters.
*(Extensión opcional si el tiempo lo permite: clustering de días por
forma del perfil de producción, para distinguir días despejados de
días nublados/variables sin usar datos de clima — se deja anotado como
trabajo futuro si no se incluye en el entregable final.)*

### C. Forecasting (series de tiempo)

**Variable objetivo: energía diaria total de la planta** (`plant_ac_power`
resampleado a suma diaria). Justificación: a resolución de 5 min (632,952
puntos) un ARIMA/SARIMA clásico es computacionalmente y estadísticamente
inadecuado (estacionalidad diaria trivial y dominante); a resolución
diaria (~2,193 puntos sobre 6 años) se puede estudiar tendencia
(¿degradación de paneles?) y estacionalidad anual real (verano/invierno),
que es la pregunta operativamente interesante.
Proceso: descomposición STL (tendencia/estacionalidad/residuo), split
temporal (últimos ~12 meses de test), modelo Holt-Winters (estacionalidad
anual) y SARIMA como comparación, forecast a ~90 días, evaluación con
MAE/RMSE/MAPE contra el test set real.

---

## ETAPA 5 — Evaluación

Tabla comparativa por cada bloque (regresión, clasificación, clustering,
forecasting) con sus métricas correspondientes. Se responde
explícitamente: mejor modelo por bloque, variables más importantes
(de los modelos de árbol), limitaciones (ej. no hay variables de clima/
irradiancia, así que el modelo de regresión solo puede aproximar la
potencia esperada por calendario + estado eléctrico de la flota, no por
condición climática real), y qué tan confiables son las predicciones
(intervalo de error típico vs. escala de la variable).

---

## ETAPA 6 — Discusión

Interpretación de: el hallazgo metodológico del IQR ingenuo vs.
condicionado a horario; los inversores sistemáticamente por debajo de la
flota y su posible causa (sensor vs. desempeño real); la utilidad de un
modelo de potencia esperada para detectar degradación o suciedad de
paneles; cómo el clustering de inversores apoyaría decisiones de
mantenimiento; qué tan lejos se puede pronosticar la energía de la planta
con confianza razonable.

---

## ETAPA 7 — Conclusiones

Qué aporta el proyecto (un pipeline reproducible de diagnóstico +
predicción para una planta solar real, sin depender de datos externos de
clima), limitaciones (ausencia de variables climáticas/irradiancia,
imposibilidad de distinguir con certeza sensor-error de falla real sin
inspección física), y trabajo futuro (incorporar irradiancia si estuviera
disponible, detección de anomalías por ventana deslizante en vez de por
punto, forecasting probabilístico).

---

## Visualizaciones mínimas → dónde viven

Histogramas + KDE (Etapa 2), boxplots (Etapa 2/3), heatmap de
correlación 24×24 (Etapa 2), scatterplots (Etapa 2, ej.
`ac_current` vs `ac_power`), pairplot (subconjunto de 5–6 inversores,
24 sería ilegible), gráficos de barra (categóricas construidas, Etapa 2),
curva del codo + silhouette (Etapa 4B), visualización de clusters con PCA
(Etapa 4B), real vs. predicho (Etapa 4A regresión y 4C forecasting),
importancia de variables (Etapa 4A), gráfico de forecasting con intervalo
de test (Etapa 4C).

---

## Reporte en PDF

`reports/report.md` sigue la estructura y tono de `Guía eda 1.md`
(Introducción, Objetivos, Tipos de Variables, Fundamentos Estadísticos
con fórmulas de media/varianza/desviación estándar, Carga y Exploración,
Univariado, Bivariado, Multivariado) **extendida** con las secciones que
esta actividad exige y que la guía original no cubría: Preparación de
Datos, Aprendizaje Supervisado, Aprendizaje No Supervisado, Forecasting,
Evaluación, Discusión, Conclusiones — manteniendo la portada con datos de
la universidad/profesor/alumno. Se renderiza a PDF con `xhtml2pdf` (no
hay LaTeX/pandoc instalados en esta máquina) a partir de un HTML generado
desde el markdown, incrustando las figuras exportadas en
`reports/figures/`.

---

## Reproducibilidad y restricciones

`random_state=42` en todo split/modelo estocástico. Sin rutas absolutas
(todo vía `pathlib` relativo a la raíz del repo, ya implementado en
`src/eva02/data.py`). El CSV crudo se referencia por convención de carpeta
(`data/raw/`), documentado en el README para que cualquiera con el archivo
lo coloque ahí y el notebook corra de cero. Todo el análisis y el código
son originales para este dataset — no se reutiliza ningún notebook,
plantilla de Kaggle/bootcamp, ni trabajo de terceros; los únicos recursos
externos (si se citan fórmulas estadísticas estándar o documentación de
`statsmodels`/`scikit-learn`) se citan en el reporte, nunca como fuente
del análisis en sí.
