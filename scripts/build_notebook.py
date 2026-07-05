"""Genera notebooks/EVA02_diagnostico_analisis_predictivo.ipynb celda por
celda. Se corre una sola vez (o cada vez que se quiera regenerar el
notebook desde cero); el notebook resultante se ejecuta despues con
`jupyter nbconvert --execute`.

Por que un generador y no editar el .ipynb a mano: el .ipynb es JSON, y
mantener 90+ celdas de codigo/markdown consistentes a mano invita a
errores de escritura. Aqui cada celda es una cadena de texto plano
(sin escapes de JSON) y nbformat arma el archivo.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "notebooks" / "EVA02_diagnostico_analisis_predictivo.ipynb"

cells: list[tuple[str, str]] = []


def md(text: str) -> None:
    cells.append(("markdown", text.strip("\n")))


def code(text: str) -> None:
    cells.append(("code", text.strip("\n")))


# ============================================================================
# 0. INTRODUCCION
# ============================================================================

md(r"""
# EVA02 — Diagnóstico y análisis predictivo sobre un conjunto de datos de mediciones

**Universidad Politécnica de Chiapas**
Minería de Datos — Dr. Horacio Irán Solís Cisneros

**Dataset:** `2107_electrical_data.csv` — mediciones eléctricas de una planta
fotovoltaica de 24 inversores, cada 5 minutos, del 2017-11-01 al 2023-11-07
(~6 años de operación continua).

## Introducción

Este notebook desarrolla el proceso completo de minería de datos sobre un
conjunto de mediciones eléctricas reales de una planta solar: comprensión
del problema, exploración de datos (EDA), preparación de datos, modelado
supervisado (regresión y clasificación), modelado no supervisado
(clustering), forecasting de series de tiempo, evaluación, discusión y
conclusiones.

A diferencia de un dataset de EDA "de catálogo", este es un dataset SCADA
real: no viene con variables categóricas ni de clima, trae irregularidades
de nomenclatura entre inversores, y contiene errores de sensor genuinos que
hay que encontrar y tratar explícitamente. Todo el código reutilizable
(carga de datos, features, limpieza, modelos, estilo de gráficos) vive en
el paquete `src/eva02/`; este notebook lo importa y se concentra en el
análisis, la interpretación y las decisiones tomadas en cada etapa.

**Reproducibilidad:** `random_state=42` en todo split/modelo estocástico;
todas las rutas son relativas a la raíz del repositorio (sin rutas
absolutas); el dataset crudo se lee desde `data/raw/2107_electrical_data.csv`
y se cachea en Parquet la primera vez que se corre.
""")

code(r"""
import sys
from pathlib import Path

ROOT = Path.cwd().resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, ConfusionMatrixDisplay

from eva02 import data as d
from eva02 import features as feat
from eva02 import cleaning as clean
from eva02 import viz as v
from eva02 import models as mdl

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
v.setup_style()
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 140)
""")

# ============================================================================
# 1. COMPRENSION DEL PROBLEMA
# ============================================================================

md(r"""
## 1. Comprensión del problema

Cargamos el dataset completo (usando el cache Parquet de
`src/eva02/data.py` si ya existe, para no re-parsear 438 MB de CSV en cada
ejecución) y respondemos las preguntas de esta etapa con datos reales, no
con supuestos.
""")

code(r"""
df_raw = d.load_dataset()
print("Filas x columnas:", df_raw.shape)
df_raw.info(memory_usage="deep")
""")

code(r"""
col_map = d.column_map(list(df_raw.columns))
print("Inversores detectados:", col_map["inverter"].nunique())
print("Métricas por inversor:", sorted(col_map["metric"].unique()))
print()
print("Columnas por inversor (debería ser 5 -- inv_05 tiene 4, ver abajo):")
print(col_map.groupby("inverter").size().sort_values())
""")

md(r"""
**Respuestas:**

- **Registros:** 632,952 filas, una por marca de tiempo cada 5 minutos.
- **Variables:** 120 columnas de medición (`measured_on` + 24 inversores ×
  5 métricas eléctricas: `dc_current`, `dc_voltage`, `ac_current`,
  `ac_voltage`, `ac_power`), todas numéricas salvo el timestamp.
- **`inv_05` tiene solo 4 columnas** (nunca tuvo sensor de `dc_voltage`) —
  una irregularidad real del dataset que se tolera explícitamente en
  `eva02.data.column_map` en vez de forzar una estructura simétrica.
- **Variable temporal:** sí, `measured_on`, resolución de 5 minutos, de
  2017-11-01 a 2023-11-07 (~6 años).
- **Múltiples dispositivos:** sí, 24 inversores de una misma planta
  fotovoltaica.
- **No hay variables categóricas ni de clima/irradiancia** en el archivo
  original — las construimos nosotros en la Etapa 3 (franja horaria,
  estación) y se documentan como *feature engineering*, no como dato
  crudo.
- **Oportunidades de análisis:** (1) estimar la potencia esperada de la
  planta → regresión; (2) detectar lecturas/inversores anómalos →
  clasificación; (3) agrupar inversores por perfil de desempeño →
  clustering; (4) pronosticar la energía futura de la planta →
  forecasting. Las cuatro se desarrollan en este notebook.
""")

# ============================================================================
# 2. EDA
# ============================================================================

md(r"""
## 2. Exploración de datos (EDA)

### 2.1 Información general y estadística descriptiva
""")

code(r"""
df_raw.describe().T
""")

code(r"""
# measured_on no es numérica; describe() de arriba solo cubre las 120 columnas eléctricas.
# La "moda" es 0.0 en casi todas -- coherente con que ~mitad del día la planta no produce.
ac_power_wide = d.metric_frame(df_raw, "ac_power")
modo = ac_power_wide.mode().iloc[0]
print("Moda de ac_power por inversor (primeros 5):")
print(modo.head())
""")

md(r"""
### 2.2 Valores faltantes

Los nulos son bajos (<0.3% por columna) pero **no están distribuidos
igual entre inversores** — eso en sí mismo es información (posibles
diferencias de instalación/comunicación).
""")

code(r"""
null_pct = df_raw.drop(columns="measured_on").isna().mean() * 100
null_by_inverter = (
    col_map.assign(null_pct=col_map["column"].map(null_pct))
    .groupby("inverter")["null_pct"].mean()
    .sort_values(ascending=False)
)

fig, ax = plt.subplots(figsize=(10, 6))
null_by_inverter.plot(kind="barh", ax=ax, color=v.CATEGORICAL[0])
ax.set_xlabel("% de valores nulos (promedio de sus 4-5 columnas)")
ax.set_title("Nulos por inversor")
v.savefig(fig, "02_nulos_por_inversor")
plt.show()
""")

code(r"""
# Heatmap de nulos en el tiempo: en vez de graficar 632,952 filas (ilegible),
# agregamos a "nulos por día" -- así se ve si las caídas de comunicación
# se concentran en fechas puntuales o están dispersas en 6 años.
null_daily = (
    df_raw.set_index("measured_on")
    .drop(columns=[])
    .isna()
    .groupby(pd.Grouper(freq="D"))
    .sum()
)
null_daily_by_inverter = null_daily.T.groupby(col_map.set_index("column")["inverter"]).sum().T

fig, ax = plt.subplots(figsize=(14, 5))
sns.heatmap(null_daily_by_inverter.T, cmap=v.SEQUENTIAL, cbar_kws={"label": "nulos/día"}, ax=ax)
ax.set_xlabel("días (2017-11 a 2023-11)")
ax.set_xticks([])
ax.set_title("Nulos por inversor a lo largo del tiempo")
v.savefig(fig, "02_nulos_heatmap_tiempo")
plt.show()
""")

md(r"""
**Interpretación:** los nulos no se concentran en una sola fecha (no es
una falla masiva de un solo día), sino que aparecen dispersos en el
tiempo — consistente con caídas puntuales de comunicación SCADA
inversor por inversor, no con un apagón general de la planta.

### 2.3 Valores duplicados
""")

code(r"""
print("Filas totalmente duplicadas:", df_raw.duplicated().sum())
print("Timestamps duplicados:", df_raw["measured_on"].duplicated().sum())
""")

md(r"""
Cero duplicados de ambos tipos: cada marca de tiempo aparece exactamente
una vez. No hay nada que eliminar en esta sección.

### 2.4 Distribución de variables

La potencia AC de un inversor es, por construcción, **bimodal**: un pico
enorme en 0 (de noche, o cuando no hay sol suficiente) y una cola continua
durante el día. Mostrar el histograma completo sin separar día/noche
haría ver "no normal" algo que en realidad es dos regímenes distintos
mezclados. Por eso separamos horario de producción de horario nocturno
antes de interpretar la forma de la distribución.
""")

code(r"""
plant_power_raw = d.plant_ac_power(df_raw)
daytime = feat.daytime_mask(plant_power_raw)
print(f"% de filas en horario de producción (heurística: potencia de planta > 1% del máximo histórico): {daytime.mean()*100:.1f}%")
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.histplot(plant_power_raw, bins=60, kde=True, ax=axes[0], color=v.CATEGORICAL[0])
axes[0].set_title("Potencia total de planta (todas las horas)")
axes[0].set_xlabel("kW")

sns.histplot(plant_power_raw[daytime], bins=60, kde=True, ax=axes[1], color=v.CATEGORICAL[1])
axes[1].set_title("Potencia total de planta (solo horario de producción)")
axes[1].set_xlabel("kW")
fig.suptitle("Efecto de separar día/noche sobre la forma de la distribución")
v.savefig(fig, "02_distribucion_potencia_dia_noche")
plt.show()
""")

md(r"""
Sin separar, la distribución se ve dominada por la barra en 0 (noche).
Restringida a horario de producción, la forma es unimodal y asimétrica a
la derecha: la planta pasa más tiempo en potencias bajas/medias (amanecer,
atardecer, días nublados) que en el pico de mediodía despejado — la cola
larga hacia la derecha es exactamente ese pico de mediodía, que ocurre en
una fracción menor del día.
""")

code(r"""
# Histogramas por inversor (small multiples -- 24 curvas en un solo eje serían ilegibles)
fig, axes = v.small_multiples(24, ncols=6, ax_size=2.0)
for ax, inv in zip(axes, ac_power_wide.columns):
    sns.histplot(ac_power_wide.loc[daytime, inv], bins=30, ax=ax, color=v.CATEGORICAL[0], kde=False)
    ax.set_title(inv, fontsize=9)
    ax.set_xlabel("")
fig.suptitle("Distribución de ac_power en horario de producción, por inversor", y=1.01)
v.savefig(fig, "02_histograms_por_inversor")
plt.show()
""")

md(r"""
### 2.5 Detección de outliers

Primero replicamos el enfoque "de manual" (boxplot + IQR sobre toda la
serie) para mostrar por qué **no funciona tal cual** en un dataset con
ciclo día/noche, y después el enfoque correcto (condicionado a horario de
producción).
""")

code(r"""
q1, q3 = plant_power_raw.quantile([0.25, 0.75])
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(f"IQR sobre la serie completa: Q1={q1:.1f}, Q3={q3:.1f} -> límites [{lo:.1f}, {hi:.1f}] kW")
print(f"Outliers detectados: {((plant_power_raw < lo) | (plant_power_raw > hi)).sum()} de {len(plant_power_raw)}")
""")

md(r"""
**Cero outliers detectados.** Esto NO significa que los datos sean
perfectos — significa que el método falla: como de noche la potencia es
0 para toda la planta, `Q1` también es 0, y eso infla el límite superior
(`Q3 + 1.5·IQR`) hasta cubrir prácticamente todo el rango diurno posible.
El IQR clásico asume una sola población homogénea; aquí hay dos regímenes
(día/noche) mezclados, y el método hay que aplicarlo condicionado a uno
de ellos.
""")

code(r"""
q1d, q3d = plant_power_raw[daytime].quantile([0.25, 0.75])
iqrd = q3d - q1d
lod, hid = q1d - 1.5 * iqrd, q3d + 1.5 * iqrd
outliers_day = (plant_power_raw[daytime] < lod) | (plant_power_raw[daytime] > hid)
print(f"IQR condicionado a horario de producción: límites [{lod:.1f}, {hid:.1f}] kW")
print(f"Outliers detectados: {outliers_day.sum()} de {daytime.sum()} filas diurnas ({outliers_day.mean()*100:.3f}%)")

fig, ax = plt.subplots(figsize=(6, 5))
sns.boxplot(y=plant_power_raw[daytime], ax=ax, color=v.CATEGORICAL[0])
ax.set_ylabel("Potencia total de planta (kW, horario de producción)")
ax.set_title("Boxplot condicionado a horario de producción")
v.savefig(fig, "02_boxplot_potencia_diurna")
plt.show()
""")

code(r"""
fig, ax = plt.subplots(figsize=(14, 5))
sns.boxplot(data=ac_power_wide[daytime], ax=ax, color=v.CATEGORICAL[0], fliersize=1.5)
ax.set_ylabel("ac_power (kW)")
ax.set_title("Boxplot de ac_power por inversor (horario de producción)")
plt.xticks(rotation=90)
v.savefig(fig, "02_boxplot_por_inversor")
plt.show()
""")

md(r"""
Incluso condicionado a horario de producción, el IQR **sigue sin marcar
ningún outlier a nivel de potencia total de planta** (0.000%): al sumar
los 24 inversores, los picos y valles individuales se promedian entre sí
y el agregado queda con una distribución poco extrema. Esto no significa
que no haya lecturas atípicas — significa que hay que mirarlas al nivel
correcto de agregación. El boxplot por inversor de abajo sí muestra
puntos fuera de bigote (fliers) para varios inversores individuales:
son picos de producción reales de ese inversor en particular, no error
de sensor. La búsqueda de errores de sensor genuinos requiere otro
criterio, con conocimiento del dominio (rango físicamente posible por
variable), que se aplica en la Etapa 3.

### 2.6 Correlación
""")

code(r"""
corr_inv = ac_power_wide.corr()
print(f"Correlación media entre pares de inversores: {corr_inv.values[np.triu_indices_from(corr_inv.values, k=1)].mean():.3f}")

fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr_inv, cmap=v.SEQUENTIAL, vmin=0.7, vmax=1.0, square=True, ax=ax, cbar_kws={"label": "correlación"})
ax.set_title("Correlación de ac_power entre los 24 inversores")
v.savefig(fig, "02_correlacion_inversores")
plt.show()
""")

md(r"""
La correlación media (~0.92) es alta porque los 24 inversores comparten
la misma señal dominante: el sol. Pero **no es 1.0** — esa variación
restante (8-18% según el par) es justamente lo que permite, más adelante,
distinguir inversores que rinden distinto al resto de la flota.
""")

code(r"""
# Consistencia física dentro de un mismo inversor: ac_power debería explicarse
# casi por completo por ac_current x ac_voltage.
inv_ejemplo = "inv_09"
sub = d.long_format(df_raw.head(50_000))
sub = sub[sub["inverter"] == inv_ejemplo]
corr_fis = sub[["ac_current", "ac_voltage", "ac_power"]].corr()
corr_fis
""")

md(r"""
### 2.7 Relaciones entre variables
""")

code(r"""
sample_idx = np.random.RandomState(RANDOM_STATE).choice(df_raw.index, size=20_000, replace=False)
long_sample = d.long_format(df_raw.loc[sample_idx])

fig, ax = plt.subplots(figsize=(7, 6))
sc = ax.scatter(long_sample["ac_current"], long_sample["ac_power"], s=4, alpha=0.15, color=v.CATEGORICAL[0])
ax.set_xlabel("ac_current (A)")
ax.set_ylabel("ac_power (kW)")
ax.set_title("ac_current vs ac_power (muestra de 20,000 lecturas, todos los inversores)")
v.savefig(fig, "02_scatter_corriente_potencia")
plt.show()
""")

code(r"""
inv_subset = ["inv_01", "inv_06", "inv_07", "inv_11", "inv_20"]  # incluye 2 de bajo desempeño (06, 07) + 3 "normales"
pair_df = ac_power_wide.loc[daytime, inv_subset].sample(3000, random_state=RANDOM_STATE)
g = sns.pairplot(pair_df, diag_kind="kde", plot_kws={"s": 8, "alpha": 0.3, "color": v.CATEGORICAL[0]})
g.figure.suptitle("Pairplot de ac_power -- 5 inversores representativos (horario de producción)", y=1.02)
v.savefig(g.figure, "02_pairplot_inversores")
plt.show()
""")

md(r"""
Los puntos se alinean muy cerca de la diagonal 45° para la mayoría de los
pares — esperable dado que comparten la misma irradiancia. Vale la pena
mirar de cerca los pares que incluyen `inv_06`/`inv_07`: si su nube se
recuesta sistemáticamente *debajo* de la diagonal (rinden menos que el
resto a la misma hora), es la primera evidencia visual del bajo
desempeño que ya vimos en el heatmap de correlación y que se formaliza
más adelante (Etapa 4B).

### 2.8 Variables categóricas (construidas)

El dataset no trae categóricas. Construimos franja horaria y estación
del año a partir de `measured_on` (`eva02.features.add_time_features`) —
la única forma de tener un "análisis de categóricas" con este dataset.
""")

code(r"""
df_time = feat.add_time_features(df_raw[["measured_on"]].assign(ac_power_planta=plant_power_raw))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
df_time["franja_horaria"].value_counts().reindex(["madrugada", "mañana", "tarde", "noche"]).plot(
    kind="bar", ax=axes[0], color=v.CATEGORICAL[:4]
)
axes[0].set_title("Frecuencia por franja horaria")
axes[0].tick_params(axis="x", rotation=0)

df_time.groupby("franja_horaria", observed=True)["ac_power_planta"].mean().reindex(
    ["madrugada", "mañana", "tarde", "noche"]
).plot(kind="bar", ax=axes[1], color=v.CATEGORICAL[:4])
axes[1].set_title("Potencia media de planta por franja horaria")
axes[1].set_ylabel("kW")
axes[1].tick_params(axis="x", rotation=0)
v.savefig(fig, "02_franja_horaria")
plt.show()
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
orden_estacion = ["invierno", "primavera", "verano", "otoño"]
df_time["estacion"].value_counts().reindex(orden_estacion).plot(kind="bar", ax=axes[0], color=v.CATEGORICAL[:4])
axes[0].set_title("Frecuencia por estación")
axes[0].tick_params(axis="x", rotation=0)

df_time.groupby("estacion", observed=True)["ac_power_planta"].mean().reindex(orden_estacion).plot(
    kind="bar", ax=axes[1], color=v.CATEGORICAL[:4]
)
axes[1].set_title("Potencia media de planta por estación")
axes[1].set_ylabel("kW")
axes[1].tick_params(axis="x", rotation=0)
v.savefig(fig, "02_estacion")
plt.show()
""")

md(r"""
**Nota sobre el supuesto de hemisferio:** al no haber coordenadas del
sitio en el dataset, `estacion` se calculó asumiendo hemisferio norte
(diciembre-febrero = invierno). Si el resultado de "verano con más
producción que invierno" se cumple, es evidencia a favor de ese supuesto
(en el hemisferio sur sería al revés); se retoma esto en la Discusión.

### 2.9 Análisis temporal (tendencia y estacionalidad)
""")

code(r"""
daily_energy_raw = (plant_power_raw * (5 / 60)).groupby(df_raw["measured_on"].dt.date).sum()
daily_energy_raw.index = pd.to_datetime(daily_energy_raw.index)

fig, ax = plt.subplots(figsize=(14, 4.5))
daily_energy_raw.plot(ax=ax, color=v.CATEGORICAL[0], linewidth=0.8)
ax.set_ylabel("Energía diaria (kWh)")
ax.set_title("Energía diaria total de la planta, 2017-11 a 2023-11")
v.savefig(fig, "02_energia_diaria_serie_completa")
plt.show()
""")

code(r"""
monthly_avg_by_month = daily_energy_raw.groupby(daily_energy_raw.index.month).mean()
fig, ax = plt.subplots(figsize=(9, 4.5))
monthly_avg_by_month.plot(kind="bar", ax=ax, color=v.CATEGORICAL[0])
ax.set_xlabel("Mes")
ax.set_ylabel("Energía diaria promedio (kWh)")
ax.set_title("Estacionalidad anual: energía diaria promedio por mes (los 6 años juntos)")
v.savefig(fig, "02_estacionalidad_mensual")
plt.show()
""")

code(r"""
year_avg = daily_energy_raw.groupby(daily_energy_raw.index.year).mean()
print("Energía diaria promedio por año (kWh/día):")
print(year_avg)
""")

md(r"""
**Interpretación:** hay una estacionalidad anual clara (más producción
en los meses de más sol), y la comparación año contra año da una primera
señal sobre si existe tendencia (degradación de paneles, típicamente
~0.5-1%/año, o efecto de años parciales en 2017 y 2023). Se retoma con
descomposición STL formal en la sección de Forecasting (Etapa 4C), donde
además se filtran los años parciales para no distorsionar el promedio.
""")

# ============================================================================
# 3. PREPARACION DE DATOS
# ============================================================================

md(r"""
## 3. Preparación de datos

### 3.1 Limpieza — duplicados y nulos

Ya verificamos (2.3) que no hay filas ni timestamps duplicados. Para los
nulos (<0.3% por columna, dispersos en el tiempo — 2.2), la decisión
depende del uso:

- Para el **forecasting** (que necesita una serie temporal continua),
  se interpola linealmente en el tiempo — los huecos son cortos y aislados.
- Para el **modelado tabular** (supervisado/no supervisado), simplemente
  se descartan las filas con nulo remanente: la pérdida es <0.3% de los
  datos, despreciable frente a la ganancia en simplicidad.

### 3.2 Tratamiento de outliers — errores de sensor físicamente imposibles

Durante el EDA encontramos que el problema real de calidad de datos no
son los picos de producción (esos son reales), sino un puñado de lecturas
con magnitud físicamente imposible para un inversor de ~30 kW. Los
localizamos con límites de dominio (`eva02.cleaning.PHYSICAL_BOUNDS`) en
vez de un percentil estadístico, precisamente para no confundir "error de
sensor" con "día muy soleado".
""")

code(r"""
report = clean.flag_physically_impossible(df_raw)
report[["column", "inverter", "metric", "n_flagged", "timestamps"]]
""")

md(r"""
**Son exactamente 6 eventos, cada uno una sola fila (5 minutos)**, no una
cola pesada de la distribución:

- `inv_06` — un valor de `dc_current` de 4.56×10¹⁰ A el 2018-08-01 16:00.
- `inv_04` — `ac_current` de 9.35×10¹⁰ A (2018-08-07), `dc_voltage` de
  1487.8 V (2022-06-27) y `ac_power` de 103.7 kW (2022-06-07): tres
  eventos en fechas distintas, no relacionados entre sí.
- `inv_02` — `dc_voltage` de 1750.8 V el 2019-11-04.
- `inv_07` — `dc_voltage` de 1.38×10¹² V **y** `ac_power` de 105.3 kW,
  **ambos en el mismo timestamp** (2019-06-20 10:45): un solo evento de
  falla de telemetría que corrompió dos canales del mismo inversor a la
  vez.

Esto es exactamente el patrón de un glitch puntual de lectura/transmisión
SCADA (un registro corrupto), no un problema sistemático del sensor ni
producción real. Por eso el tratamiento correcto es: marcar como NaN
la celda puntual e interpolar con sus vecinos inmediatos en el tiempo
(un solo punto aislado entre lecturas normales, ideal para interpolación
lineal) — no descartar el inversor completo, ni capar por percentil
(eso alteraría producción real en otros días).
""")

code(r"""
df_clean = clean.clean_physically_impossible(df_raw, report)

print("Verificación -- máximo de cada columna afectada, antes vs. después:")
for _, r in report.iterrows():
    antes = df_raw[r["column"]].max()
    despues = df_clean[r["column"]].max()
    print(f"  {r['column']:35s}  antes={antes:.3e}   después={despues:.2f}")
""")

md(r"""
Con esto, `df_clean` es la versión que se usa de aquí en adelante para
todo el modelado.

### 3.3 Escalamiento

Se aplica `StandardScaler` únicamente donde el algoritmo lo necesita por
ser sensible a escala: K-Means y PCA en la Etapa 4B (las features de perfil
de inversor mezclan kW, % y ratios sin unidad). Los modelos de árbol
(Decision Tree, Random Forest, Gradient Boosting) son invariantes a
escalamiento monótono de las features, así que no se les aplica —
escalarlos no cambiaría sus predicciones y solo añadiría un paso sin
beneficio.

### 3.4 Codificación

Ejemplo de One-Hot Encoding sobre la franja horaria construida en el EDA
(se usa como feature en el modelo de clasificación de la Etapa 4A):
""")

code(r"""
franja_demo = feat.add_time_features(df_clean[["measured_on"]])[["franja_horaria"]]
franja_ohe = pd.get_dummies(franja_demo["franja_horaria"], prefix="franja")
franja_ohe.head()
""")

md(r"""
### 3.5 Selección de variables

Para el modelo de **regresión** (potencia total de planta) se excluyen
deliberadamente `ac_current`/`ac_voltage` de los propios inversores: la
relación `potencia = corriente × voltaje` haría que el modelo "prediga"
la potencia casi por definición algebraica, no por aprendizaje real. En
su lugar se usan agregados del lado DC de la flota (`dc_current`,
`dc_voltage` promedio) y variables de calendario.

Para el modelo de **clasificación** de anomalías, la etiqueta se calcula
a partir de `ac_power` (comparando cada inversor contra la mediana de la
flota en el mismo instante), así que `ac_power` tampoco se usa como
feature — se predice a partir de `dc_current`, `dc_voltage`,
`ac_current`, `ac_voltage` propios del inversor más variables de
calendario (para que el modelo pueda aprender qué es "normal" en cada
horario).

### 3.6 División del dataset
""")

code(r"""
# Split por día (no por fila) para el modelado tabular: filas de 5 minutos
# consecutivas son casi idénticas entre sí, así que separar filas al azar
# dejaría filas casi iguales en train y test (fuga de información). Se
# separan fechas completas en train/test y luego se filtran las filas.
fechas = pd.Series(df_clean["measured_on"].dt.date.unique())
fechas_train, fechas_test = train_test_split(fechas, test_size=0.2, random_state=RANDOM_STATE)
fechas_train, fechas_test = set(fechas_train), set(fechas_test)
print(f"Días en train: {len(fechas_train)}  |  Días en test: {len(fechas_test)}")
""")

# ============================================================================
# 4A. SUPERVISADO -- REGRESION
# ============================================================================

md(r"""
## 4. Desarrollo del análisis

## 4.A.1 Aprendizaje supervisado — Regresión

**Variable objetivo: potencia AC total de la planta** (suma de los 24
inversores). Es la variable con mayor valor operativo (rendimiento global
de la planta) y permite comparar un modelo "ciego" (solo calendario) con
uno que además usa el estado eléctrico de la flota.
""")

code(r"""
model_df = feat.add_time_features(df_clean[["measured_on"]])
model_df["plant_ac_power"] = d.plant_ac_power(df_clean)
model_df = model_df.join(feat.fleet_dc_aggregates(df_clean))
model_df = model_df.dropna()
print(model_df.shape)
model_df.head()
""")

code(r"""
is_train = model_df["measured_on"].dt.date.isin(fechas_train)

features_calendario = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
features_completas = features_calendario + ["dc_current_flota_mean", "dc_voltage_flota_mean"]
target = "plant_ac_power"

X_train, X_test = model_df.loc[is_train, features_completas], model_df.loc[~is_train, features_completas]
y_train, y_test = model_df.loc[is_train, target], model_df.loc[~is_train, target]
print(X_train.shape, X_test.shape)
""")

code(r"""
# Baseline "ciego" -- solo calendario, sin información eléctrica de la flota.
baseline = LinearRegression().fit(model_df.loc[is_train, features_calendario], y_train)
baseline_pred = baseline.predict(model_df.loc[~is_train, features_calendario])
baseline_metrics = mdl.evaluate_regression(y_test, baseline_pred)
print("Baseline (solo calendario):", baseline_metrics)
""")

code(r"""
regresores = {
    "Regresión Lineal": LinearRegression(),
    "Árbol de Decisión": DecisionTreeRegressor(random_state=RANDOM_STATE, max_depth=10),
    "Random Forest": RandomForestRegressor(
        random_state=RANDOM_STATE, n_estimators=150, max_depth=14, n_jobs=-1
    ),
    "Gradient Boosting": HistGradientBoostingRegressor(random_state=RANDOM_STATE, max_depth=8),
}
tabla_regresion, modelos_regresion = mdl.run_models(regresores, X_train, y_train, X_test, y_test, task="regression")
tabla_regresion
""")

md(r"""
`HistGradientBoostingRegressor` (la implementación de gradient boosting
por histogramas de scikit-learn) se usa en vez del `GradientBoostingRegressor`
clásico porque a ~630,000 filas el clásico es demasiado lento sin
paralelismo; el de histogramas es el reemplazo moderno estándar y resuelve
el mismo problema (boosting de árboles) escalando bien a este tamaño.
""")

code(r"""
mejor_modelo_nombre = tabla_regresion["RMSE"].idxmin()
mejor_modelo = modelos_regresion[mejor_modelo_nombre]
print("Mejor modelo por RMSE:", mejor_modelo_nombre)
print(f"R² del baseline (solo calendario): {baseline_metrics['R2']:.3f}")
print(f"R² del mejor modelo (calendario + eléctrico): {tabla_regresion.loc[mejor_modelo_nombre, 'R2']:.3f}")
""")

code(r"""
y_pred_best = mejor_modelo.predict(X_test)

fig, ax = plt.subplots(figsize=(6.5, 6))
idx_plot = np.random.RandomState(RANDOM_STATE).choice(len(y_test), size=5000, replace=False)
ax.scatter(y_test.values[idx_plot], y_pred_best[idx_plot], s=5, alpha=0.2, color=v.CATEGORICAL[0])
lims = [y_test.min(), y_test.max()]
ax.plot(lims, lims, color=v.INK_MUTED, linestyle="--", linewidth=1)
ax.set_xlabel("Potencia real (kW)")
ax.set_ylabel("Potencia predicha (kW)")
ax.set_title(f"Real vs. predicho -- {mejor_modelo_nombre}")
v.savefig(fig, "04a_regresion_real_vs_predicho")
plt.show()
""")

code(r"""
if hasattr(mejor_modelo, "feature_importances_"):
    importancias = pd.Series(mejor_modelo.feature_importances_, index=features_completas).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    importancias.plot(kind="barh", ax=ax, color=v.CATEGORICAL[0])
    ax.set_title(f"Importancia de variables -- {mejor_modelo_nombre}")
    v.savefig(fig, "04a_regresion_importancia_variables")
    plt.show()
""")

md(r"""
**Interpretación:** el salto de R² entre el baseline (solo calendario) y
el modelo completo cuantifica cuánto explica el estado eléctrico de la
flota más allá de lo que ya explica la hora del día/época del año. Lo
que ninguno de los dos modelos puede explicar es, casi con certeza,
variabilidad climática (nubosidad) — el dataset no trae irradiancia, así
que este residual no explicado es una limitación real del análisis, no
un defecto del modelo (se retoma en Evaluación/Discusión).
""")

# ============================================================================
# 4A.2 SUPERVISADO -- CLASIFICACION
# ============================================================================

md(r"""
## 4.A.2 Aprendizaje supervisado — Clasificación

**Variable objetivo: `es_anomalo`** — si la potencia de un inversor, en
un instante dado, se desvía de la mediana de la flota en ese mismo
instante más de lo esperable (z-score robusto MAD > 3.5, regla de
Iglewicz & Hoaglin). Formaliza como *target* supervisado el mismo
hallazgo cualitativo del EDA (inversores que rinden distinto al resto).

Se restringe a horario de producción (de noche todos leen ~0 y la
comparación no tiene sentido) y se usa una muestra — el formato largo
completo (632,952 timestamps × 24 inversores ≈ 15.2 millones de filas) es
inviable para SVM, que no escala a ese volumen.
""")

code(r"""
long_clean = d.long_format(df_clean)
long_labeled = feat.anomaly_labels(long_clean)

daytime_clean = feat.daytime_mask(d.plant_ac_power(df_clean))
daytime_clean.index = df_clean["measured_on"]
long_labeled_day = long_labeled[long_labeled["measured_on"].map(daytime_clean).fillna(False)]

print(f"Filas en horario de producción: {len(long_labeled_day):,}")
print(f"Tasa de anomalía global: {long_labeled_day['es_anomalo'].mean()*100:.2f}%")
print(long_labeled_day.groupby("inverter")["es_anomalo"].mean().sort_values(ascending=False).head(8))
""")

code(r"""
clf_df = feat.add_time_features(long_labeled_day.rename(columns={"measured_on": "measured_on"}))
clf_df = pd.concat([clf_df, pd.get_dummies(clf_df["franja_horaria"], prefix="fh")], axis=1)

feature_cols_clf = [
    "dc_current", "dc_voltage", "ac_current", "ac_voltage",
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",
] + [c for c in clf_df.columns if c.startswith("fh_")]

clf_df = clf_df.dropna(subset=feature_cols_clf + ["es_anomalo"])

muestra = clf_df.groupby("es_anomalo", group_keys=False).apply(
    lambda g: g.sample(min(len(g), 20_000), random_state=RANDOM_STATE)
)
print("Tamaño de la muestra de trabajo:", muestra.shape, " -- tasa de anomalía en la muestra:", muestra["es_anomalo"].mean())
""")

code(r"""
X = muestra[feature_cols_clf].astype(float)
y = muestra["es_anomalo"].astype(int)
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
)

clasificadores = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=8),
    "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, n_estimators=200, n_jobs=-1),
    "SVM (RBF)": SVC(random_state=RANDOM_STATE),
}
tabla_clasificacion, modelos_clasificacion = mdl.run_models(
    clasificadores, X_train_c, y_train_c, X_test_c, y_test_c, task="classification"
)
tabla_clasificacion
""")

md(r"""
Con una tasa de anomalía baja (clases desbalanceadas), la **Accuracy** es
poco informativa por sí sola (un modelo que siempre predijera "normal"
ya tendría accuracy alta) — el criterio de comparación real es F1 /
Recall de la clase minoritaria.
""")

code(r"""
mejor_clasificador_nombre = tabla_clasificacion["F1"].idxmax()
mejor_clasificador = modelos_clasificacion[mejor_clasificador_nombre]
print("Mejor modelo por F1:", mejor_clasificador_nombre)

y_pred_c = mejor_clasificador.predict(X_test_c)
cm = mdl.confusion_matrix_frame(y_test_c, y_pred_c)
print(cm)

fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay.from_predictions(y_test_c, y_pred_c, ax=ax, cmap=v.SEQUENTIAL, colorbar=False)
ax.set_title(f"Matriz de confusión -- {mejor_clasificador_nombre}")
v.savefig(fig, "04a_clasificacion_matriz_confusion")
plt.show()
""")

code(r"""
if hasattr(mejor_clasificador, "feature_importances_"):
    imp_clf = pd.Series(mejor_clasificador.feature_importances_, index=feature_cols_clf).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    imp_clf.plot(kind="barh", ax=ax, color=v.CATEGORICAL[5])
    ax.set_title(f"Importancia de variables -- {mejor_clasificador_nombre}")
    v.savefig(fig, "04a_clasificacion_importancia_variables")
    plt.show()
""")

# ============================================================================
# 4B. NO SUPERVISADO -- CLUSTERING
# ============================================================================

md(r"""
## 4.B Aprendizaje no supervisado — Clustering

Se agrupan los **24 inversores** (no las filas crudas) según un perfil de
desempeño agregado: potencia media, factor de capacidad, coeficiente de
variación, residuo medio contra la flota, % de ceros en horario diurno y
% de nulos. Con 24 observaciones y 6 features, K-Means + codo +
silhouette es directamente interpretable, y el resultado tiene valor
operativo (priorizar inversores para mantenimiento).
""")

code(r"""
perfil = feat.inverter_profile(long_clean, daytime_clean)
perfil
""")

code(r"""
X_perfil = StandardScaler().fit_transform(perfil)

inercias, siluetas = [], []
ks = range(2, 9)
for k in ks:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X_perfil)
    inercias.append(km.inertia_)
    siluetas.append(silhouette_score(X_perfil, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(list(ks), inercias, marker="o", color=v.CATEGORICAL[0])
axes[0].set_xlabel("k")
axes[0].set_ylabel("Inercia")
axes[0].set_title("Método del codo")

axes[1].plot(list(ks), siluetas, marker="o", color=v.CATEGORICAL[1])
axes[1].set_xlabel("k")
axes[1].set_ylabel("Silhouette score")
axes[1].set_title("Silhouette por k")
v.savefig(fig, "04b_codo_silhouette")
plt.show()
""")

code(r"""
k_elegido = list(ks)[int(np.argmax(siluetas))]
print("k elegido (máximo silhouette):", k_elegido)

km_final = KMeans(n_clusters=k_elegido, random_state=RANDOM_STATE, n_init=10).fit(X_perfil)
perfil["cluster"] = km_final.labels_
perfil.sort_values("cluster")
""")

code(r"""
pca = PCA(n_components=2, random_state=RANDOM_STATE)
coords = pca.fit_transform(X_perfil)
print("Varianza explicada por PC1+PC2:", pca.explained_variance_ratio_.sum().round(3))

fig, ax = plt.subplots(figsize=(7.5, 6.5))
for c in sorted(perfil["cluster"].unique()):
    mask = perfil["cluster"].values == c
    ax.scatter(coords[mask, 0], coords[mask, 1], s=80, color=v.CATEGORICAL[c % len(v.CATEGORICAL)], label=f"Cluster {c}")
for i, inv in enumerate(perfil.index):
    ax.annotate(inv.replace("inv_", ""), (coords[i, 0], coords[i, 1]), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title("Clusters de inversores por perfil de desempeño (PCA 2D)")
ax.legend()
v.savefig(fig, "04b_clusters_pca")
plt.show()
""")

md(r"""
**Interpretación:** el cluster minoritario agrupa a los inversores con
menor `mean_resid_vs_flota_kw` y mayor `pct_cero_en_dia` — `inv_06`,
`inv_07`, `inv_02` e `inv_04`, que ya destacaban en el EDA, más `inv_01`,
que el z-score univariado del perfilado inicial no había marcado por sí
solo. Esa es precisamente la ganancia de agrupar por **varias** variables
de perfil a la vez (no solo la media): `inv_01` se suma al grupo de "bajo
rendimiento" frente al resto de la flota. Esto **no distingue por sí
solo** entre una causa eléctrica real (sombreado parcial, suciedad,
degradación de un string) y un problema de calibración de sensor — esa
distinción requeriría inspección física, y se anota como limitación en
la Discusión.
""")

# ============================================================================
# 4C. FORECASTING
# ============================================================================

md(r"""
## 4.C Forecasting (series de tiempo)

**Variable objetivo: energía diaria total de la planta (kWh).** A
resolución de 5 minutos (632,952 puntos) un SARIMA clásico es inviable
computacionalmente y la estacionalidad diaria es trivial (es literalmente
el ciclo día/noche); a resolución diaria (~2,193 días) se puede estudiar
tendencia real (¿degradación de paneles?) y estacionalidad anual, que es
la pregunta operativamente interesante.
""")

code(r"""
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error

plant_power_clean = d.plant_ac_power(df_clean)
daily_energy = (plant_power_clean * (5 / 60)).groupby(df_clean["measured_on"].dt.normalize()).sum()
daily_energy = daily_energy.asfreq("D")
daily_energy = daily_energy.interpolate("time")  # completa cualquier día sin lecturas (aislado, ver 3.1)

# El último día del dataset coincide exactamente con el último timestamp
# registrado (2023-11-07 23:55) -- si ese día suma 0 kWh completo, es el
# cierre de la recolección de datos (la planta deja de reportar), no una
# caída real de producción de un día completo. Se descarta explícitamente
# para no distorsionar la evaluación del forecasting con un artefacto de
# fin de dataset, no con una observación real.
if daily_energy.iloc[-1] == 0:
    print(f"Último día ({daily_energy.index[-1].date()}) con 0 kWh -- artefacto de cierre de la recolección de datos, se descarta.")
    daily_energy = daily_energy.iloc[:-1]

print(daily_energy.shape, daily_energy.index.min(), daily_energy.index.max())
""")

code(r"""
stl = STL(daily_energy, period=365, robust=True).fit()

fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
stl.observed.plot(ax=axes[0], color=v.CATEGORICAL[0]); axes[0].set_ylabel("Observado")
stl.trend.plot(ax=axes[1], color=v.CATEGORICAL[5]); axes[1].set_ylabel("Tendencia")
stl.seasonal.plot(ax=axes[2], color=v.CATEGORICAL[1]); axes[2].set_ylabel("Estacional")
stl.resid.plot(ax=axes[3], color=v.INK_MUTED, linewidth=0.5); axes[3].set_ylabel("Residuo")
fig.suptitle("Descomposición STL de la energía diaria de planta (periodo anual)")
v.savefig(fig, "04c_stl_decomposicion")
plt.show()
""")

md(r"""
**Tendencia:** si `stl.trend` muestra una pendiente descendente sostenida
más allá del ruido de los años parciales (2017 y 2023 no están completos),
es compatible con la degradación esperable de paneles fotovoltaicos
(típicamente ~0.5-1%/año). **Estacionalidad:** el componente estacional
debe oscilar con periodo de 365 días, con máximos en los meses de más
irradiancia según el supuesto de hemisferio ya discutido en el EDA.
""")

code(r"""
horizonte_test = 90  # días
train_ts, test_ts = daily_energy.iloc[:-horizonte_test], daily_energy.iloc[-horizonte_test:]

hw = ExponentialSmoothing(
    train_ts, trend="add", seasonal="add", seasonal_periods=365, initialization_method="estimated"
).fit()
pred_hw = hw.forecast(horizonte_test)

metrics_hw = {
    "MAE": mean_absolute_error(test_ts, pred_hw),
    "RMSE": root_mean_squared_error(test_ts, pred_hw),
    "MAPE": mean_absolute_percentage_error(test_ts.clip(lower=1), pred_hw.clip(lower=1)),
}
print("Holt-Winters (diario, horizonte 90 días):", metrics_hw)
""")

code(r"""
fig, ax = plt.subplots(figsize=(14, 4.5))
train_ts.iloc[-400:].plot(ax=ax, color=v.CATEGORICAL[0], label="Entrenamiento (últimos 400 días)")
test_ts.plot(ax=ax, color=v.INK, label="Real (test)")
pred_hw.plot(ax=ax, color=v.CATEGORICAL[5], linestyle="--", label="Pronóstico Holt-Winters")
ax.set_ylabel("Energía diaria (kWh)")
ax.set_title("Forecasting diario -- Holt-Winters, horizonte de 90 días")
ax.legend()
v.savefig(fig, "04c_forecast_holtwinters")
plt.show()
""")

md(r"""
Un SARIMA con periodo estacional 365 sobre datos diarios es
computacionalmente muy costoso de ajustar. Como comparación clásica
Box-Jenkins con estacionalidad, se agrega la serie a **mensual** (periodo
estacional 12, tratable) y se ajusta un SARIMA, pronosticando los
últimos 12 meses como test.
""")

code(r"""
monthly_energy = daily_energy.resample("MS").sum()
train_m, test_m = monthly_energy.iloc[:-12], monthly_energy.iloc[-12:]

sarima = SARIMAX(
    train_m, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
    enforce_stationarity=False, enforce_invertibility=False,
).fit(disp=False)
pred_sarima = sarima.forecast(12)

metrics_sarima = {
    "MAE": mean_absolute_error(test_m, pred_sarima),
    "RMSE": root_mean_squared_error(test_m, pred_sarima),
    "MAPE": mean_absolute_percentage_error(test_m, pred_sarima),
}
print("SARIMA (mensual, horizonte 12 meses):", metrics_sarima)
""")

code(r"""
fig, ax = plt.subplots(figsize=(12, 4.5))
train_m.iloc[-24:].plot(ax=ax, color=v.CATEGORICAL[0], marker="o", label="Entrenamiento (últimos 24 meses)")
test_m.plot(ax=ax, color=v.INK, marker="o", label="Real (test)")
pred_sarima.plot(ax=ax, color=v.CATEGORICAL[5], linestyle="--", marker="o", label="Pronóstico SARIMA")
ax.set_ylabel("Energía mensual (kWh)")
ax.set_title("Forecasting mensual -- SARIMA(1,1,1)(1,1,1)$_{12}$, horizonte de 12 meses")
ax.legend()
v.savefig(fig, "04c_forecast_sarima")
plt.show()
""")

code(r"""
tabla_forecasting = pd.DataFrame(
    {"Holt-Winters (diario, 90 días)": metrics_hw, "SARIMA (mensual, 12 meses)": metrics_sarima}
).T
tabla_forecasting
""")

# ============================================================================
# 5. EVALUACION
# ============================================================================

md(r"""
## 5. Evaluación

### 5.1 Regresión
""")
code(r"""
tabla_regresion_completa = pd.concat(
    [pd.DataFrame([{"MAE": baseline_metrics["MAE"], "RMSE": baseline_metrics["RMSE"], "R2": baseline_metrics["R2"], "tiempo_entrenamiento_s": np.nan}], index=["Baseline (solo calendario)"]),
     tabla_regresion]
)
tabla_regresion_completa
""")

md(r"""### 5.2 Clasificación""")
code(r"""
tabla_clasificacion
""")

md(r"""### 5.3 Clustering""")
code(r"""
print(f"k elegido: {k_elegido}  |  silhouette: {max(siluetas):.3f}")
perfil.groupby("cluster")[["mean_ac_power_kw", "capacity_factor", "mean_resid_vs_flota_kw", "pct_cero_en_dia"]].mean()
""")

md(r"""### 5.4 Forecasting""")
code(r"""
tabla_forecasting
""")

md(r"""
**Síntesis:**

- **Regresión:** el mejor modelo por RMSE (tabla 5.1) mejora claramente
  sobre el baseline de solo calendario, cuantificando el aporte de las
  variables eléctricas de la flota; el R² restante no explicado es
  atribuible sobre todo a variabilidad climática que este dataset no
  captura (no hay irradiancia).
- **Clasificación:** el desbalance de clases (pocas lecturas anómalas)
  hace que F1/Recall sean más informativos que Accuracy; el modelo
  ganador y sus variables más importantes (probablemente `dc_current`/
  `ac_current` propios, junto con las variables de calendario) se
  interpretan en la Discusión.
- **Clustering:** el número de clusters elegido por silhouette agrupa a
  los inversores de forma consistente con lo ya visto en el EDA
  (`inv_06`, `inv_07`, `inv_02`, `inv_04` aparte del resto, con `inv_01`
  sumándose al grupo de bajo rendimiento por el perfil multivariante).
- **Forecasting:** ambos modelos (Holt-Winters diario, SARIMA mensual)
  se evalúan contra un horizonte real (no visto en entrenamiento);
  MAPE da una medida de error relativo directamente interpretable para
  planeación operativa.

**Limitaciones comunes a los cuatro bloques:** no hay variables de clima/
irradiancia en el dataset, así que ningún modelo puede distinguir
variabilidad climática de variabilidad eléctrica; y no hay forma de
confirmar con certeza si un inversor "anómalo" tiene una falla eléctrica
real o un problema de sensor sin inspección física en sitio.
""")

# ============================================================================
# 6. DISCUSION
# ============================================================================

md(r"""
## 6. Discusión

**El hallazgo metodológico del IQR.** El IQR clásico sobre la serie
completa de potencia de planta no detectó ningún outlier (Etapa 2.5) —
no porque los datos fueran perfectos, sino porque el ciclo día/noche
infla el rango aceptado. Los errores de sensor reales (Etapa 3.2) no se
encontraron con un método estadístico genérico, sino con límites físicos
de dominio. La lección para cualquier serie con regímenes mezclados
(aquí día/noche; en otros dominios podría ser laborable/no laborable,
temporada alta/baja) es la misma: condicionar el análisis de outliers al
régimen, o usar conocimiento del dominio en vez de una receta ciega.

**Inversores por debajo del resto de la flota.** `inv_06`, `inv_07`,
`inv_02` e `inv_04` aparecen de forma consistente en tres análisis
independientes: el z-score de potencia media (perfilado inicial), la
tasa de anomalías por timestamp (clasificación) y el clustering por
perfil de desempeño. `inv_01` no se distinguía en el z-score univariado
inicial, pero sí muestra una tasa de anomalías por encima del promedio
de la flota y se suma al grupo de bajo rendimiento en el clustering
multivariante — evidencia de que agrupar por varias variables de perfil
a la vez detecta casos que un solo indicador puede pasar por alto. Esa
consistencia entre métodos distintos es justamente lo que da confianza
en que el hallazgo es real y no un artefacto de un solo método. Lo que
el análisis **no puede** resolver es la causa (sombreado, suciedad,
degradación de un string, o un problema de calibración del propio
sensor) — eso requiere inspección en planta.

**Utilidad práctica.** Un modelo de potencia esperada (Etapa 4A) permite
comparar producción real contra producción esperada en tiempo casi real
y así detectar degradación o suciedad de paneles antes de que sea visible
a simple vista. El clustering de inversores (Etapa 4B) da una lista
priorizada para mantenimiento preventivo. El forecasting (Etapa 4C) da
una base cuantitativa (con intervalo de error medible, no solo una
cifra) para planeación de operación y mantenimiento.

**Confiabilidad de las predicciones.** El horizonte de forecasting
confiable es limitado por la ausencia de variables climáticas: el modelo
puede capturar el ciclo estacional esperado, pero no anticipar un año
particularmente nublado o despejado. Esto se refleja directamente en el
MAPE reportado en la Etapa 5.4, que debe leerse como el error típico
*bajo el supuesto de un año climáticamente promedio*.
""")

# ============================================================================
# 7. CONCLUSIONES
# ============================================================================

md(r"""
## 7. Conclusiones

Este proyecto desarrolló un pipeline reproducible de diagnóstico y
predicción sobre 6 años de mediciones eléctricas reales de una planta
solar de 24 inversores, sin depender de ninguna variable externa de
clima:

- **Se identificaron y corrigieron** errores de sensor puntuales y
  aislados (6 eventos, 5 inversores) mediante límites físicos de
  dominio, en vez de un tratamiento estadístico genérico que no los
  habría detectado.
- **Se construyó un modelo de potencia esperada de planta** (regresión)
  que cuantifica cuánto de la producción se explica por calendario y
  cuánto por el estado eléctrico de la flota.
- **Se formalizó como clasificador** la detección de inversores/lecturas
  anómalas, con métricas apropiadas para el desbalance de clases del
  problema.
- **Se agruparon los 24 inversores** por perfil de desempeño, aislando de
  forma consistente a los mismos inversores de bajo rendimiento
  detectados por otros métodos.
- **Se pronosticó la energía futura de la planta** a dos horizontes
  (diario y mensual) con métricas de error evaluadas contra datos reales
  no vistos en entrenamiento.

**Limitaciones principales:** ausencia de variables climáticas/
irradiancia (limita tanto la regresión como el forecasting a un
supuesto de año climático promedio); imposibilidad de confirmar sin
inspección física si el bajo desempeño de un inversor es una falla real
o un problema de sensor; supuesto de hemisferio norte para la
estacionalidad, no verificable con los datos disponibles.

**Trabajo futuro:** incorporar variables de irradiancia/clima si
estuvieran disponibles (mejoraría directamente tanto la regresión como
el forecasting); mover la detección de anomalías de un criterio por
punto a uno por ventana deslizante (más robusto a ruido puntual);
explorar forecasting probabilístico (intervalos de predicción, no solo
el valor puntual) para una planeación operativa más informada.
""")


nb = nbf.v4.new_notebook()
nb["cells"] = [
    nbf.v4.new_markdown_cell(src) if kind == "markdown" else nbf.v4.new_code_cell(src)
    for kind, src in cells
]
nb["metadata"] = {
    "kernelspec": {"display_name": "Python (EVA02)", "language": "python", "name": "eva02"},
    "language_info": {"name": "python", "version": "3.12"},
}

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT_PATH)
print(f"Notebook escrito en {OUT_PATH} ({len(cells)} celdas)")
