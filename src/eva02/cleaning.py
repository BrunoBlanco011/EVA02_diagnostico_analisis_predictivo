"""Limpieza de lecturas fisicamente imposibles.

Hallazgo (ver notebook, seccion de Preparacion de datos): existen 6 celdas
en todo el dataset (632,952 filas x 120 columnas = ~75.9 millones de
lecturas) con valores de magnitud astronomica o muy por encima de lo
fisicamente posible para un inversor de ~30 kW (ej. corriente DC de
4.56e10 A). Cada una es un evento aislado de una sola fila -- consistente
con un glitch puntual de telemetria SCADA, no con una distribucion de
cola pesada. Por eso el tratamiento correcto no es capar por percentil
(eso alteraria produccion real en dias muy soleados), sino marcar como
NaN cualquier lectura fuera de un rango fisicamente plausible por
metrica, e interpolar linealmente en el tiempo (son puntos aislados entre
vecinos normales).
"""

from __future__ import annotations

import pandas as pd

from . import data as d

PHYSICAL_BOUNDS = {
    "dc_current": (0, 100),      # A -- max real observado en la flota ~56 A
    "dc_voltage": (0, 1200),     # V -- max real observado en la flota ~925 V
    "ac_current": (0, 60),       # A -- max real observado en la flota ~37 A
    "ac_voltage": (0, 500),      # V -- max real observado en la flota ~347 V
    "ac_power": (0, 35),         # kW -- inversores de ~30 kW nominales
}


def flag_physically_impossible(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve un reporte (columna, n_filas_fuera_de_rango, timestamps)
    de todas las celdas fuera del rango fisico esperado, sin modificar df."""
    cmap = d.column_map(list(df.columns))
    rows = []
    for _, r in cmap.iterrows():
        lo, hi = PHYSICAL_BOUNDS[r["metric"]]
        mask = (df[r["column"]] < lo) | (df[r["column"]] > hi)
        n = int(mask.sum())
        if n:
            rows.append(
                {
                    "column": r["column"],
                    "inverter": r["inverter"],
                    "metric": r["metric"],
                    "n_flagged": n,
                    "timestamps": df.loc[mask, "measured_on"].dt.strftime("%Y-%m-%d %H:%M").tolist(),
                }
            )
    return pd.DataFrame(rows)


def clean_physically_impossible(df: pd.DataFrame, report: pd.DataFrame) -> pd.DataFrame:
    """Marca como NaN las celdas fuera de rango fisico y las interpola
    linealmente en el tiempo (una sola fila aislada entre vecinos validos)."""
    out = df.set_index("measured_on")
    for _, r in report.iterrows():
        lo, hi = PHYSICAL_BOUNDS[r["metric"]]
        col = r["column"]
        out.loc[(out[col] < lo) | (out[col] > hi), col] = pd.NA
        out[col] = out[col].astype("float64").interpolate(method="time").astype("float32")
    return out.reset_index()
