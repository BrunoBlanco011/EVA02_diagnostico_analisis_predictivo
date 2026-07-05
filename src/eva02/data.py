"""Carga y estructuracion del dataset 2107_electrical_data.csv.

El CSV crudo esta en formato "ancho": una fila por timestamp (cada 5 min) y
una columna por cada (inversor, metrica) -- 24 inversores x 5 metricas
electricas = 120 columnas + measured_on. Los nombres de columna traen ademas
un tag numerico de SCADA (ej. 'inv_149579') pegado al nombre, y dos
irregularidades reales del dataset que hay que tolerar explicitamente:

  - inv_05 no tiene columna de dc_voltage (el sensor nunca existio).
  - inv_15 tiene un typo en su columna de ac_power ('ac_power_iinv' en vez
    de 'ac_power_inv').

Este modulo centraliza ese parsing para que el notebook no repita esta
logica en cada celda.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "2107_electrical_data.csv"
PARQUET_PATH = ROOT / "data" / "processed" / "2107_electrical_data.parquet"

METRICS = ["dc_current", "dc_voltage", "ac_current", "ac_voltage", "ac_power"]


def column_map(columns: list[str]) -> pd.DataFrame:
    """Devuelve un DataFrame [column, inverter, metric] para todas las
    columnas de mediciones (excluye 'measured_on')."""
    rows = []
    for col in columns:
        if col == "measured_on":
            continue
        parts = col.split("_")
        inverter = f"{parts[0]}_{parts[1]}"          # 'inv_05'
        metric = "_".join(parts[2:4])                 # 'dc_current'
        rows.append({"column": col, "inverter": inverter, "metric": metric})
    return pd.DataFrame(rows)


def load_dataset(use_cache: bool = True) -> pd.DataFrame:
    """Carga el dataset completo (indice temporal `measured_on`, columnas
    en float32). Usa el cache Parquet si existe -- es ~5x mas rapido que
    reparsear el CSV de 438 MB."""
    if use_cache and PARQUET_PATH.exists():
        return pd.read_parquet(PARQUET_PATH)

    df = pd.read_csv(RAW_CSV, parse_dates=["measured_on"])
    float_cols = df.columns.drop("measured_on")
    df[float_cols] = df[float_cols].astype("float32")

    PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PARQUET_PATH, index=False)
    return df


def metric_frame(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Extrae todas las columnas de una metrica (ej. 'ac_power') y renombra
    a solo el id del inversor (ej. 'inv_01'). Util para comparar los 24
    inversores lado a lado."""
    cmap = column_map(list(df.columns)).set_index("column")
    cols = cmap[cmap["metric"] == metric].index.tolist()
    out = df[cols].copy()
    out.columns = [cmap.loc[c, "inverter"] for c in cols]
    return out


def plant_ac_power(df: pd.DataFrame) -> pd.Series:
    """Potencia AC total de la planta (suma de los 24 inversores) por timestamp."""
    return metric_frame(df, "ac_power").sum(axis=1, skipna=True)


def long_format(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte a formato largo: una fila por (measured_on, inversor),
    con una columna por metrica. Util para EDA por inversor y para
    entrenar modelos que tratan cada inversor como una observacion."""
    ts = df["measured_on"]
    frames = []
    for metric in METRICS:
        wide = metric_frame(df, metric)
        wide.index = ts
        long = wide.melt(ignore_index=False, var_name="inverter", value_name=metric)
        frames.append(long.set_index("inverter", append=True)[metric])
    out = pd.concat(frames, axis=1)
    out = out.reset_index()
    return out
