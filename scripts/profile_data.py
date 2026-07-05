"""
Perfilado exploratorio inicial de 2107_electrical_data.csv.

Este script NO es el EDA del notebook (ese vive en notebooks/, con
interpretacion y storytelling). Es una pasada de perfilado rapido para
entender la estructura real del dataset ANTES de escribir el plan y el
notebook, y para cachear el CSV como Parquet (mucho mas rapido de recargar
que volver a parsear 438 MB de texto cada vez).

Uso:
    .venv/Scripts/python.exe scripts/profile_data.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "2107_electrical_data.csv"
PARQUET_PATH = ROOT / "data" / "processed" / "2107_electrical_data.parquet"
REPORT_PATH = ROOT / "data" / "processed" / "data_profile.json"

N_INVERTERS = 24
METRICS = ["dc_current", "dc_voltage", "ac_current", "ac_voltage", "ac_power"]


def parse_columns(columns: list[str]) -> pd.DataFrame:
    """Map each raw column name -> (inverter, metric), tolerating the two
    naming irregularities we already spotted (inv_05 missing dc_voltage,
    inv_15's ac_power column having a typo'd 'iinv' suffix)."""
    rows = []
    for col in columns[1:]:
        parts = col.split("_")
        inv = f"{parts[0]}_{parts[1]}"  # e.g. 'inv_05'
        metric = "_".join(parts[2:4])  # e.g. 'dc_current'
        rows.append({"column": col, "inverter": inv, "metric": metric})
    return pd.DataFrame(rows)


def build_parquet_cache() -> pd.DataFrame:
    if PARQUET_PATH.exists():
        print(f"[cache] leyendo cache existente: {PARQUET_PATH}")
        return pd.read_parquet(PARQUET_PATH)

    print(f"[load] leyendo {RAW_CSV.name} ({RAW_CSV.stat().st_size / 1e6:.1f} MB)...")
    t0 = time.time()
    df = pd.read_csv(RAW_CSV, parse_dates=["measured_on"])
    print(f"[load] listo en {time.time() - t0:.1f}s -> shape={df.shape}")

    float_cols = df.columns.drop("measured_on")
    df[float_cols] = df[float_cols].astype("float32")

    PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PARQUET_PATH, index=False)
    print(f"[cache] guardado en {PARQUET_PATH} ({PARQUET_PATH.stat().st_size / 1e6:.1f} MB)")
    return df


def main() -> None:
    df = build_parquet_cache()
    col_map = parse_columns(list(df.columns))

    report: dict = {}

    # --- Estructura general -------------------------------------------------
    report["shape"] = {"rows": df.shape[0], "cols": df.shape[1]}
    report["n_inverters_detected"] = col_map["inverter"].nunique()
    report["metrics_detected"] = sorted(col_map["metric"].unique().tolist())
    report["memory_mb"] = round(df.memory_usage(deep=True).sum() / 1e6, 1)

    # --- Cobertura temporal ---------------------------------------------------
    ts = df["measured_on"].sort_values()
    diffs = ts.diff().dropna()
    freq_mode = diffs.mode().iloc[0]
    report["time_range"] = {
        "start": str(ts.iloc[0]),
        "end": str(ts.iloc[-1]),
        "n_unique_timestamps": int(ts.nunique()),
        "n_duplicated_timestamps": int(len(ts) - ts.nunique()),
        "modal_interval": str(freq_mode),
        "expected_rows_at_modal_interval": int(
            (ts.iloc[-1] - ts.iloc[0]) / freq_mode
        )
        + 1,
        "n_gaps_larger_than_modal": int((diffs > freq_mode).sum()),
        "largest_gap": str(diffs.max()),
    }

    # --- Duplicados -------------------------------------------------------
    report["duplicate_rows_full"] = int(df.duplicated().sum())

    # --- Nulos por columna e inversor --------------------------------------
    null_counts = df.isna().sum()
    null_pct = (null_counts / len(df) * 100).round(3)
    report["nulls_by_column_pct"] = null_pct[null_pct > 0].sort_values(ascending=False).to_dict()

    col_map = col_map.set_index("column")
    col_map["null_pct"] = null_pct
    inverter_null = col_map.groupby("inverter")["null_pct"].mean().round(3)
    report["nulls_by_inverter_avg_pct"] = inverter_null.sort_values(ascending=False).to_dict()

    # --- Columnas totalmente vacias / constantes ---------------------------
    all_null_cols = null_pct[null_pct == 100].index.tolist()
    report["fully_null_columns"] = all_null_cols

    numeric_cols = [c for c in df.columns if c != "measured_on"]
    nunique = df[numeric_cols].nunique()
    report["constant_columns"] = nunique[nunique <= 1].index.tolist()

    # --- Estadisticas por inversor (ac_power) ------------------------------
    ac_power_cols = col_map[col_map["metric"] == "ac_power"].index.tolist()
    ac_power = df[ac_power_cols].copy()
    ac_power.columns = [col_map.loc[c, "inverter"] for c in ac_power_cols]

    desc = ac_power.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    desc["pct_zero"] = (ac_power == 0).mean() * 100
    desc["pct_negative"] = (ac_power < 0).mean() * 100
    report["ac_power_by_inverter"] = desc.round(3).to_dict(orient="index")

    # --- Outliers IQR sobre ac_power total de planta -----------------------
    plant_power = ac_power.sum(axis=1, skipna=True)
    q1, q3 = plant_power.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    report["plant_power_outliers_iqr"] = {
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "lower_bound": float(lo),
        "upper_bound": float(hi),
        "n_below": int((plant_power < lo).sum()),
        "n_above": int((plant_power > hi).sum()),
    }

    # --- Dia/noche heuristico (planta produce si potencia total > umbral) --
    daytime_mask = plant_power > (0.01 * plant_power.max())
    report["daytime_heuristic"] = {
        "threshold_watts_equivalent": float(0.01 * plant_power.max()),
        "pct_rows_daytime": float(daytime_mask.mean() * 100),
    }

    # nulos durante el dia (si hay nulos cuando deberia haber produccion, es
    # mas probable que sea falla de sensor que apagado nocturno normal)
    null_any_row = df[numeric_cols].isna().any(axis=1)
    report["nulls_during_daytime_pct"] = float(
        (null_any_row & daytime_mask).sum() / max(daytime_mask.sum(), 1) * 100
    )

    # --- Correlacion entre inversores (ac_power) ---------------------------
    corr = ac_power.corr()
    report["ac_power_correlation_summary"] = {
        "mean_pairwise_corr": float(
            corr.values[np.triu_indices_from(corr.values, k=1)].mean()
        ),
        "min_pairwise_corr": float(
            corr.values[np.triu_indices_from(corr.values, k=1)].min()
        ),
    }

    # --- Inversores con comportamiento sistematicamente distinto -----------
    mean_output = desc["mean"]
    z = (mean_output - mean_output.mean()) / mean_output.std()
    report["inverters_low_output_zscore_lt_-1"] = z[z < -1].round(2).to_dict()

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n[done] reporte guardado en {REPORT_PATH}")
    print(json.dumps({k: v for k, v in report.items() if k not in (
        "ac_power_by_inverter", "nulls_by_column_pct"
    )}, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
