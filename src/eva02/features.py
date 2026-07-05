"""Feature engineering para el proyecto EVA02.

Todas las variables "categoricas" del EDA (franja horaria, estacion) y
todas las variables usadas por los modelos supervisados/no supervisados
se construyen aqui, explicitamente, a partir de measured_on y de las
mediciones electricas -- no vienen en el CSV original.

Supuesto documentado: se asume hemisferio norte para mapear mes -> estacion
(no hay coordenadas de sitio en el dataset; es la convencion usada por la
mayoria de los datasets publicos de plantas SCADA/PVDAQ).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import data as d

RATED_KW_PER_INVERTER = 30.0  # ~30 kW nominal, consistente con el maximo observado en 22/24 inversores

SEASON_BY_MONTH = {
    12: "invierno", 1: "invierno", 2: "invierno",
    3: "primavera", 4: "primavera", 5: "primavera",
    6: "verano", 7: "verano", 8: "verano",
    9: "otoño", 10: "otoño", 11: "otoño",
}


def add_time_features(frame: pd.DataFrame, ts_col: str = "measured_on") -> pd.DataFrame:
    """Agrega features de calendario/solares a partir de una columna datetime.
    No asume estacionalidad lineal: hora y dia-del-anio se codifican en
    seno/coseno para que 23:55 quede "cerca" de 00:00 y el 31-dic quede
    "cerca" del 1-ene."""
    out = frame.copy()
    ts = out[ts_col]
    hour_frac = ts.dt.hour + ts.dt.minute / 60.0
    doy = ts.dt.dayofyear
    days_in_year = np.where(ts.dt.is_leap_year, 366, 365)

    out["hour_frac"] = hour_frac
    out["hour_sin"] = np.sin(2 * np.pi * hour_frac / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour_frac / 24)
    out["doy_sin"] = np.sin(2 * np.pi * doy / days_in_year)
    out["doy_cos"] = np.cos(2 * np.pi * doy / days_in_year)

    bucket = pd.cut(
        hour_frac,
        bins=[-0.01, 6, 12, 18, 24],
        labels=["madrugada", "mañana", "tarde", "noche"],
    )
    out["franja_horaria"] = bucket
    out["estacion"] = ts.dt.month.map(SEASON_BY_MONTH)
    return out


def daytime_mask(plant_power: pd.Series, threshold_frac: float = 0.01) -> pd.Series:
    """True si la planta esta produciendo (no es de noche), usando el mismo
    umbral relativo al maximo historico definido en el profiling inicial."""
    return plant_power > threshold_frac * plant_power.max()


def fleet_dc_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Promedio de la flota de dc_current y dc_voltage por timestamp --
    features de entrada para el modelo de potencia esperada de planta
    (deliberadamente NO se usan ac_current/ac_voltage del propio inversor
    objetivo, para evitar la fuga trivial power = V x I)."""
    dc_i = d.metric_frame(df, "dc_current").mean(axis=1, skipna=True)
    dc_v = d.metric_frame(df, "dc_voltage").mean(axis=1, skipna=True)  # inv_05 no tiene dc_voltage; mean() la ignora sola
    return pd.DataFrame({"dc_current_flota_mean": dc_i, "dc_voltage_flota_mean": dc_v})


def anomaly_labels(long_df: pd.DataFrame, threshold: float = 3.5) -> pd.DataFrame:
    """Etiqueta 'es_anomalo' por (timestamp, inversor) usando un z-score
    robusto (MAD) de ac_power contra los otros inversores en el MISMO
    instante -- el metodo de Iglewicz & Hoaglin (umbral tipico 3.5).
    Solo se evalua en horario de produccion: de noche todos los
    inversores leen ~0 y MAD=0, lo que no aporta señal de falla."""
    out = long_df.copy()
    grp = out.groupby("measured_on")["ac_power"]
    median = grp.transform("median")
    mad = grp.transform(lambda s: (s - s.median()).abs().median())
    mad_safe = mad.replace(0, np.nan)
    robust_z = 0.6745 * (out["ac_power"] - median) / mad_safe
    out["robust_z_ac_power"] = robust_z
    out["es_anomalo"] = (robust_z.abs() > threshold).fillna(False)
    return out


def inverter_profile(long_df: pd.DataFrame, daytime: pd.Series) -> pd.DataFrame:
    """Una fila por inversor con features de desempeño -- input de K-Means.
    `daytime` es una Serie booleana indexada por measured_on (mismo indice
    temporal que long_df['measured_on'])."""
    day_df = long_df[long_df["measured_on"].map(daytime).fillna(False)]

    fleet_mean_by_ts = day_df.groupby("measured_on")["ac_power"].transform("mean")
    resid = day_df["ac_power"] - fleet_mean_by_ts

    rows = []
    for inv, g in day_df.groupby("inverter"):
        r = resid.loc[g.index]
        rows.append(
            {
                "inverter": inv,
                "mean_ac_power_kw": g["ac_power"].mean(),
                "capacity_factor": g["ac_power"].mean() / RATED_KW_PER_INVERTER,
                "cv_ac_power": g["ac_power"].std() / g["ac_power"].mean() if g["ac_power"].mean() else np.nan,
                "mean_resid_vs_flota_kw": r.mean(),
                "pct_cero_en_dia": float((g["ac_power"] == 0).mean() * 100),
                "pct_nulo": float(g["ac_power"].isna().mean() * 100),
            }
        )
    return pd.DataFrame(rows).set_index("inverter")
