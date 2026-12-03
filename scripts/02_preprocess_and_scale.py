"""Paso 2 (procedimental): Agregación horaria -> diaria y cálculo de scaler_stats.json sin fuga.

Objetivo de este script:
1. Construir la tabla de 12 atributos estáticos (X_stat) para las 100 cuencas del Bloque 1.
2. Agregar las 100 series horarias de CAMELS-DE-1h a paso diario (2001-01-01 a 2018-12-31)
   y guardarlas en `data/processed/daily/<gauge_id>.csv`.
3. Calcular sobre el periodo TRAIN (2001-01-01 a 2010-12-31) únicamente:
   - Media y desviación estándar globales de X_dyn (4 variables dinámicas).
   - Media y desviación estándar globales de X_stat (12 atributos estáticos).
   - Desviación estándar del caudal observado por cuenca s_b (para la pérdida NSE*).
4. Guardar todos los estadísticos congelados en `data/processed/scaler_stats.json`.

Una vez probado y entendido, refactorizaremos esta lógica en `src/hourly_hydrology/data/scaler.py`.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuración de rutas, fechas y columnas (según EXPERIMENTS.md)
# ---------------------------------------------------------------------------
RAW_DIR = Path("data/raw/CAMELS-DE-1h")
TS_DIR = RAW_DIR / "timeseries"
PROCESSED_DIR = Path("data/processed")
DAILY_DIR = PROCESSED_DIR / "daily"
DAILY_DIR.mkdir(parents=True, exist_ok=True)

DATE_START = "2001-01-01"
TRAIN_END = "2010-12-31"
TEST_END = "2018-12-31"

TARGET_COL = "discharge_spec_obs"

DYN_COLS = [
    "precipitation_mean_gapfilled",
    "air_temperature_mean",
    "global_radiation_mean",
    "relative_humidity_mean",
]

STATIC_COLS = [
    "area",
    "elev_mean",
    "p_mean",
    "p_seasonality",
    "frac_snow",
    "high_prec_freq",
    "sand_0_30cm_mean",
    "silt_0_30cm_mean",
    "clay_0_30cm_mean",
    "bulk_density_0_30cm_mean",
    "forests_and_seminatural_areas_perc",
    "artificial_surfaces_perc",
]


def main() -> None:
    # =======================================================================
    # PASO 1: Tabla de atributos estáticos para las 100 cuencas del Bloque 1
    # =======================================================================
    # TODO 1:
    # - Lee `PROCESSED_DIR / "basins_daily_100.csv"` para obtener la lista de 100 `gauge_id`.
    # - Lee `topographic`, `climatic`, `soil` y `landcover` de `RAW_DIR` y únelos por `gauge_id`.
    # - Quédate solo con `["gauge_id"] + STATIC_COLS`, comprueba que no haya NaNs
    #   (`assert not df_static[STATIC_COLS].isna().any().any()`), y guárdalo en
    #   `PROCESSED_DIR / "static_attributes_100.csv"` (`index=False`).
    gauge_ids = pd.read_csv(PROCESSED_DIR / "basins_daily_100.csv")["gauge_id"]
    attributes = ["topographic", "climatic", "soil", "landcover"]
    attr_dfs = [
        pd.read_csv(
            RAW_DIR / f"CAMELS_DE_1h_{attr}_attributes.csv", index_col="gauge_id"
        )
        for attr in attributes
    ]

    df_static = pd.concat(attr_dfs, axis=1).loc[gauge_ids].reset_index()
    df_static = df_static[["gauge_id"] + STATIC_COLS]
    assert not df_static[STATIC_COLS].isna().any().any()

    df_static.to_csv(PROCESSED_DIR / "static_attributes_100.csv", index=False)

    # =======================================================================
    # PASO 2: Agregar las 100 series horarias a paso diario (2001-2018)
    # =======================================================================
    # Pistas:
    # - Recorre cada `gid` de las 100 cuencas y lee:
    #     TS_DIR / f"CAMELS_DE_1h_hydromet_timeseries_{gid}.csv"
    #   usando `usecols=["date", TARGET_COL] + DYN_COLS`, `parse_dates=["date"]`, `index_col="date"`.
    # - Recorta al periodo de estudio: `.loc[DATE_START:TEST_END]`.
    # - Agrega a diario con `.resample("D").agg({...})`:
    #     * TARGET_COL y "precipitation_mean_gapfilled": suma con `min_count=24`
    #       (pista: `lambda s: s.sum(min_count=24)` para no convertir días incompletos en 0).
    #     * Resto de DYN_COLS: `"mean"`.
    # - Guarda cada serie diaria en `DAILY_DIR / f"{gid}.csv"`.
    # - Además, guarda el tramo de entrenamiento `.loc[DATE_START:TRAIN_END]` en una lista
    #   (o diccionario `{gid: df_train}`) para usarlo en el Paso 3 sin volver a leer del disco.
    #
    # TODO 2: Implementa el bucle de agregación diaria y verificación básica
    # (imprime forma de una serie diaria y porcentaje de NaNs en target).
    def sum_full_day(s: pd.Series) -> float:
        return s.sum(min_count=24)

    agg_rules = {
        "discharge_spec_obs": sum_full_day,  # columna 1 -> sumar (exigiendo 24 horas)
        "precipitation_mean_gapfilled": sum_full_day,  # columna 2 -> sumar (exigiendo 24 horas)
        "air_temperature_mean": "mean",  # columna 3 -> promediar
        "global_radiation_mean": "mean",  # columna 4 -> promediar
        "relative_humidity_mean": "mean",  # columna 5 -> promediar
    }

    gid_dict = {}

    for gid in gauge_ids:
        gid_csv: pd.DataFrame
        gid_csv = pd.read_csv(
            TS_DIR / f"CAMELS_DE_1h_hydromet_timeseries_{gid}.csv",
            usecols=["date", TARGET_COL] + DYN_COLS,
            parse_dates=["date"],
            index_col="date",
        ).loc[DATE_START:TEST_END]
        df_gid = gid_csv.resample("D").agg(agg_rules)
        df_gid.to_csv(DAILY_DIR / f"{gid}.csv")
        gid_dict[gid] = df_gid[DATE_START:TRAIN_END]

    # =======================================================================
    # PASO 3: Calcular estadísticos de escalado SOLO sobre TRAIN (Zero Leakage)
    # =======================================================================
    # TODO 3:
    # A) Estadísticos globales de X_dyn (sobre la concatenación del tramo TRAIN de las 100 cuencas):
    #    - `dyn_mean`: dict {col: float(mean)}
    #    - `dyn_std`:  dict {col: float(std)}
    # B) Estadísticos globales de X_stat (sobre las 100 cuencas de `df_static`):
    #    - `stat_mean`: dict {col: float(mean)}
    #    - `stat_std`:  dict {col: float(std)}
    # C) Desviación estándar del caudal observado por cuenca `s_b` (para pérdida NSE*):
    #    - `basin_std`: dict {gid: float(df_train[TARGET_COL].std())}
    #
    # Verificaciones obligatorias:
    # - Ninguna std en dyn_std, stat_std ni basin_std puede ser NaN ni <= 0.
    all_train = pd.concat(gid_dict.values(), axis=0)
    dyn_mean = {col: float(all_train[col].mean()) for col in DYN_COLS}
    dyn_std = {col: float(all_train[col].std()) for col in DYN_COLS}

    stat_mean = {col: float(df_static[col].mean()) for col in STATIC_COLS}
    stat_std = {col: float(df_static[col].std()) for col in STATIC_COLS}

    basin_std = {}
    for gid, df_tr in gid_dict.items():
        basin_std[gid] = float(df_tr[TARGET_COL].std())

    for d in (dyn_std, stat_std, basin_std):
        assert all(np.isfinite(v) and v > 0 for v in d.values())

    # =======================================================================
    # PASO 4: Guardar scaler_stats.json
    # =======================================================================
    # TODO 4: Empaqueta un diccionario `stats` con las claves:
    #   "dyn_cols", "static_cols", "target_col",
    #   "train_period": [DATE_START, TRAIN_END],
    #   "dyn_mean", "dyn_std", "stat_mean", "stat_std", "basin_std"
    # y guárdalo con `json.dump(stats, f, indent=2)` en `PROCESSED_DIR / "scaler_stats.json"`.
    # Imprime un resumen de `dyn_mean`, `dyn_std` y min/mediana/max de `basin_std`.
    stats = {
        "dyn_cols": DYN_COLS,
        "static_cols": STATIC_COLS,
        "target_col": TARGET_COL,
        "train_period": [DATE_START, TRAIN_END],
        "dyn_mean": dyn_mean,
        "dyn_std": dyn_std,
        "stat_mean": stat_mean,
        "stat_std": stat_std,
        "basin_std": basin_std,
    }
    with open(PROCESSED_DIR / "scaler_stats.json", "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
