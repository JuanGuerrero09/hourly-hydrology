"""Paso 3 (Bloque 2 horario): Preprocesamiento de las 35 cuencas horarias y scaler_stats_hourly.json.

A diferencia de `02_preprocess_and_scale.py`, aquí NO agregamos a 24 h:
1. Toma las 35 cuencas de `data/processed/basins_hourly_35.csv` y guarda `static_attributes_35.csv`.
2. Recorta cada serie horaria a 2001-01-01 .. 2018-12-31 23:00:00 (solo las 5 columnas necesarias)
   y la guarda en `data/processed/hourly/<gauge_id>.csv`.
3. Calcula medias, desviaciones estándar globales y `basin_std` (s_b horario en mm/h)
   estrictamente sobre TRAIN (2001-01-01 a 2010-12-31 23:00:00) y los guarda en
   `data/processed/scaler_stats_hourly.json`.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw/CAMELS-DE-1h")
TS_DIR = RAW_DIR / "timeseries"
PROCESSED_DIR = Path("data/processed")
HOURLY_DIR = PROCESSED_DIR / "hourly"
HOURLY_DIR.mkdir(parents=True, exist_ok=True)

DATE_START = "2001-01-01 00:00:00"
TRAIN_END = "2010-12-31 23:00:00"
TEST_END = "2018-12-31 23:00:00"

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
    # 1. Atributos estáticos para las 35 cuencas horarias (reutilizando static_attributes_100.csv)
    gauge_ids = pd.read_csv(PROCESSED_DIR / "basins_hourly_35.csv")["gauge_id"].tolist()
    df_static_100 = pd.read_csv(PROCESSED_DIR / "static_attributes_100.csv", index_col="gauge_id")
    df_static_35 = df_static_100.loc[gauge_ids].reset_index()
    assert not df_static_35[STATIC_COLS].isna().any().any()
    df_static_35.to_csv(PROCESSED_DIR / "static_attributes_35.csv", index=False)
    print(f"Atributos estáticos guardados para {len(df_static_35)} cuencas horarias.")

    # 2. Recortar series horarias (2001-2018) y acumular estadísticos en TRAIN sin cargar todo a la vez
    sum_dyn = np.zeros(len(DYN_COLS), dtype=np.float64)
    sum_sq_dyn = np.zeros(len(DYN_COLS), dtype=np.float64)
    count_dyn = np.zeros(len(DYN_COLS), dtype=np.int64)
    basin_std: dict[str, float] = {}

    for idx, gid in enumerate(gauge_ids, start=1):
        df_h = pd.read_csv(
            TS_DIR / f"CAMELS_DE_1h_hydromet_timeseries_{gid}.csv",
            usecols=["date", TARGET_COL] + DYN_COLS,
            parse_dates=["date"],
            index_col="date",
        ).loc[DATE_START:TEST_END]

        df_h.to_csv(HOURLY_DIR / f"{gid}.csv")

        # Estadísticos estrictamente sobre TRAIN (Zero Leakage)
        df_tr = df_h.loc[DATE_START:TRAIN_END]
        x_tr = df_tr[DYN_COLS].to_numpy(dtype=np.float64)
        valid_x = np.isfinite(x_tr)
        sum_dyn += np.where(valid_x, x_tr, 0.0).sum(axis=0)
        sum_sq_dyn += np.where(valid_x, x_tr ** 2, 0.0).sum(axis=0)
        count_dyn += valid_x.sum(axis=0)

        y_tr = df_tr[TARGET_COL].to_numpy(dtype=np.float64)
        basin_std[gid] = float(np.nanstd(y_tr, ddof=1))

        if idx % 10 == 0 or idx == len(gauge_ids):
            print(f"  Procesadas {idx}/{len(gauge_ids)} cuencas horarias (última: {gid}, {len(df_h)} filas)")

    mean_dyn_arr = sum_dyn / count_dyn
    std_dyn_arr = np.sqrt(sum_sq_dyn / count_dyn - mean_dyn_arr ** 2)

    dyn_mean = {col: float(mean_dyn_arr[i]) for i, col in enumerate(DYN_COLS)}
    dyn_std = {col: float(std_dyn_arr[i]) for i, col in enumerate(DYN_COLS)}
    stat_mean = {col: float(df_static_35[col].mean()) for col in STATIC_COLS}
    stat_std = {col: float(df_static_35[col].std()) for col in STATIC_COLS}

    for d in (dyn_std, stat_std, basin_std):
        assert all(np.isfinite(v) and v > 0 for v in d.values())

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
    stats_path = PROCESSED_DIR / "scaler_stats_hourly.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    s_vals = list(basin_std.values())
    print(f"\nGuardado {stats_path}")
    print("dyn_mean:", {k: round(v, 4) for k, v in dyn_mean.items()})
    print("dyn_std: ", {k: round(v, 4) for k, v in dyn_std.items()})
    print(f"basin_std (mm/h): min={min(s_vals):.4f} | med={np.median(s_vals):.4f} | max={max(s_vals):.4f}")


if __name__ == "__main__":
    main()
