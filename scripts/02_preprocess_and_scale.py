"""Agregación horaria -> diaria (2001-2018) y cálculo de scaler_stats.json solo sobre TRAIN."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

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


def sum_full_day(s: pd.Series) -> float:
    return float(s.sum(min_count=24))


def main() -> None:
    gauge_ids = pd.read_csv(PROCESSED_DIR / "basins_daily_100.csv")["gauge_id"]
    attr_files = ["topographic", "climatic", "soil", "landcover"]
    attr_dfs = [
        pd.read_csv(RAW_DIR / f"CAMELS_DE_1h_{name}_attributes.csv", index_col="gauge_id")
        for name in attr_files
    ]

    df_static = pd.concat(attr_dfs, axis=1).loc[gauge_ids].reset_index()
    df_static = df_static[["gauge_id"] + STATIC_COLS]
    assert not df_static[STATIC_COLS].isna().any().any()
    df_static.to_csv(PROCESSED_DIR / "static_attributes_100.csv", index=False)

    agg_rules = {
        TARGET_COL: sum_full_day,
        "precipitation_mean_gapfilled": sum_full_day,
        "air_temperature_mean": "mean",
        "global_radiation_mean": "mean",
        "relative_humidity_mean": "mean",
    }

    train_dfs: dict[str, pd.DataFrame] = {}
    for gid in gauge_ids:
        df_h = pd.read_csv(
            TS_DIR / f"CAMELS_DE_1h_hydromet_timeseries_{gid}.csv",
            usecols=["date", TARGET_COL] + DYN_COLS,
            parse_dates=["date"],
            index_col="date",
        ).loc[DATE_START:TEST_END]

        df_d = df_h.resample("D").agg(agg_rules)
        df_d.to_csv(DAILY_DIR / f"{gid}.csv")
        train_dfs[gid] = df_d.loc[DATE_START:TRAIN_END]

    # Estadísticos calculados estrictamente sobre TRAIN (cero fuga de datos)
    all_train = pd.concat(train_dfs.values(), axis=0)
    dyn_mean = {col: float(all_train[col].mean()) for col in DYN_COLS}
    dyn_std = {col: float(all_train[col].std()) for col in DYN_COLS}
    stat_mean = {col: float(df_static[col].mean()) for col in STATIC_COLS}
    stat_std = {col: float(df_static[col].std()) for col in STATIC_COLS}
    basin_std = {gid: float(df_tr[TARGET_COL].std()) for gid, df_tr in train_dfs.items()}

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
    with open(PROCESSED_DIR / "scaler_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("Guardado data/processed/scaler_stats.json")


if __name__ == "__main__":
    main()
