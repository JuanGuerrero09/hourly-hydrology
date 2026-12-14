"""Paso 4 (Bloque 3 — Spatial Split 50 cuencas, 2001–2024): Preprocesamiento sin fuga de datos.

Protocolo científico:
1. Selecciona 50 cuencas horarias pequeñas/medianas (50–500 km², alta completitud, sin NaNs en
   los 12 atributos estáticos) de CAMELS-DE-1h, estratificadas por área y elevación.
2. Divide de forma estratificada en:
   - 40 cuencas de entrenamiento (`basins_spatial_40_train.csv`)
   - 10 cuencas no vistas de test espacial (`basins_spatial_10_unseen.csv`)
3. Extrae del .zip las series faltantes y guarda las 50 series recortadas a 2001-01-01 .. 2024-12-31
   en `data/processed/hourly_50/<gauge_id>.csv`.
4. Calcula medias/desviaciones globales (dinámicas y estáticas) y `basin_std` (s_b horario en mm/h)
   ESTRICTAMENTE sobre las 40 cuencas de entrenamiento en TRAIN (2001-01-01 a 2015-12-31 23:00:00)
   y los guarda en `data/processed/scaler_stats_spatial_50.json`.
"""

import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
N_TOTAL = 50
N_UNSEEN = 10

RAW_DIR = Path("data/raw/CAMELS-DE-1h")
ZIP_PATH = Path("data/raw/CAMELS-DE-1h.zip")
TS_DIR = RAW_DIR / "timeseries"
PROCESSED_DIR = Path("data/processed")
HOURLY_50_DIR = PROCESSED_DIR / "hourly_50"
HOURLY_50_DIR.mkdir(parents=True, exist_ok=True)

DATE_START = "2001-01-01 00:00:00"
TRAIN_END = "2015-12-31 23:00:00"
TEST_END = "2024-12-31 23:00:00"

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
    attr_files = ["topographic", "climatic", "hydrologic", "soil", "landcover"]
    attr_dfs = [
        pd.read_csv(RAW_DIR / f"CAMELS_DE_1h_{name}_attributes.csv", index_col="gauge_id")
        for name in attr_files
    ]
    sim_bench = pd.read_csv(RAW_DIR / "CAMELS_DE_1h_simulation_benchmark.csv", index_col="gauge_id")
    df = pd.concat(attr_dfs + [sim_bench], axis=1)
    df = df.loc[:, ~df.columns.duplicated()].reset_index()

    quality_mask = (
        (df["area"] >= 50.0)
        & (df["area"] <= 500.0)
        & (df["flow_perc_complete"] >= 90.0)
        & (df["precipitation_perc_complete"] >= 90.0)
        & (df["area_pct_in_germany"] >= 95.0)
        & (df[STATIC_COLS].notna().all(axis=1))
    )
    df_cand = df.loc[quality_mask].copy()
    print(f"Cuencas candidatas (50–500 km², alta calidad): {len(df_cand)}")

    # Estratificación en 4 estratos (2 área x 2 elevación) para muestrear 50 y dividir 40/10
    area_bin = pd.qcut(df_cand["area"], q=2, labels=["A1", "A2"])
    elev_bin = pd.qcut(df_cand["elev_mean"], q=2, labels=["E1", "E2"])
    df_cand["stratum"] = area_bin.astype(str) + "_" + elev_bin.astype(str)

    df_50, _ = train_test_split(
        df_cand, train_size=N_TOTAL, stratify=df_cand["stratum"], random_state=SEED
    )
    df_train_40, df_unseen_10 = train_test_split(
        df_50, test_size=N_UNSEEN, stratify=df_50["stratum"], random_state=SEED
    )

    df_50 = df_50.sort_values("gauge_id").reset_index(drop=True)
    df_train_40 = df_train_40.sort_values("gauge_id").reset_index(drop=True)
    df_unseen_10 = df_unseen_10.sort_values("gauge_id").reset_index(drop=True)

    df_train_40[["gauge_id", "stratum"] + STATIC_COLS].to_csv(
        PROCESSED_DIR / "basins_spatial_40_train.csv", index=False
    )
    df_unseen_10[["gauge_id", "stratum"] + STATIC_COLS].to_csv(
        PROCESSED_DIR / "basins_spatial_10_unseen.csv", index=False
    )
    df_50[["gauge_id"] + STATIC_COLS].to_csv(
        PROCESSED_DIR / "static_attributes_50.csv", index=False
    )

    print("Distribución de estratos (40 train):")
    print(df_train_40["stratum"].value_counts().to_dict())
    print("Distribución de estratos (10 unseen):")
    print(df_unseen_10["stratum"].value_counts().to_dict())

    # Extraer del .zip las series faltantes para las 50 cuencas
    all_ids = df_50["gauge_id"].tolist()
    train_id_set = set(df_train_40["gauge_id"].tolist())
    extracted = 0
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for gid in all_ids:
            route = f"CAMELS-DE-1h/timeseries/CAMELS_DE_1h_hydromet_timeseries_{gid}.csv"
            target = Path("data/raw") / route
            if not target.exists():
                zf.extract(route, path=Path("data/raw"))
                extracted += 1
    print(f"Extraídos {extracted} archivos nuevos desde el .zip.")

    # Guardar series horarias 2001–2024 y acumular estadísticos SOLO en las 40 de train (2001–2015)
    sum_dyn = np.zeros(len(DYN_COLS), dtype=np.float64)
    sum_sq_dyn = np.zeros(len(DYN_COLS), dtype=np.float64)
    count_dyn = np.zeros(len(DYN_COLS), dtype=np.int64)
    basin_std: dict[str, float] = {}

    for idx, gid in enumerate(all_ids, start=1):
        df_h = pd.read_csv(
            TS_DIR / f"CAMELS_DE_1h_hydromet_timeseries_{gid}.csv",
            usecols=["date", TARGET_COL] + DYN_COLS,
            parse_dates=["date"],
            index_col="date",
        ).loc[DATE_START:TEST_END]

        df_h.to_csv(HOURLY_50_DIR / f"{gid}.csv")

        if gid in train_id_set:
            df_tr = df_h.loc[DATE_START:TRAIN_END]
            x_tr = df_tr[DYN_COLS].to_numpy(dtype=np.float64)
            valid_x = np.isfinite(x_tr)
            sum_dyn += np.where(valid_x, x_tr, 0.0).sum(axis=0)
            sum_sq_dyn += np.where(valid_x, x_tr ** 2, 0.0).sum(axis=0)
            count_dyn += valid_x.sum(axis=0)

            y_tr = df_tr[TARGET_COL].to_numpy(dtype=np.float64)
            basin_std[gid] = float(np.nanstd(y_tr, ddof=1))

        if idx % 10 == 0 or idx == len(all_ids):
            print(f"  Procesadas {idx}/{len(all_ids)} cuencas (última: {gid}, {len(df_h)} h)")

    mean_dyn_arr = sum_dyn / count_dyn
    std_dyn_arr = np.sqrt(sum_sq_dyn / count_dyn - mean_dyn_arr ** 2)

    dyn_mean = {col: float(mean_dyn_arr[i]) for i, col in enumerate(DYN_COLS)}
    dyn_std = {col: float(std_dyn_arr[i]) for i, col in enumerate(DYN_COLS)}
    # Estáticas normalizadas estrictamente sobre las 40 cuencas de entrenamiento
    stat_mean = {col: float(df_train_40[col].mean()) for col in STATIC_COLS}
    stat_std = {col: float(df_train_40[col].std()) for col in STATIC_COLS}

    for d in (dyn_std, stat_std, basin_std):
        assert all(np.isfinite(v) and v > 0 for v in d.values())

    stats = {
        "resolution": "hourly",
        "experiment_group": "spatial_50",
        "splits": {
            "train": ["2001-01-01", "2015-12-31"],
            "val": ["2016-01-01", "2018-12-31"],
            "test": ["2019-01-01", "2024-12-31"],
        },
        "n_train_basins": len(df_train_40),
        "n_unseen_basins": len(df_unseen_10),
        "target_col": TARGET_COL,
        "dyn_cols": DYN_COLS,
        "static_cols": STATIC_COLS,
        "dyn_mean": dyn_mean,
        "dyn_std": dyn_std,
        "stat_mean": stat_mean,
        "stat_std": stat_std,
        "basin_std": basin_std,
    }

    out_stats = PROCESSED_DIR / "scaler_stats_spatial_50.json"
    with open(out_stats, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"Guardado {out_stats} (40 cuencas train, 10 no vistas, 2001–2024).")


if __name__ == "__main__":
    main()
