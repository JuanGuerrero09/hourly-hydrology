"""Exploración, filtrado y muestreo estratificado de cuencas en CAMELS-DE-1h."""

from pathlib import Path
import zipfile

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
RAW_DIR = Path("data/raw/CAMELS-DE-1h")
ZIP_PATH = Path("data/raw/CAMELS-DE-1h.zip")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    tp_attr = pd.read_csv(RAW_DIR / "CAMELS_DE_1h_topographic_attributes.csv")
    cl_attr = pd.read_csv(RAW_DIR / "CAMELS_DE_1h_climatic_attributes.csv")
    hy_attr = pd.read_csv(RAW_DIR / "CAMELS_DE_1h_hydrologic_attributes.csv")
    sim_bench = pd.read_csv(RAW_DIR / "CAMELS_DE_1h_simulation_benchmark.csv")

    df = (
        tp_attr.merge(cl_attr, on="gauge_id", how="inner")
        .merge(hy_attr, on="gauge_id", how="inner")
        .merge(sim_bench, on="gauge_id", how="inner")
    )
    print(f"Dataset unido: {df.shape[0]} cuencas x {df.shape[1]} columnas")

    # Filtros mínimos de calidad espacial y temporal
    strat_cols = ["area", "elev_mean", "p_mean", "frac_snow"]
    quality_mask = (
        (df["flow_perc_complete"] >= 85.0)
        & (df["precipitation_perc_complete"] >= 90.0)
        & (df["area_pct_in_germany"] >= 95.0)
        & (df[strat_cols].notna().all(axis=1))
    )
    df_valid = df.loc[quality_mask].copy()
    print(f"Cuencas válidas: {len(df_valid)} / {len(df)}")

    # Bloque 1: 100 cuencas estratificadas (3 área x 2 clima x 2 elevación = 12 estratos)
    area_bin = pd.qcut(df_valid["area"], q=3, labels=["A1", "A2", "A3"])
    clim_bin = pd.qcut(df_valid["p_mean"], q=2, labels=["P1", "P2"])
    elev_bin = pd.qcut(df_valid["elev_mean"], q=2, labels=["E1", "E2"])
    df_valid["stratum"] = (
        area_bin.astype(str) + "_" + clim_bin.astype(str) + "_" + elev_bin.astype(str)
    )

    df_daily_100: pd.DataFrame
    df_daily_100, _ = train_test_split(
        df_valid, train_size=100, stratify=df_valid["stratum"], random_state=SEED
    )
    print(df_daily_100["stratum"].value_counts())

    # Bloque 2: 35 cuencas pequeñas/medianas (50-500 km²) contenidas en Bloque 1
    cand_mask = (
        (df_daily_100["area"] >= 50)
        & (df_daily_100["area"] <= 500)
        & (df_daily_100["flow_perc_complete"] >= 90)
    )
    cand_from_daily = df_daily_100.loc[cand_mask].copy()
    assert len(cand_from_daily) >= 35
    df_hourly_35 = cand_from_daily.sample(n=35, random_state=SEED)

    df_daily_100.to_csv(PROCESSED_DIR / "basins_daily_100.csv", index=False)
    df_hourly_35.to_csv(PROCESSED_DIR / "basins_hourly_35.csv", index=False)

    # Extraer del .zip solo las series horarias seleccionadas
    selected_ids = set(df_daily_100["gauge_id"]) | set(df_hourly_35["gauge_id"])
    extracted = 0
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for gid in sorted(selected_ids):
            route = f"CAMELS-DE-1h/timeseries/CAMELS_DE_1h_hydromet_timeseries_{gid}.csv"
            target = Path("data/raw") / route
            if not target.exists():
                zf.extract(route, path=Path("data/raw"))
                extracted += 1

    print(f"Extraídos {extracted} archivos ({len(selected_ids)} cuencas seleccionadas).")


if __name__ == "__main__":
    main()
