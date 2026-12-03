"""Paso 1 (procedimental): Exploración y muestreo estratificado de cuencas en CAMELS-DE-1h.

Objetivo de este script:
1. Cargar y unir los CSV de atributos estáticos y benchmark de CAMELS-DE-1h.
2. Aplicar filtros mínimos de calidad de datos.
3. Seleccionar 100 cuencas estratificadas para el Bloque 1 (diario: E1, E1b, E2, E3).
4. Seleccionar 35 cuencas pequeñas/medianas (50-500 km²) para el Bloque 2 (horario: E4, E5).
5. Guardar las listas de cuencas seleccionadas en data/processed/ y extraer sus series horarias.

Una vez probado y entendido, refactorizaremos esta lógica en `src/hourly_hydrology/data/sampling.py`.
"""

from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import sklearn

# ---------------------------------------------------------------------------
# Configuración de rutas y semilla
# ---------------------------------------------------------------------------
SEED = 42
RAW_DIR = Path("data/raw/CAMELS-DE-1h")
ZIP_PATH = Path("data/raw/CAMELS-DE-1h.zip")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    # =======================================================================
    # PASO 1: Cargar y unir los CSV de atributos relevantes
    # =======================================================================
    tp_attr = pd.read_csv(RAW_DIR / "CAMELS_DE_1h_topographic_attributes.csv")
    cl_attr = pd.read_csv(RAW_DIR / "CAMELS_DE_1h_climatic_attributes.csv")
    hy_attr = pd.read_csv(RAW_DIR / "CAMELS_DE_1h_hydrologic_attributes.csv")
    sim_bench = pd.read_csv(RAW_DIR / "CAMELS_DE_1h_simulation_benchmark.csv")

    # Usamos merge por `gauge_id` (y no concat por índice) para garantizar que
    # cada fila corresponde exactamente a la misma cuenca y no se duplique `gauge_id`.
    df = (
        tp_attr.merge(cl_attr, on="gauge_id", how="inner")
        .merge(hy_attr, on="gauge_id", how="inner")
        .merge(sim_bench, on="gauge_id", how="inner")
    )
    print(f"Dataset unido: {df.shape[0]} cuencas x {df.shape[1]} columnas")
    key_cols = ["area", "elev_mean", "p_mean", "frac_snow", "flow_perc_complete"]
    print(df[key_cols].describe().round(3))

    # =======================================================================
    # PASO 2: Filtros mínimos de calidad
    # =======================================================================
    # Filtramos cuencas con buena cobertura temporal y espacial para evitar
    # series demasiado incompletas o con forzamientos faltantes fuera de Alemania.
    strat_cols = ["area", "elev_mean", "p_mean", "frac_snow"]
    quality_mask = (
        (df["flow_perc_complete"] >= 85.0)  # al menos 85% de horas con caudal observado
        & (
            df["precipitation_perc_complete"] >= 90.0
        )  # cobertura sólida de radar original
        & (
            df["area_pct_in_germany"] >= 95.0
        )  # >= 95% de la cuenca cubierta por HOSTRADA
        & (
            df[strat_cols].notna().all(axis=1)
        )  # sin NaNs en variables de estratificación
    )
    df_valid = df.loc[quality_mask].copy()
    print(f"\nCuencas tras filtro de calidad: {len(df_valid)} / {len(df)}")
    print(
        f"De ellas en rango 50-500 km² (candidatas Bloque 2): "
        f"{((df_valid['area'] >= 50) & (df_valid['area'] <= 500)).sum()}"
    )

    print(df_valid.columns)

    # =======================================================================
    # PASO 3: Muestreo estratificado — Bloque 1 (100 cuencas diarias)
    # =======================================================================
    # Pista de diseño:
    # - Crea bins por cuantiles con `pd.qcut(..., q=..., labels=False, duplicates="drop")`
    #   por ejemplo:
    #     * `area_bin`: 3 o 4 cuantiles de `area`
    #     * `clim_bin`: 2 o 3 cuantiles de `p_mean` (o combinando `frac_snow` / `elev_mean`)
    #     * `elev_bin`: 2 o 3 cuantiles de `elev_mean`
    # - Combina los bins en una columna `stratum` (ej. `"0_1_2"`).
    # - Ojo: si hay muchos estratos (ej. 3x3x3 = 27), algunos pueden tener pocas cuencas.
    #   Piensa cuántos estratos convienen para muestrear exactamente 100 cuencas de forma balanceada.
    # - Usa `random_state=SEED` para reproducibilidad.

    area_bin = pd.qcut(df_valid["area"], q=3, labels=["A1", "A2", "A3"])
    clim_bin = pd.qcut(df_valid["p_mean"], q=2, labels=["P1", "P2"])
    elev_bin = pd.qcut(df_valid["elev_mean"], q=2, labels=["E1", "E2"])
    print(area_bin, clim_bin, elev_bin)
    df_valid["stratum"] = (
        area_bin.astype(str) + "_" + clim_bin.astype(str) + "_" + elev_bin.astype(str)
    )
    #
    #
    # TODO 3: Construye `df_daily_100` con exactamente 100 cuencas estratificadas.
    # Imprime el conteo por estrato y compara los cuantiles de `area`, `elev_mean` y `p_mean`
    # frente a `df_valid` para verificar que la muestra es representativa.
    df_daily_100: pd.DataFrame
    (df_daily_100, _) = sklearn.model_selection.train_test_split(
        df_valid, train_size=100, stratify=df_valid["stratum"], random_state=SEED
    )
    print(df_daily_100[["area", "elev_mean", "p_mean", "frac_snow"]].describe())
    print(df_daily_100["stratum"].value_counts())

    # =======================================================================
    # PASO 4: Selección — Bloque 2 (35 cuencas horarias, 50-500 km²)
    # =======================================================================
    # Según EXPERIMENTS.md:
    # - Priorizar cuencas pequeñas y medianas (`50 <= area <= 500` km²) con tiempo de concentración < 24 h.
    # - Alta cobertura horaria (`flow_perc_complete` >= 90% o el umbral más estricto que permita >= 35 cuencas).
    # - Bonus para E5 (comparación diaria vs. horaria): conviene que las 35 cuencas horarias
    #   estén incluidas dentro de `df_daily_100` (o en su mayor parte) para que el modelo diario
    #   de E1 ya haya sido entrenado y evaluado sobre ellas.
    #
    # TODO 4: Construye `df_hourly_35` con exactamente 35 cuencas (reproducible con `SEED`).
    # Imprime cuántas de ellas coinciden con `df_daily_100` y el rango de `area` y `flow_perc_complete`.
    cand_from_daily_mask = (
        (df_daily_100["area"] >= 50)
        & (df_daily_100["area"] <= 500)
        & (df_daily_100["flow_perc_complete"] >= 90)
    )

    cand_from_daily: pd.DataFrame
    cand_from_daily = df_daily_100.loc[cand_from_daily_mask].copy()
    df_hourly_35 = cand_from_daily.sample(n=35, random_state=SEED)
    assert len(cand_from_daily) >= 35
    # =======================================================================
    # PASO 5: Guardar listas de cuencas seleccionadas
    # =======================================================================
    # TODO 5: Guarda `df_daily_100` en `PROCESSED_DIR / "basins_daily_100.csv"`
    # y `df_hourly_35` en `PROCESSED_DIR / "basins_hourly_35.csv"` (con `index=False`).

    df_hourly_35.to_csv(PROCESSED_DIR / "basins_hourly_35.csv", index=False)
    df_daily_100.to_csv(PROCESSED_DIR / "basins_daily_100.csv", index=False)

    # =======================================================================
    # PASO 6: Extraer del .zip solo las series horarias seleccionadas
    # =======================================================================
    # Dentro de `CAMELS-DE-1h.zip`, cada serie está en:
    #   `CAMELS-DE-1h/timeseries/CAMELS_DE_1h_hydromet_timeseries_<gauge_id>.csv`
    #
    # TODO 6: Calcula la unión de los `gauge_id` de Bloque 1 y Bloque 2, abre `ZIP_PATH`
    # con `zipfile.ZipFile(ZIP_PATH)` y extrae únicamente esos archivos a `Path("data/raw")`
    # (saltando los que ya existan en disco). Imprime cuántos archivos se extrajeron.
    selected_ids = set(df_daily_100["gauge_id"]) | set(df_hourly_35["gauge_id"])

    extracted = 0

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for gid in sorted(selected_ids):
            route = (
                f"CAMELS-DE-1h/timeseries/CAMELS_DE_1h_hydromet_timeseries_{gid}.csv"
            )
            target = Path("data/raw") / route
            if not target.exists():
                zf.extract(route, path=Path("data/raw"))
                extracted += 1

    print("Total extracted ", extracted)
    print("Total selected_ids ", selected_ids)


if __name__ == "__main__":
    main()
