"""Paso 5 (Bloque 4 — PUB-642 con control geométrico de cuencas anidadas y 7 variables AIFS).

Protocolo científico sin fuga espacial ni temporal:
1. Selecciona las 642 cuencas horarias de respuesta rápida (50–500 km², completitud >= 90%,
   >= 95% del área en Alemania y sin NaN en los 12 atributos estáticos) de CAMELS-DE-1h.
2. Lee los polígonos oficiales de `CAMELS_DE_1h_catchments.gpkg` y construye el grafo de
   solapamiento de polígonos (>= 5% del área de la cuenca menor) agrupando cuencas anidadas
   en componentes conexas mediante Union-Find.
3. Divide a nivel de COMPONENTE CONEXA COMPLETA (garantizando 0% fuga espacial):
   - `PUB-Regime` (Llanuras del Norte): `federal_state` en {Schleswig-Holstein, Niedersachsen,
     Brandenburg} Y `elev_mean < 200 m`, expandido a componentes conexas completas.
   - `PUB-Nearby` (~10% del resto de Alemania): componentes conexas estratificadas por 4 estratos
     (2x2 cuartiles/mediana de `area` x `elev_mean`) para replicar la distribución física de train.
   - `Seen-Temporal` (~83% restante): cuencas de entrenamiento (2001–2015), validación (2016–2018)
     y test temporal (2019–2024).
4. Extrae del .zip las series faltantes con las 7 variables compatibles con ECMWF AIFS
   (Dolich et al. 2026 menos `precipitation_stdev`) y las guarda en formato binario compacto
   `float32` (`data/processed/pub_642/<gauge_id>.npz`).
5. Calcula estadísticos de normalización (z-score global y `basin_std` horario) ESTRICTAMENTE
   sobre las cuencas de `Seen-Temporal` en `2001-01-01` .. `2015-12-31 23:00:00`.
"""

import json
from pathlib import Path
import sqlite3
import struct
import zipfile

from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
OVERLAP_THRESHOLD = 0.05
NEARBY_FRAC = 0.10
NORTH_STATES = {"Schleswig-Holstein", "Niedersachsen", "Brandenburg"}
NORTH_MAX_ELEV = 200.0

RAW_DIR = Path("data/raw/CAMELS-DE-1h")
ZIP_PATH = Path("data/raw/CAMELS-DE-1h.zip")
TS_DIR = RAW_DIR / "timeseries"
GPKG_PATH = RAW_DIR / "CAMELS_DE_1h_catchment_boundaries/catchments/CAMELS_DE_1h_catchments.gpkg"

PROCESSED_DIR = Path("data/processed")
PUB_DIR = PROCESSED_DIR / "pub_642"
PUB_DIR.mkdir(parents=True, exist_ok=True)

DATE_START = "2001-01-01 00:00:00"
TRAIN_END = "2015-12-31 23:00:00"
TEST_END = "2024-12-31 23:00:00"

TARGET_COL = "discharge_spec_obs"

# 7 variables medias del benchmark CAMELS-DE-1h (Dolich et al., 2026) compatibles con ECMWF AIFS
DYN_COLS = [
    "precipitation_mean_gapfilled",
    "air_temperature_mean",
    "global_radiation_mean",
    "air_pressure_surface_mean",
    "relative_humidity_mean",
    "wind_speed_mean",
    "cloud_cover_mean",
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


def parse_gpkg_wkb_rings(blob: bytes) -> list[np.ndarray]:
    """Decodifica el/los anillos exteriores de un Polygon/MultiPolygon en GeoPackage Binary."""
    flags = blob[3]
    env_ind = (flags >> 1) & 0x07
    env_sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
    off = 8 + env_sizes[env_ind]
    rings: list[np.ndarray] = []

    def read_geom(pos: int) -> int:
        bo = "<" if blob[pos] == 1 else ">"
        gtype = struct.unpack_from(bo + "I", blob, pos + 1)[0] & 0xFF
        pos += 5
        if gtype == 3:  # Polygon
            nrings = struct.unpack_from(bo + "I", blob, pos)[0]
            pos += 4
            for r in range(nrings):
                npts = struct.unpack_from(bo + "I", blob, pos)[0]
                pos += 4
                pts = np.frombuffer(
                    blob, dtype=bo + "f8", count=npts * 2, offset=pos
                ).reshape(npts, 2)
                pos += npts * 16
                if r == 0:
                    rings.append(pts)
        elif gtype == 6:  # MultiPolygon
            ngeoms = struct.unpack_from(bo + "I", blob, pos)[0]
            pos += 4
            for _ in range(ngeoms):
                pos = read_geom(pos)
        return pos

    read_geom(off)
    return rings


def build_nested_components(
    cand: pd.DataFrame, gpkg_path: Path, threshold: float = OVERLAP_THRESHOLD
) -> tuple[dict[str, str], list[tuple[str, str, float]]]:
    """Construye componentes conexas de cuencas anidadas a partir de solapamiento de polígonos."""
    cand_ids = set(cand["gauge_id"])
    area_map = cand.set_index("gauge_id")["area"].to_dict()

    con = sqlite3.connect(gpkg_path)
    polys: dict[str, list[MplPath]] = {}
    bboxes: dict[str, tuple[float, float, float, float]] = {}
    for gid, blob in con.execute("SELECT gauge_id, geom FROM CAMELS_DE_1h_catchments"):
        if gid not in cand_ids or blob is None:
            continue
        rings = parse_gpkg_wkb_rings(blob)
        if not rings:
            continue
        all_pts = np.vstack(rings)
        bboxes[gid] = (
            float(all_pts[:, 0].min()),
            float(all_pts[:, 1].min()),
            float(all_pts[:, 0].max()),
            float(all_pts[:, 1].max()),
        )
        polys[gid] = [MplPath(r) for r in rings]
    con.close()

    assert len(polys) == len(cand), f"Faltan polígonos: {len(polys)} / {len(cand)}"

    gids = sorted(polys.keys())
    samples: dict[str, np.ndarray] = {}
    for gid in gids:
        x0, y0, x1, y1 = bboxes[gid]
        gx = np.linspace(x0, x1, 16)
        gy = np.linspace(y0, y1, 16)
        xx, yy = np.meshgrid(gx, gy)
        pts = np.column_stack([xx.ravel(), yy.ravel()])
        inside = np.zeros(len(pts), dtype=bool)
        for p in polys[gid]:
            inside |= p.contains_points(pts)
        samples[gid] = pts[inside]

    edges: list[tuple[str, str, float]] = []
    for i in range(len(gids)):
        gi = gids[i]
        xi0, yi0, xi1, yi1 = bboxes[gi]
        for j in range(i + 1, len(gids)):
            gj = gids[j]
            xj0, yj0, xj1, yj1 = bboxes[gj]
            if xi1 < xj0 or xj1 < xi0 or yi1 < yj0 or yj1 < yi0:
                continue
            small, large = (gi, gj) if area_map[gi] <= area_map[gj] else (gj, gi)
            spts = samples[small]
            if len(spts) == 0:
                continue
            hit = np.zeros(len(spts), dtype=bool)
            for p in polys[large]:
                hit |= p.contains_points(spts)
            frac = float(hit.mean())
            if frac >= threshold:
                edges.append((small, large, frac))

    parent = {g: g for g in gids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v, _ in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv

    comp_map = {g: find(g) for g in gids}
    return comp_map, edges


def main() -> None:
    attr_files = ["topographic", "climatic", "hydrologic", "soil", "landcover"]
    attr_dfs = [
        pd.read_csv(RAW_DIR / f"CAMELS_DE_1h_{name}_attributes.csv", index_col="gauge_id")
        for name in attr_files
    ]
    df = pd.concat(attr_dfs, axis=1)
    df = df.loc[:, ~df.columns.duplicated()].reset_index()

    quality_mask = (
        (df["area"] >= 50.0)
        & (df["area"] <= 500.0)
        & (df["flow_perc_complete"] >= 90.0)
        & (df["precipitation_perc_complete"] >= 90.0)
        & (df["area_pct_in_germany"] >= 95.0)
        & (df[STATIC_COLS].notna().all(axis=1))
    )
    cand = df.loc[quality_mask].copy().reset_index(drop=True)
    print(f"Cuencas candidatas (50–500 km², alta calidad): {len(cand)}")

    comp_map, edges = build_nested_components(cand, GPKG_PATH, threshold=OVERLAP_THRESHOLD)
    cand["comp_id"] = cand["gauge_id"].map(comp_map)
    n_comps = cand["comp_id"].nunique()
    print(f"Grafo de anidamiento: {len(edges)} pares (>=5%) -> {n_comps} componentes conexas.")

    # 1. Bloque PUB-Regime: Llanuras del Norte (federal_state en norte Y elev_mean < 200 m)
    is_north_seed = (
        cand["federal_state"].isin(NORTH_STATES) & (cand["elev_mean"] < NORTH_MAX_ELEV)
    )
    regime_comps = set(cand.loc[is_north_seed, "comp_id"].unique())
    df_regime = cand[cand["comp_id"].isin(regime_comps)].copy()
    df_rest = cand[~cand["comp_id"].isin(regime_comps)].copy()

    # 2. Bloque PUB-Nearby: ~10% de las componentes del resto, estratificadas por área x elevación
    comp_stats = (
        df_rest.groupby("comp_id", as_index=False)
        .agg(area_med=("area", "median"), elev_med=("elev_mean", "median"), n=("gauge_id", "count"))
    )
    area_bin = pd.qcut(comp_stats["area_med"], q=2, labels=["A1", "A2"])
    elev_bin = pd.qcut(comp_stats["elev_med"], q=2, labels=["E1", "E2"])
    comp_stats["stratum"] = area_bin.astype(str) + "_" + elev_bin.astype(str)

    train_comps_df, nearby_comps_df = train_test_split(
        comp_stats, test_size=NEARBY_FRAC, stratify=comp_stats["stratum"], random_state=SEED
    )
    train_comp_set = set(train_comps_df["comp_id"])
    nearby_comp_set = set(nearby_comps_df["comp_id"])
    stratum_map = comp_stats.set_index("comp_id")["stratum"].to_dict()

    df_train = df_rest[df_rest["comp_id"].isin(train_comp_set)].copy()
    df_nearby = df_rest[df_rest["comp_id"].isin(nearby_comp_set)].copy()
    df_train["stratum"] = df_train["comp_id"].map(stratum_map)
    df_nearby["stratum"] = df_nearby["comp_id"].map(stratum_map)
    df_regime["stratum"] = "NORTH_LOWLAND"

    # Verificación estricta de 0 fugas espaciales (0 aristas cruzando grupos)
    train_ids = set(df_train["gauge_id"])
    nearby_ids = set(df_nearby["gauge_id"])
    regime_ids = set(df_regime["gauge_id"])
    assert len(train_ids & nearby_ids) == 0
    assert len(train_ids & regime_ids) == 0
    assert len(nearby_ids & regime_ids) == 0
    assert len(train_ids) + len(nearby_ids) + len(regime_ids) == len(cand)

    cross_edges = [
        (u, v, f)
        for u, v, f in edges
        if (
            (u in train_ids and v not in train_ids)
            or (v in train_ids and u not in train_ids)
            or (u in nearby_ids and v in regime_ids)
            or (v in nearby_ids and u in regime_ids)
        )
    ]
    assert len(cross_edges) == 0, f"Fuga espacial detectada: {cross_edges}"
    print("Verificación geométrica OK: 0 pares solapados entre train, PUB-Nearby y PUB-Regime.")

    print(
        f"Partición final -> Train/Seen: {len(df_train)} ({df_train['comp_id'].nunique()} comps) | "
        f"PUB-Nearby: {len(df_nearby)} ({df_nearby['comp_id'].nunique()} comps) | "
        f"PUB-Regime (Norte): {len(df_regime)} ({df_regime['comp_id'].nunique()} comps)"
    )
    print("Estratos Train:", df_train["stratum"].value_counts().sort_index().to_dict())
    print("Estratos PUB-Nearby:", df_nearby["stratum"].value_counts().sort_index().to_dict())

    # Guardar tablas de cuencas y atributos estáticos
    meta_cols = ["gauge_id", "comp_id", "federal_state", "stratum"] + STATIC_COLS
    df_train.sort_values("gauge_id")[meta_cols].to_csv(
        PROCESSED_DIR / "basins_pub642_train.csv", index=False
    )
    df_nearby.sort_values("gauge_id")[meta_cols].to_csv(
        PROCESSED_DIR / "basins_pub642_nearby.csv", index=False
    )
    df_regime.sort_values("gauge_id")[meta_cols].to_csv(
        PROCESSED_DIR / "basins_pub642_regime.csv", index=False
    )
    cand.sort_values("gauge_id")[["gauge_id"] + STATIC_COLS].to_csv(
        PROCESSED_DIR / "static_attributes_pub642.csv", index=False
    )

    # Extraer series faltantes del .zip
    all_ids = sorted(cand["gauge_id"].tolist())
    extracted = 0
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for gid in all_ids:
            route = f"CAMELS-DE-1h/timeseries/CAMELS_DE_1h_hydromet_timeseries_{gid}.csv"
            target = Path("data/raw") / route
            if not target.exists():
                zf.extract(route, path=Path("data/raw"))
                extracted += 1
    print(f"Series nuevas extraídas del .zip: {extracted}")

    # Guardar en binario compacto float32 (.npz) y acumular estadísticos SOLO en train (2001–2015)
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

        x_all = df_h[DYN_COLS].to_numpy(dtype=np.float32)
        y_all = df_h[TARGET_COL].to_numpy(dtype=np.float32)
        dates_ns = df_h.index.as_unit("ns").asi8.astype(np.int64)
        np.savez(PUB_DIR / f"{gid}.npz", x_dyn=x_all, y=y_all, dates_ns=dates_ns)

        if gid in train_ids:
            df_tr = df_h.loc[DATE_START:TRAIN_END]
            x_tr = df_tr[DYN_COLS].to_numpy(dtype=np.float64)
            valid_x = np.isfinite(x_tr)
            sum_dyn += np.where(valid_x, x_tr, 0.0).sum(axis=0)
            sum_sq_dyn += np.where(valid_x, x_tr ** 2, 0.0).sum(axis=0)
            count_dyn += valid_x.sum(axis=0)

            y_tr = df_tr[TARGET_COL].to_numpy(dtype=np.float64)
            basin_std[gid] = float(np.nanstd(y_tr, ddof=1))

        if idx % 100 == 0 or idx == len(all_ids):
            print(f"  Procesadas {idx}/{len(all_ids)} cuencas (última: {gid}, {len(df_h)} h)")

    mean_dyn_arr = sum_dyn / count_dyn
    std_dyn_arr = np.sqrt(sum_sq_dyn / count_dyn - mean_dyn_arr ** 2)

    dyn_mean = {col: float(mean_dyn_arr[i]) for i, col in enumerate(DYN_COLS)}
    dyn_std = {col: float(std_dyn_arr[i]) for i, col in enumerate(DYN_COLS)}
    stat_mean = {col: float(df_train[col].mean()) for col in STATIC_COLS}
    stat_std = {col: float(df_train[col].std()) for col in STATIC_COLS}

    for d in (dyn_std, stat_std, basin_std):
        assert all(np.isfinite(v) and v > 0 for v in d.values())

    stats = {
        "resolution": "hourly",
        "experiment_group": "pub_642",
        "splits": {
            "train": ["2001-01-01", "2015-12-31"],
            "val": ["2016-01-01", "2018-12-31"],
            "test": ["2019-01-01", "2024-12-31"],
        },
        "overlap_threshold": OVERLAP_THRESHOLD,
        "n_total_basins": len(cand),
        "n_train_basins": len(df_train),
        "n_nearby_basins": len(df_nearby),
        "n_regime_basins": len(df_regime),
        "dyn_cols": DYN_COLS,
        "static_cols": STATIC_COLS,
        "target_col": TARGET_COL,
        "dyn_mean": dyn_mean,
        "dyn_std": dyn_std,
        "stat_mean": stat_mean,
        "stat_std": stat_std,
        "basin_std": basin_std,
    }
    stats_path = PROCESSED_DIR / "scaler_stats_pub642.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"Estadísticos guardados en {stats_path}")


if __name__ == "__main__":
    main()
