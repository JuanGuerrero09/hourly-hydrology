"""Genera un mapa limpio de Alemania con las 642 cuencas del experimento PUB-642.

Usa los polígonos oficiales de `CAMELS_DE_1h_catchments.gpkg` (EPSG:3035) sin requerir geopandas:
- Fondo sutil: silueta de las 1,611 cuencas de CAMELS-DE-1h.
- Capas principales:
  1. Seen-Temporal (530 cuencas)
  2. PUB-Nearby (68 cuencas, mismo régimen, 0 % solapamiento)
  3. PUB-Regime (44 cuencas, Llanuras del Norte, elev < 200 m)
"""

from pathlib import Path
import sqlite3
import struct

from matplotlib.collections import PatchCollection
from matplotlib.patches import Patch, Polygon
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw/CAMELS-DE-1h")
GPKG_PATH = RAW_DIR / "CAMELS_DE_1h_catchment_boundaries/catchments/CAMELS_DE_1h_catchments.gpkg"
PROCESSED_DIR = Path("data/processed")
OUT_PATH = Path("outputs/fig_pub642_germany_map.png")


def parse_gpkg_wkb_rings(blob: bytes) -> list[np.ndarray]:
    flags = blob[3]
    env_ind = (flags >> 1) & 0x07
    env_sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
    off = 8 + env_sizes[env_ind]
    rings: list[np.ndarray] = []

    def read_geom(pos: int) -> int:
        bo = "<" if blob[pos] == 1 else ">"
        gtype = struct.unpack_from(bo + "I", blob, pos + 1)[0] & 0xFF
        pos += 5
        if gtype == 3:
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
        elif gtype == 6:
            ngeoms = struct.unpack_from(bo + "I", blob, pos)[0]
            pos += 4
            for _ in range(ngeoms):
                pos = read_geom(pos)
        return pos

    read_geom(off)
    return rings


def main() -> None:
    seen_ids = set(pd.read_csv(PROCESSED_DIR / "basins_pub642_train.csv")["gauge_id"])
    nearby_ids = set(pd.read_csv(PROCESSED_DIR / "basins_pub642_nearby.csv")["gauge_id"])
    regime_ids = set(pd.read_csv(PROCESSED_DIR / "basins_pub642_regime.csv")["gauge_id"])

    bg_patches: list[Polygon] = []
    seen_patches: list[Polygon] = []
    nearby_patches: list[Polygon] = []
    regime_patches: list[Polygon] = []

    all_x, all_y = [], []

    con = sqlite3.connect(GPKG_PATH)
    for gid, blob in con.execute("SELECT gauge_id, geom FROM CAMELS_DE_1h_catchments"):
        if blob is None:
            continue
        rings = parse_gpkg_wkb_rings(blob)
        for ring in rings:
            # Convertir metros (EPSG:3035) a km para ejes limpios
            pts_km = ring / 1000.0
            # Submuestrear anillos muy densos solo para render rápido sin perder forma
            if len(pts_km) > 400:
                step = max(1, len(pts_km) // 400)
                pts_km = pts_km[::step]
            all_x.append(pts_km[:, 0])
            all_y.append(pts_km[:, 1])
            poly = Polygon(pts_km, closed=True)
            if gid in regime_ids:
                regime_patches.append(poly)
            elif gid in nearby_ids:
                nearby_patches.append(poly)
            elif gid in seen_ids:
                seen_patches.append(poly)
            else:
                bg_patches.append(poly)
    con.close()

    xmin = min(a.min() for a in all_x) - 25
    xmax = max(a.max() for a in all_x) + 25
    ymin = min(a.min() for a in all_y) - 25
    ymax = max(a.max() for a in all_y) + 25

    fig, ax = plt.subplots(figsize=(8.2, 9.6), dpi=220)
    ax.set_facecolor("#f8f9fa")

    # 1. Silueta de fondo (resto de cuencas CAMELS-DE-1h)
    ax.add_collection(
        PatchCollection(
            bg_patches, facecolor="#e9ecef", edgecolor="#ced4da", linewidth=0.25, alpha=0.85, zorder=1
        )
    )
    # 2. Seen-Temporal (530)
    ax.add_collection(
        PatchCollection(
            seen_patches, facecolor="#3b7ea1", edgecolor="#1d3557", linewidth=0.35, alpha=0.78, zorder=2
        )
    )
    # 3. PUB-Nearby (68)
    ax.add_collection(
        PatchCollection(
            nearby_patches, facecolor="#f4a261", edgecolor="#8c3b00", linewidth=0.6, alpha=0.92, zorder=3
        )
    )
    # 4. PUB-Regime: Northern Lowlands (44)
    ax.add_collection(
        PatchCollection(
            regime_patches, facecolor="#d62828", edgecolor="#590d22", linewidth=0.65, alpha=0.92, zorder=4
        )
    )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")

    # Barra de escala de 100 km
    sb_x0 = xmin + 35
    sb_y0 = ymin + 35
    ax.plot([sb_x0, sb_x0 + 100], [sb_y0, sb_y0], color="#212529", lw=2.5, zorder=5)
    ax.plot([sb_x0, sb_x0], [sb_y0 - 6, sb_y0 + 6], color="#212529", lw=1.5, zorder=5)
    ax.plot([sb_x0 + 100, sb_x0 + 100], [sb_y0 - 6, sb_y0 + 6], color="#212529", lw=1.5, zorder=5)
    ax.text(sb_x0 + 50, sb_y0 + 12, "100 km", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#212529")

    # Flecha norte simple
    nx, ny = xmax - 45, ymax - 75
    ax.annotate(
        "N",
        xy=(nx, ny + 38),
        xytext=(nx, ny),
        arrowprops=dict(arrowstyle="-|>", color="#212529", lw=1.8),
        ha="center",
        va="top",
        fontsize=10,
        fontweight="bold",
        color="#212529",
    )

    legend_handles = [
        Patch(facecolor="#3b7ea1", edgecolor="#1d3557", label=f"Seen-Temporal / Train (n = {len(seen_ids)})"),
        Patch(facecolor="#f4a261", edgecolor="#8c3b00", label=f"PUB-Nearby, same regime, 0% overlap (n = {len(nearby_ids)})"),
        Patch(facecolor="#d62828", edgecolor="#590d22", label=f"PUB-Regime, Northern Lowlands <200 m (n = {len(regime_ids)})"),
        Patch(facecolor="#e9ecef", edgecolor="#ced4da", label="Other CAMELS-DE-1h catchments (excluded)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#adb5bd",
        fontsize=8.5,
        framealpha=0.95,
    )

    ax.set_title(
        "PUB-642 Spatial Partition across Germany (CAMELS-DE-1h, 50–500 km²)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
        color="#111111",
    )
    ax.set_xlabel("ETRS89-LAEA Easting (km)", fontsize=9.5, color="#343a40")
    ax.set_ylabel("ETRS89-LAEA Northing (km)", fontsize=9.5, color="#343a40")
    ax.tick_params(labelsize=8.5, colors="#495057")
    ax.grid(True, linestyle="--", linewidth=0.4, color="#ced4da", alpha=0.7)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Mapa guardado en {OUT_PATH}")


if __name__ == "__main__":
    main()
