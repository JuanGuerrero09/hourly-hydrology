"""Dataset de ventanas many-to-one para modelación lluvia-escorrentía regional.

Cada ejemplo es una ventana de `seq_len` pasos meteorológicos que termina en el paso `t`
(inclusive) y cuyo objetivo es el caudal observado en `t`.

Convenciones (ver AGENTS.md y EXPERIMENTS.md):
- z-score de X_dyn y X_stat con estadísticos de `scaler_stats.json` (calculados solo en train).
- El target Y se deja en unidades físicas (no se normaliza).
- Nunca se rellena Y con ceros: las ventanas con Y = NaN se descartan.
- Las ventanas pueden empezar antes del inicio del split (warm-up); solo el día objetivo `t`
  debe caer dentro del split.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# Particiones temporales estrictas (fecha del día objetivo, ambos extremos incluidos)
SPLITS: dict[str, tuple[str, str]] = {
    "train": ("2001-01-01", "2010-12-31"),
    "val": ("2011-01-01", "2013-12-31"),
    "test": ("2014-01-01", "2018-12-31"),
}


class HydroDataset(Dataset):
    """Dataset de ventanas [L, D_dyn] -> caudal del último día, para un split dado."""

    def __init__(
        self,
        daily_dir: Path,
        static_path: Path,
        stats_path: Path,
        split: str,
        seq_len: int = 365,
        gauge_ids: list[str] | None = None,
    ) -> None:
        """Carga las series, normaliza y construye el índice de ventanas válidas.

        Args:
            daily_dir: Carpeta con `<gauge_id>.csv` diarios (índice `date`, 2001-2018).
            static_path: CSV con `gauge_id` + atributos estáticos (una fila por cuenca).
            stats_path: `scaler_stats.json` con medias, desviaciones y `basin_std`.
            split: "train", "val" o "test".
            seq_len: Longitud de la ventana L (365 en diario, 336 o 168 en horario).
        """
        super().__init__()
        # TODO 1: Valida `split in SPLITS` y guarda `self.seq_len`.
        # Carga `scaler_stats.json` con `json.load` y guarda `dyn_cols`, `static_cols`,
        # `target_col`, y los diccionarios de media/desviación.
        assert split in SPLITS, f"Split inválido: {split}"
        self.seq_len = seq_len
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
        dyn_cols = stats["dyn_cols"]
        static_cols = stats["static_cols"]
        target_col = stats["target_col"]
        dyn_mean = stats["dyn_mean"]
        dyn_std = stats["dyn_std"]
        stat_mean = stats["stat_mean"]
        stat_std = stats["stat_std"]
        basin_std = stats["basin_std"]
        # Atributos estáticos normalizados con z-score -> [N_basins, D_stat]
        stat_mean_arr = np.array([stat_mean[c] for c in static_cols], dtype=np.float32)
        stat_std_arr = np.array([stat_std[c] for c in static_cols], dtype=np.float32)

        df_static = pd.read_csv(static_path, index_col="gauge_id")
        if gauge_ids is not None:
            df_static = df_static.loc[gauge_ids]
        raw_stat = df_static[static_cols].to_numpy(dtype=np.float32)
        norm_stat = (raw_stat - stat_mean_arr) / stat_std_arr

        # Vectores de media/std dinámicos y rango de fechas del split (incluye todo el último día en horario)
        dyn_mean_arr = np.array([dyn_mean[c] for c in dyn_cols], dtype=np.float32)
        dyn_std_arr = np.array([dyn_std[c] for c in dyn_cols], dtype=np.float32)
        start_str, end_str = SPLITS[split]
        start_date = pd.Timestamp(start_str)
        end_exclusive = pd.Timestamp(end_str) + pd.Timedelta(days=1)

        self.x_stat: dict[str, np.ndarray] = {}
        self.x_dyn: dict[str, np.ndarray] = {}
        self.y: dict[str, np.ndarray] = {}
        self.basin_std: dict[str, float] = {}
        self.dates: dict[str, pd.DatetimeIndex] = {}
        self.samples: list[tuple[str, int]] = []

        # Un solo bucle por cuenca: estáticos, series dinámicas y ventanas válidas vectorizadas
        for gid, row in zip(df_static.index, norm_stat):
            self.x_stat[gid] = row

            df = pd.read_csv(
                daily_dir / f"{gid}.csv", parse_dates=["date"], index_col="date"
            )
            # X_dyn normalizado [T, D_dyn] y target Y crudo en unidades físicas [T]
            x_arr = (
                df[dyn_cols].to_numpy(dtype=np.float32) - dyn_mean_arr
            ) / dyn_std_arr
            y_arr = df[target_col].to_numpy(dtype=np.float32)

            self.x_dyn[gid] = x_arr
            self.y[gid] = y_arr
            self.basin_std[gid] = float(basin_std[gid])
            self.dates[gid] = pd.DatetimeIndex(df.index)

            if len(df) < self.seq_len:
                continue

            # Filtro vectorizado O(T) con suma acumulada (clave para series horarias de ~157k pasos)
            dates_idx = self.dates[gid]
            in_split = (dates_idx >= start_date) & (dates_idx < end_exclusive)
            row_has_nan = np.isnan(x_arr).any(axis=1).astype(np.int32)
            csum = np.concatenate(([0], np.cumsum(row_has_nan)))  # [T + 1]

            t_idx = np.arange(self.seq_len - 1, len(df))
            win_nans = csum[t_idx + 1] - csum[t_idx + 1 - self.seq_len]
            valid_mask = in_split[t_idx] & ~np.isnan(y_arr[t_idx]) & (win_nans == 0)
            self.samples.extend((gid, int(t)) for t in t_idx[valid_mask])

    def __len__(self) -> int:
        """Número total de ventanas válidas en este split."""
        return len(self.samples)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Devuelve una ventana (x_dyn, x_stat, y, s_b), todos en torch.float32.

        Returns:
            x_dyn: [L, D_dyn] (normalizado), x_stat: [D_stat] (normalizado),
            y: [] (escalar, mm/d o mm/h), s_b: [] (escalar).
        """
        gid, t = self.samples[idx]
        x_win = self.x_dyn[gid][t - self.seq_len + 1 : t + 1]  # [L, D_dyn]
        x_stat = self.x_stat[gid]                              # [D_stat]
        y_val = self.y[gid][t]                                 # escalar (mm/d o mm/h)
        s_b = self.basin_std[gid]                              # escalar

        return (
            torch.from_numpy(x_win),
            torch.from_numpy(x_stat),
            torch.tensor(y_val, dtype=torch.float32),
            torch.tensor(s_b, dtype=torch.float32),
        )

    def get_sample_info(self, idx: int) -> tuple[str, pd.Timestamp]:
        """Devuelve (gauge_id, fecha del día objetivo) de la ventana `idx` (para tests y análisis)."""
        gid, t = self.samples[idx]
        return gid, self.dates[gid][t]
