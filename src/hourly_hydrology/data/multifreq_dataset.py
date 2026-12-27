"""Dataset multifrecuencia sobre series horarias (1 año = 8,760 h) para MF-LSTM y MTS-LSTM.

Construye al vuelo secuencias comprimidas de 1 año completo sin duplicar memoria en RAM:
- `mode="mf"` (Acuña Espinoza et al., 2025 / CAMELS-DE-1h):
    24 semanas (4,032 h) + 193 días (4,632 h) + 96 horas = 8,760 h -> tensor [313, D_dyn].
- `mode="mts"` (Gauch et al., 2021):
    351 días (8,424 h) + 336 horas (14 días) = 8,760 h -> tensor [687, D_dyn].
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from hourly_hydrology.data.dataset import SPLITS

TOTAL_HOURS = 8760  # 365 días exactos

# Desglose MF-LSTM (Dolich et al., 2026): 24*168 + 193*24 + 96 = 8,760 h
MF_WEEKLY_STEPS = 24
MF_DAILY_STEPS = 193
MF_HOURLY_STEPS = 96

# Desglose MTS-LSTM (Gauch et al., 2021): 351*24 + 336 = 8,760 h
MTS_DAILY_STEPS = 351
MTS_HOURLY_STEPS = 336


class MultiFreqDataset(Dataset):
    """Dataset horario de 1 año de memoria en formato MF-LSTM [313, D] o MTS-LSTM [687, D]."""

    def __init__(
        self,
        hourly_dir: Path,
        static_path: Path,
        stats_path: Path,
        split: str,
        mode: str = "mf",
        gauge_ids: list[str] | None = None,
        splits: dict[str, tuple[str, str] | list[str]] | None = None,
        return_daily_target: bool = False,
        shared_from: "MultiFreqDataset | None" = None,
    ) -> None:
        super().__init__()
        assert mode in ("mf", "mts"), f"Modo inválido: {mode} (usa 'mf' o 'mts')"
        self.mode = mode
        self.total_hours = TOTAL_HOURS
        self.return_daily_target = return_daily_target

        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)

        active_splits = splits or stats.get("splits") or SPLITS
        assert split in active_splits, f"Split inválido: {split}"

        dyn_cols = stats["dyn_cols"]
        static_cols = stats["static_cols"]
        target_col = stats["target_col"]

        stat_mean = np.array([stats["stat_mean"][c] for c in static_cols], dtype=np.float32)
        stat_std = np.array([stats["stat_std"][c] for c in static_cols], dtype=np.float32)
        dyn_mean = np.array([stats["dyn_mean"][c] for c in dyn_cols], dtype=np.float32)
        dyn_std = np.array([stats["dyn_std"][c] for c in dyn_cols], dtype=np.float32)

        df_static = pd.read_csv(static_path, index_col="gauge_id")
        if gauge_ids is not None:
            df_static = df_static.loc[gauge_ids]
        norm_stat = (df_static[static_cols].to_numpy(dtype=np.float32) - stat_mean) / stat_std

        start_str, end_str = active_splits[split]
        start_date = pd.Timestamp(start_str)
        end_exclusive = pd.Timestamp(end_str) + pd.Timedelta(days=1)

        if shared_from is not None:
            self.x_stat = shared_from.x_stat
            self.x_dyn = shared_from.x_dyn
            self.y = shared_from.y
            self.basin_std = shared_from.basin_std
            self.dates = shared_from.dates
            self.gid_list = []
            sample_gid_chunks = []
            sample_t_chunks = []
            for gid in df_static.index:
                x_arr = self.x_dyn[gid]
                y_arr = self.y[gid]
                dates_idx = self.dates[gid]
                if len(y_arr) < self.total_hours:
                    continue
                in_split = (dates_idx >= start_date) & (dates_idx < end_exclusive)
                row_has_nan = np.isnan(x_arr).any(axis=1).astype(np.int32)
                csum = np.concatenate(([0], np.cumsum(row_has_nan)))
                t_idx = np.arange(self.total_hours - 1, len(y_arr), dtype=np.int32)
                win_nans = csum[t_idx + 1] - csum[t_idx + 1 - self.total_hours]
                valid_mask = in_split[t_idx] & ~np.isnan(y_arr[t_idx]) & (win_nans == 0)
                valid_t = t_idx[valid_mask]
                if len(valid_t) > 0:
                    gid_i = len(self.gid_list)
                    self.gid_list.append(gid)
                    sample_gid_chunks.append(np.full(len(valid_t), gid_i, dtype=np.int32))
                    sample_t_chunks.append(valid_t)
        else:
            self.x_stat: dict[str, np.ndarray] = {}
            self.x_dyn: dict[str, np.ndarray] = {}
            self.y: dict[str, np.ndarray] = {}
            self.basin_std: dict[str, float] = {}
            self.dates: dict[str, pd.DatetimeIndex] = {}
            self.gid_list: list[str] = []
            sample_gid_chunks: list[np.ndarray] = []
            sample_t_chunks: list[np.ndarray] = []

            for gid, row in zip(df_static.index, norm_stat):
                self.x_stat[gid] = row

                npz_path = hourly_dir / f"{gid}.npz"
                if npz_path.exists():
                    with np.load(npz_path) as data:
                        raw_x = data["x_dyn"].astype(np.float32, copy=False)
                        y_arr = data["y"].astype(np.float32, copy=False)
                        raw_ts = data["dates_ns"]
                        ts_unit = "ns" if int(raw_ts[-1]) > 10**16 else "us"
                        dates_idx = pd.DatetimeIndex(pd.to_datetime(raw_ts, unit=ts_unit))
                    x_arr = (raw_x - dyn_mean) / dyn_std
                else:
                    df = pd.read_csv(
                        hourly_dir / f"{gid}.csv", parse_dates=["date"], index_col="date"
                    )
                    x_arr = (df[dyn_cols].to_numpy(dtype=np.float32) - dyn_mean) / dyn_std
                    y_arr = df[target_col].to_numpy(dtype=np.float32)
                    dates_idx = pd.DatetimeIndex(df.index)

                self.x_dyn[gid] = x_arr
                self.y[gid] = y_arr
                # En cuencas no vistas (spatial split test), `gid` no existe en basin_std de train
                self.basin_std[gid] = float(stats["basin_std"].get(gid, 1.0))
                self.dates[gid] = dates_idx

                if len(y_arr) < self.total_hours:
                    continue

                in_split = (dates_idx >= start_date) & (dates_idx < end_exclusive)
                row_has_nan = np.isnan(x_arr).any(axis=1).astype(np.int32)
                csum = np.concatenate(([0], np.cumsum(row_has_nan)))

                t_idx = np.arange(self.total_hours - 1, len(y_arr), dtype=np.int32)
                win_nans = csum[t_idx + 1] - csum[t_idx + 1 - self.total_hours]
                valid_mask = in_split[t_idx] & ~np.isnan(y_arr[t_idx]) & (win_nans == 0)
                valid_t = t_idx[valid_mask]
                if len(valid_t) > 0:
                    gid_i = len(self.gid_list)
                    self.gid_list.append(gid)
                    sample_gid_chunks.append(np.full(len(valid_t), gid_i, dtype=np.int32))
                    sample_t_chunks.append(valid_t)

        if sample_gid_chunks:
            self._sample_gid_idx = np.concatenate(sample_gid_chunks)
            self._sample_t_idx = np.concatenate(sample_t_chunks)
        else:
            self._sample_gid_idx = np.empty(0, dtype=np.int32)
            self._sample_t_idx = np.empty(0, dtype=np.int32)

    def __len__(self) -> int:
        return int(len(self._sample_t_idx))

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gid = self.gid_list[int(self._sample_gid_idx[idx])]
        t = int(self._sample_t_idx[idx])
        # Ventana completa de 1 año (8,760 h) terminando en t inclusive -> [8760, D_dyn]
        win = self.x_dyn[gid][t - self.total_hours + 1 : t + 1]
        d_dyn = win.shape[1]

        if self.mode == "mf":
            # 24 semanas (4032h) + 193 días (4632h) + 96 horas = 8760h -> [313, D_dyn]
            w_end = MF_WEEKLY_STEPS * 168
            d_end = w_end + MF_DAILY_STEPS * 24
            x_w = win[:w_end].reshape(MF_WEEKLY_STEPS, 168, d_dyn).mean(axis=1)
            x_d = win[w_end:d_end].reshape(MF_DAILY_STEPS, 24, d_dyn).mean(axis=1)
            x_h = win[d_end:]
            x_comp = np.concatenate([x_w, x_d, x_h], axis=0)  # [313, D_dyn]
        else:
            # 351 días (8424h) + 336 horas (14 días) = 8760h -> [687, D_dyn]
            d_end = MTS_DAILY_STEPS * 24
            x_d = win[:d_end].reshape(MTS_DAILY_STEPS, 24, d_dyn).mean(axis=1)
            x_h = win[d_end:]
            x_comp = np.concatenate([x_d, x_h], axis=0)       # [687, D_dyn]

        base_tuple = (
            torch.from_numpy(x_comp),
            torch.from_numpy(self.x_stat[gid]),
            torch.tensor(self.y[gid][t], dtype=torch.float32),
            torch.tensor(self.basin_std[gid], dtype=torch.float32),
        )
        if not self.return_daily_target:
            return base_tuple

        # Promedio observado de las últimas 24 h (Día 365 en mm/h) para supervisar y_daily
        y_last_24 = self.y[gid][t - 23 : t + 1]
        valid_24 = np.isfinite(y_last_24)
        y_daily_obs = float(np.nanmean(y_last_24)) if valid_24.sum() >= 18 else float("nan")
        return (*base_tuple, torch.tensor(y_daily_obs, dtype=torch.float32))

    def get_sample_info(self, idx: int) -> tuple[str, pd.Timestamp]:
        gid = self.gid_list[int(self._sample_gid_idx[idx])]
        t = int(self._sample_t_idx[idx])
        return gid, self.dates[gid][t]
