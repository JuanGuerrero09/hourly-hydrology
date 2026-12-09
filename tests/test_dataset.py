"""Pruebas de HydroDataset con datos sintéticos: formas, alineación, splits y NaNs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from hourly_hydrology.data.dataset import SPLITS, HydroDataset

SEQ_LEN = 30
DYN_COLS = ["p", "t", "rad", "hum"]
STATIC_COLS = ["area", "elev"]
DYN_MEAN, DYN_STD = 10.0, 2.0
Y_NAN_DATE = pd.Timestamp("2005-06-01")
X_NAN_DATE = pd.Timestamp("2003-03-03")


@pytest.fixture()
def synthetic_paths(tmp_path: Path) -> dict[str, Path]:
    """Dos cuencas diarias 2001-2018. Valor crudo de la columna k en la posición i: i + k; y = i."""
    daily_dir = tmp_path / "daily"
    daily_dir.mkdir()
    dates = pd.date_range("2001-01-01", "2018-12-31", freq="D", name="date")
    n = len(dates)
    for gid in ("A", "B"):
        df = pd.DataFrame(
            {col: np.arange(n, dtype=float) + k for k, col in enumerate(DYN_COLS)},
            index=dates,
        )
        df["q"] = np.arange(n, dtype=float)
        if gid == "A":
            df.loc[Y_NAN_DATE, "q"] = np.nan
        if gid == "B":
            df.loc[X_NAN_DATE, "t"] = np.nan
        df.to_csv(daily_dir / f"{gid}.csv")

    static_path = tmp_path / "static.csv"
    pd.DataFrame(
        {"gauge_id": ["A", "B"], "area": [100.0, 300.0], "elev": [200.0, 600.0]}
    ).to_csv(static_path, index=False)

    stats_path = tmp_path / "scaler_stats.json"
    stats = {
        "dyn_cols": DYN_COLS,
        "static_cols": STATIC_COLS,
        "target_col": "q",
        "train_period": ["2001-01-01", "2010-12-31"],
        "dyn_mean": {c: DYN_MEAN for c in DYN_COLS},
        "dyn_std": {c: DYN_STD for c in DYN_COLS},
        "stat_mean": {"area": 200.0, "elev": 400.0},
        "stat_std": {"area": 100.0, "elev": 200.0},
        "basin_std": {"A": 1.5, "B": 2.5},
    }
    stats_path.write_text(json.dumps(stats))
    return {"daily_dir": daily_dir, "static_path": static_path, "stats_path": stats_path}


def make_ds(paths: dict[str, Path], split: str) -> HydroDataset:
    return HydroDataset(**paths, split=split, seq_len=SEQ_LEN)


def test_shapes_dtypes_and_finite(synthetic_paths: dict[str, Path]) -> None:
    ds = make_ds(synthetic_paths, "train")
    assert len(ds) > 0
    x_dyn, x_stat, y, s_b = ds[0]
    assert x_dyn.shape == (SEQ_LEN, len(DYN_COLS))
    assert x_stat.shape == (len(STATIC_COLS),)
    assert y.ndim == 0 and s_b.ndim == 0
    for t in (x_dyn, x_stat, y, s_b):
        assert t.dtype == torch.float32
    assert torch.isfinite(x_dyn).all() and torch.isfinite(y)


def test_window_alignment_and_normalization(synthetic_paths: dict[str, Path]) -> None:
    ds = make_ds(synthetic_paths, "train")
    dates = pd.date_range("2001-01-01", "2018-12-31", freq="D")
    for idx in (0, len(ds) // 2, len(ds) - 1):
        gid, date = ds.get_sample_info(idx)
        pos = int(dates.get_loc(date))
        x_dyn, x_stat, y, s_b = ds[idx]
        # El último paso de la ventana es el propio día objetivo (z-score de i + k con k=0)
        assert x_dyn[-1, 0].item() == pytest.approx((pos - DYN_MEAN) / DYN_STD)
        # El primer paso es L - 1 días antes
        assert x_dyn[0, 0].item() == pytest.approx((pos - SEQ_LEN + 1 - DYN_MEAN) / DYN_STD)
        # El target queda en unidades físicas (sin z-score)
        assert y.item() == pytest.approx(float(pos))
        assert s_b.item() == pytest.approx(1.5 if gid == "A" else 2.5)


def test_static_attributes_are_zscored(synthetic_paths: dict[str, Path]) -> None:
    ds = make_ds(synthetic_paths, "train")
    for idx in range(len(ds)):
        gid, _ = ds.get_sample_info(idx)
        x_stat = ds[idx][1]
        expected = [-1.0, -1.0] if gid == "A" else [1.0, 1.0]
        assert x_stat.tolist() == pytest.approx(expected)
        break


def test_split_dates_are_disjoint_and_in_range(synthetic_paths: dict[str, Path]) -> None:
    seen: dict[str, set[pd.Timestamp]] = {}
    for split in ("train", "val", "test"):
        ds = make_ds(synthetic_paths, split)
        start, end = (pd.Timestamp(d) for d in SPLITS[split])
        dates = {ds.get_sample_info(i)[1] for i in range(len(ds))}
        assert dates, f"split {split} vacío"
        assert min(dates) >= start and max(dates) <= end
        seen[split] = dates
    assert not (seen["train"] & seen["val"])
    assert not (seen["val"] & seen["test"])


def test_val_uses_warmup_from_train_period(synthetic_paths: dict[str, Path]) -> None:
    """El primer día de val debe existir como objetivo, con una ventana que usa datos de 2010."""
    ds = make_ds(synthetic_paths, "val")
    first_dates = [ds.get_sample_info(i)[1] for i in range(len(ds))]
    assert pd.Timestamp("2011-01-01") in first_dates
    idx = first_dates.index(pd.Timestamp("2011-01-01"))
    x_dyn = ds[idx][0]
    dates = pd.date_range("2001-01-01", "2018-12-31", freq="D")
    pos = int(dates.get_loc(pd.Timestamp("2011-01-01")))
    assert x_dyn[0, 0].item() == pytest.approx((pos - SEQ_LEN + 1 - DYN_MEAN) / DYN_STD)


def test_train_starts_after_first_full_window(synthetic_paths: dict[str, Path]) -> None:
    ds = make_ds(synthetic_paths, "train")
    first = min(ds.get_sample_info(i)[1] for i in range(len(ds)))
    assert first == pd.Timestamp("2001-01-01") + pd.Timedelta(days=SEQ_LEN - 1)


def test_nan_target_is_dropped_not_filled(synthetic_paths: dict[str, Path]) -> None:
    ds = make_ds(synthetic_paths, "train")
    infos = [ds.get_sample_info(i) for i in range(len(ds))]
    assert ("A", Y_NAN_DATE) not in infos
    assert ("B", Y_NAN_DATE) in infos  # la otra cuenca sí tiene ese día


def test_windows_with_nan_inputs_are_dropped(synthetic_paths: dict[str, Path]) -> None:
    ds = make_ds(synthetic_paths, "train")
    window_end = X_NAN_DATE + pd.Timedelta(days=SEQ_LEN - 1)
    for i in range(len(ds)):
        gid, date = ds.get_sample_info(i)
        if gid == "B":
            assert not (X_NAN_DATE <= date <= window_end)
    # y la cuenca A (sin NaN en X) conserva esas fechas
    a_dates = {d for g, d in (ds.get_sample_info(i) for i in range(len(ds))) if g == "A"}
    assert X_NAN_DATE in a_dates


def test_dataloader_batch_shapes(synthetic_paths: dict[str, Path]) -> None:
    ds = make_ds(synthetic_paths, "train")
    loader = DataLoader(ds, batch_size=16, shuffle=True)
    x_dyn, x_stat, y, s_b = next(iter(loader))
    assert x_dyn.shape == (16, SEQ_LEN, len(DYN_COLS))  # [B, L, D_dyn]
    assert x_stat.shape == (16, len(STATIC_COLS))       # [B, D_stat]
    assert y.shape == (16,) and s_b.shape == (16,)      # [B]
