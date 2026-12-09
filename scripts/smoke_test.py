"""Smoke test local en CPU (Regla de oro de AGENTS.md antes de subir a Colab GPU).

Verifica con 2 cuencas reales y 2 épocas en CPU:
1. Carga de HydroDataset (train y val) y DataLoader.
2. Entrenamiento de HydrologyLSTM (E1) y HydrologyEALSTM (E1b) con pérdida NSE*.
3. Que todas las pérdidas sean finitas y se guarde `best_model.pt`.
"""

import math
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from hourly_hydrology.data.dataset import HydroDataset
from hourly_hydrology.models.ealstm import HydrologyEALSTM
from hourly_hydrology.models.lstm import HydrologyLSTM
from hourly_hydrology.train import TrainConfig, fit


def main() -> None:
    processed = Path("data/processed")
    daily_dir = processed / "daily"
    static_path = processed / "static_attributes_100.csv"
    stats_path = processed / "scaler_stats.json"

    # Tomamos solo 2 cuencas reales para que el smoke test en CPU tarde pocos segundos
    basins = pd.read_csv(static_path)["gauge_id"].tolist()[:2]
    print(f"Smoke test en CPU con 2 cuencas reales: {basins}")

    train_ds = HydroDataset(
        daily_dir, static_path, stats_path, split="train", seq_len=365, gauge_ids=basins
    )
    val_ds = HydroDataset(
        daily_dir, static_path, stats_path, split="val", seq_len=365, gauge_ids=basins
    )
    print(f"Ventanas -> train: {len(train_ds)} | val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    cfg = TrainConfig(
        epochs=2,
        lr=1e-3,
        patience=5,
        loss_name="nse_star",
        use_static=True,
        checkpoint_every=2,
        seed=42,
    )
    device = torch.device("cpu")

    # 1) Smoke test LSTM estándar (E1)
    print("\n--- Smoke test 1/2: HydrologyLSTM ---")
    lstm = HydrologyLSTM(dyn_dim=4, stat_dim=12, hidden_size=64, dropout=0.4)
    hist_lstm = fit(lstm, train_loader, val_loader, cfg, Path("outputs/smoke_lstm"), device)
    assert all(math.isfinite(v) for v in hist_lstm["train_loss"] + hist_lstm["val_loss"])
    assert (Path("outputs/smoke_lstm/best_model.pt")).exists()

    # 2) Smoke test EA-LSTM (E1b)
    print("\n--- Smoke test 2/2: HydrologyEALSTM ---")
    ealstm = HydrologyEALSTM(dyn_dim=4, stat_dim=12, hidden_size=64, dropout=0.4)
    hist_ea = fit(ealstm, train_loader, val_loader, cfg, Path("outputs/smoke_ealstm"), device)
    assert all(math.isfinite(v) for v in hist_ea["train_loss"] + hist_ea["val_loss"])
    assert (Path("outputs/smoke_ealstm/best_model.pt")).exists()

    print("\nSMOKE TEST SUPERADO: dimensiones, gradientes, loss finito y checkpoints OK.")


if __name__ == "__main__":
    main()
