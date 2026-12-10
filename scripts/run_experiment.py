"""Punto de entrada único para lanzar cualquier experimento desde un YAML (local o Colab GPU).

Uso:
    uv run python scripts/run_experiment.py --config configs/e1_lstm_daily.yaml
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import yaml

from hourly_hydrology.data.dataset import HydroDataset
from hourly_hydrology.models.ealstm import HydrologyEALSTM
from hourly_hydrology.models.lstm import HydrologyLSTM
from hourly_hydrology.train import TrainConfig, fit


def build_model(cfg: dict) -> torch.nn.Module:
    model_type = cfg["model"]
    if model_type == "lstm":
        return HydrologyLSTM(
            dyn_dim=cfg["dyn_dim"],
            stat_dim=cfg["stat_dim"] if cfg["use_static"] else 0,
            hidden_size=cfg["hidden_size"],
            dropout=cfg["dropout"],
        )
    if model_type == "ealstm":
        model = HydrologyEALSTM(
            dyn_dim=cfg["dyn_dim"],
            stat_dim=cfg["stat_dim"],
            hidden_size=cfg["hidden_size"],
            dropout=cfg["dropout"],
        )
        # return torch.jit.script(model)
        return model
    raise ValueError(f"Modelo desconocido: {model_type}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entrenar experimento hidrológico regional."
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="Ruta al archivo YAML."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="Override opcional de output_dir."
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    output_dir = args.output_dir or Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = cfg["data"]
    train_ds = HydroDataset(
        daily_dir=Path(data_cfg["daily_dir"]),
        static_path=Path(data_cfg["static_path"]),
        stats_path=Path(data_cfg["stats_path"]),
        split="train",
        seq_len=cfg["seq_len"],
    )
    val_ds = HydroDataset(
        daily_dir=Path(data_cfg["daily_dir"]),
        static_path=Path(data_cfg["static_path"]),
        stats_path=Path(data_cfg["stats_path"]),
        split="val",
        seq_len=cfg["seq_len"],
    )
    print(
        f"[{cfg['experiment_id']}] Ventanas -> train: {len(train_ds)} | val: {len(val_ds)}"
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=2,
        pin_memory=pin_memory,
    )

    model = build_model(cfg)
    lr_schedule = {int(k): float(v) for k, v in (cfg.get("lr_schedule") or {}).items()}
    train_cfg = TrainConfig(
        epochs=cfg["epochs"],
        lr=cfg["lr"],
        lr_schedule=lr_schedule,
        patience=cfg["patience"],
        grad_clip=cfg["grad_clip"],
        loss_name=cfg["loss"],
        nse_eps=float(cfg.get("nse_eps", 0.1)),
        use_static=cfg["use_static"],
        checkpoint_every=cfg["checkpoint_every"],
        seed=cfg["seed"],
    )

    history = fit(model, train_loader, val_loader, train_cfg, output_dir)

    with open(output_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Entrenamiento finalizado. Artefactos guardados en {output_dir}")


if __name__ == "__main__":
    main()
