"""Punto de entrada único para lanzar cualquier experimento desde un YAML (local o Colab GPU).

Uso:
    uv run python scripts/run_experiment.py --config configs/e1_lstm_daily.yaml
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml

from hourly_hydrology.data.dataset import HydroDataset
from hourly_hydrology.data.multifreq_dataset import MultiFreqDataset
from hourly_hydrology.models.ealstm import HydrologyEALSTM
from hourly_hydrology.models.lstm import HydrologyLSTM
from hourly_hydrology.models.mflstm import HydrologyMFLSTM
from hourly_hydrology.models.mtslstm import HydrologyMTSLSTM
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
        return HydrologyEALSTM(
            dyn_dim=cfg["dyn_dim"],
            stat_dim=cfg["stat_dim"],
            hidden_size=cfg["hidden_size"],
            dropout=cfg["dropout"],
        )
    if model_type == "mflstm":
        return HydrologyMFLSTM(
            dyn_dim=cfg["dyn_dim"],
            stat_dim=cfg["stat_dim"],
            hidden_size=cfg["hidden_size"],
            embed_dim=cfg.get("embed_dim", 8),
            dropout=cfg["dropout"],
        )
    if model_type == "mtslstm":
        return HydrologyMTSLSTM(
            dyn_dim=cfg["dyn_dim"],
            stat_dim=cfg["stat_dim"],
            hidden_size=cfg["hidden_size"],
            dropout=cfg["dropout"],
            predict_daily=bool(cfg.get("predict_daily", False)),
        )
    raise ValueError(f"Modelo desconocido: {model_type}")


def build_dataset(
    cfg: dict, split: str, shared_from: MultiFreqDataset | None = None
) -> torch.utils.data.Dataset:
    data_cfg = cfg["data"]
    ds_mode = cfg.get("dataset_mode")
    gauge_ids = None
    if data_cfg.get("gauge_ids_path"):
        gauge_ids = pd.read_csv(data_cfg["gauge_ids_path"])["gauge_id"].tolist()
    if ds_mode in ("mf", "mts"):
        return MultiFreqDataset(
            hourly_dir=Path(data_cfg["daily_dir"]),
            static_path=Path(data_cfg["static_path"]),
            stats_path=Path(data_cfg["stats_path"]),
            split=split,
            mode=ds_mode,
            gauge_ids=gauge_ids,
            splits=data_cfg.get("splits"),
            return_daily_target=bool(cfg.get("predict_daily", False)),
            shared_from=shared_from,
        )
    return HydroDataset(
        daily_dir=Path(data_cfg["daily_dir"]),
        static_path=Path(data_cfg["static_path"]),
        stats_path=Path(data_cfg["stats_path"]),
        split=split,
        seq_len=cfg["seq_len"],
        gauge_ids=gauge_ids,
    )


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
    parser.add_argument(
        "--no-resume", action="store_true", help="Ignorar last_checkpoint.pt y empezar desde época 1."
    )
    parser.add_argument(
        "--num-workers", type=int, default=2, help="Workers del DataLoader (usa 0 en Colab T4 con 12 GB RAM)."
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    output_dir = args.output_dir or Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = build_dataset(cfg, split="train")
    shared = train_ds if isinstance(train_ds, MultiFreqDataset) else None
    val_ds = build_dataset(cfg, split="val", shared_from=shared)
    print(
        f"[{cfg['experiment_id']}] Ventanas -> train: {len(train_ds)} | val: {len(val_ds)}"
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_gen = None
    val_shuffle = False
    if cfg.get("max_val_batches") is not None:
        val_shuffle = True
        val_gen = torch.Generator().manual_seed(int(cfg["seed"]))
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["batch_size"],
        shuffle=val_shuffle,
        generator=val_gen,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{cfg['experiment_id']}] Parámetros entrenables: {n_params:,}")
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
        predict_daily=bool(cfg.get("predict_daily", False)),
        daily_loss_weight=float(cfg.get("daily_loss_weight", 0.5)),
        consistency_weight=float(cfg.get("consistency_weight", 0.1)),
        checkpoint_every=cfg["checkpoint_every"],
        max_batches_per_epoch=cfg.get("max_batches_per_epoch"),
        max_val_batches=cfg.get("max_val_batches"),
        resume=not args.no_resume,
        seed=cfg["seed"],
    )

    history = fit(model, train_loader, val_loader, train_cfg, output_dir)
    history["n_params"] = n_params

    with open(output_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Entrenamiento finalizado. Artefactos guardados en {output_dir}")


if __name__ == "__main__":
    main()
