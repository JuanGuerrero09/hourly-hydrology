"""Bucle de entrenamiento, validación, early stopping y checkpoints (CPU / GPU).

Cumple las reglas estrictas de AGENTS.md y EXPERIMENTS.md:
- Semilla fija (`seed=42`) en random, numpy y torch.
- Precisión `torch.float32` y gradient clipping (`max_norm=1.0`).
- Soporte para pérdidas `nse_star` y `mse`, y modelos con o sin atributos estáticos (E2).
- Guardado de `best_model.pt` según pérdida de validación y `last_checkpoint.pt` cada 5 épocas.
"""

from dataclasses import dataclass
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from hourly_hydrology.losses import (
    cross_timescale_consistency_loss,
    masked_mse_loss,
    nse_star_loss,
)


def set_seed(seed: int = 42) -> None:
    """Fija semillas en Python, NumPy y PyTorch para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    """Hiperparámetros de entrenamiento para un experimento."""

    epochs: int = 30
    lr: float = 1e-3
    lr_schedule: dict[int, float] | None = None  # ej. {15: 5e-4, 25: 1e-4}
    patience: int = 6
    grad_clip: float = 1.0
    loss_name: str = "nse_star"  # "nse_star" o "mse"
    nse_eps: float = 0.1         # 0.1 en diario (mm/d); ~0.005 en horario (mm/h)
    use_static: bool = True      # False únicamente en E2
    predict_daily: bool = False  # True en MTS-LSTM multi-escala (E7c)
    daily_loss_weight: float = 0.5
    consistency_weight: float = 0.1
    checkpoint_every: int = 5
    max_batches_per_epoch: int | None = None
    max_val_batches: int | None = None
    resume: bool = True          # Reanuda desde last_checkpoint.pt si existe
    seed: int = 42


def _compute_loss(
    loss_name: str,
    y_hat: torch.Tensor,
    y: torch.Tensor,
    s_b: torch.Tensor,
    nse_eps: float = 0.1,
) -> torch.Tensor:
    if loss_name == "nse_star":
        return nse_star_loss(y_hat, y, s_b, eps=nse_eps)
    if loss_name == "mse":
        return masked_mse_loss(y_hat, y)
    raise ValueError(f"Pérdida desconocida: {loss_name}")


def _forward_batch(
    model: nn.Module,
    x_dyn: torch.Tensor,
    x_stat: torch.Tensor,
    use_static: bool,
) -> torch.Tensor:
    if use_static:
        return model(x_dyn, x_stat)
    return model(x_dyn, None)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_name: str,
    use_static: bool,
    grad_clip: float,
    nse_eps: float = 0.1,
    predict_daily: bool = False,
    daily_loss_weight: float = 0.5,
    consistency_weight: float = 0.1,
    max_batches: int | None = None,
) -> float:
    """Ejecuta una época de entrenamiento (completa o acotada a max_batches) y devuelve la pérdida media."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        x_dyn = batch[0].to(device)    # [B, L, D_dyn]
        x_stat = batch[1].to(device)   # [B, D_stat]
        y = batch[2].to(device)        # [B]
        s_b = batch[3].to(device)      # [B]

        optimizer.zero_grad()
        if predict_daily:
            y_daily_obs = batch[4].to(device)  # [B] (media observada 24h en mm/h)
            y_h, y_d, y_h_24 = model(x_dyn, x_stat, return_hourly_24=True)
            loss_h = _compute_loss(loss_name, y_h, y, s_b, nse_eps=nse_eps)
            loss_d = _compute_loss(loss_name, y_d, y_daily_obs, s_b, nse_eps=nse_eps)
            loss_cons = cross_timescale_consistency_loss(y_h_24, y_d, mode="mean")
            loss = loss_h + daily_loss_weight * loss_d + consistency_weight * loss_cons
        else:
            y_hat = _forward_batch(model, x_dyn, x_stat, use_static)  # [B]
            loss = _compute_loss(loss_name, y_hat, y, s_b, nse_eps=nse_eps)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        total_loss += float(loss.item())
        n_batches += 1
        if max_batches is not None and n_batches >= max_batches:
            break

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_name: str,
    use_static: bool,
    nse_eps: float = 0.1,
    predict_daily: bool = False,
    max_batches: int | None = None,
) -> float:
    """Evalúa la pérdida media (en escala horaria) en `val` o `test` sin gradientes."""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        x_dyn = batch[0].to(device)    # [B, L, D_dyn]
        x_stat = batch[1].to(device)   # [B, D_stat]
        y = batch[2].to(device)        # [B]
        s_b = batch[3].to(device)      # [B]

        if predict_daily:
            y_hat, _ = model(x_dyn, x_stat)  # [B] (comparamos val_loss horario)
        else:
            y_hat = _forward_batch(model, x_dyn, x_stat, use_static)  # [B]
        loss = _compute_loss(loss_name, y_hat, y, s_b, nse_eps=nse_eps)
        total_loss += float(loss.item())
        n_batches += 1
        if max_batches is not None and n_batches >= max_batches:
            break

    return total_loss / max(n_batches, 1)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainConfig,
    output_dir: Path,
    device: torch.device | None = None,
) -> dict[str, list[float]]:
    """Entrena el modelo con early stopping, schedule de lr y guardado de checkpoints."""
    set_seed(cfg.seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    best_val_loss = float("inf")
    epochs_no_improve = 0
    start_epoch = 1
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "lr": [], "epoch_time_s": []}

    last_ckpt_path = output_dir / "last_checkpoint.pt"
    if cfg.resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        if "history" in ckpt:
            history = ckpt["history"]
        print(
            f"Reanudando desde época {start_epoch}/{cfg.epochs} "
            f"(best_val_loss={best_val_loss:.4f}, no_improve={epochs_no_improve})"
        )

    print(f"Entrenando en dispositivo: {device} | pérdida: {cfg.loss_name}")
    for epoch in range(start_epoch, cfg.epochs + 1):
        # Actualizar learning rate si corresponde a esta época
        if cfg.lr_schedule and epoch in cfg.lr_schedule:
            new_lr = cfg.lr_schedule[epoch]
            for group in optimizer.param_groups:
                group["lr"] = new_lr

        current_lr = float(optimizer.param_groups[0]["lr"])
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device,
            cfg.loss_name, cfg.use_static, cfg.grad_clip,
            nse_eps=cfg.nse_eps,
            predict_daily=cfg.predict_daily,
            daily_loss_weight=cfg.daily_loss_weight,
            consistency_weight=cfg.consistency_weight,
            max_batches=cfg.max_batches_per_epoch,
        )
        val_loss = evaluate_loss(
            model, val_loader, device, cfg.loss_name, cfg.use_static,
            nse_eps=cfg.nse_eps,
            predict_daily=cfg.predict_daily,
            max_batches=cfg.max_val_batches,
        )
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(current_lr)
        history.setdefault("epoch_time_s", []).append(round(elapsed, 2))

        print(
            f"Epoch {epoch:02d}/{cfg.epochs} | lr={current_lr:.1e} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | {elapsed:.1f}s"
        )

        # Guardar mejor modelo según pérdida de validación
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                },
                output_dir / "best_model.pt",
            )
        else:
            epochs_no_improve += 1

        # Checkpoint periódico cada N épocas (tolerancia a desconexiones en Colab)
        if epoch % cfg.checkpoint_every == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "best_val_loss": best_val_loss,
                    "epochs_no_improve": epochs_no_improve,
                    "history": history,
                },
                last_ckpt_path,
            )

        if epochs_no_improve >= cfg.patience:
            print(f"Early stopping en época {epoch} (sin mejora en {cfg.patience} épocas).")
            break

    return history
