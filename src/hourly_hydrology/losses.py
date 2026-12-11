"""Funciones de pérdida para modelación hidrológica regional (NSE* y MSE enmascarado)."""

import torch


def nse_star_loss(
    y_hat: torch.Tensor,
    y: torch.Tensor,
    basin_std: torch.Tensor,
    eps: float = 0.1,
) -> torch.Tensor:
    """Pérdida NSE* normalizada por cuenca (Kratzert et al., 2019), ignorando NaN en `y`.

    Args:
        y_hat: Predicciones del modelo, shape [B] o [B, 1].
        y: Caudales observados en unidades físicas, shape [B].
        basin_std: Desviación estándar del caudal por cuenca s_b (train), shape [B].
        eps: Constante de estabilidad numérica (0.1 en diario, ~0.005 en horario).
    """
    if y_hat.dim() == 2 and y_hat.shape[-1] == 1:
        y_hat = y_hat.squeeze(-1)  # [B, 1] -> [B]
    assert y_hat.shape == y.shape == basin_std.shape

    valid = ~torch.isnan(y)
    if not valid.any():
        return y_hat.sum() * 0.0

    y_hat_v = y_hat[valid]
    y_v = y[valid]
    std_v = basin_std[valid]
    return torch.mean((y_hat_v - y_v) ** 2 / (std_v + eps) ** 2)


def masked_mse_loss(
    y_hat: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """MSE enmascarado ignorando pasos donde `y` es NaN (usado en E3)."""
    if y_hat.dim() == 2 and y_hat.shape[-1] == 1:
        y_hat = y_hat.squeeze(-1)  # [B, 1] -> [B]
    assert y_hat.shape == y.shape

    valid = ~torch.isnan(y)
    if not valid.any():
        return y_hat.sum() * 0.0

    return torch.mean((y_hat[valid] - y[valid]) ** 2)
