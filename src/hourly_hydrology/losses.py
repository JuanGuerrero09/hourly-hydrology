"""Funciones de pérdida para modelación hidrológica regional (NSE* y MSE enmascarado).

Convenciones (ver AGENTS.md y EXPERIMENTS.md):
- Las entradas `y_hat`, `y`, `basin_std` se operan en `torch.float32`.
- Nunca rellenar targets `NaN` con 0; enmascarar los pasos inválidos.
- Proteger contra broadcasting silencioso igualando [B, 1] -> [B].
"""

import torch


def nse_star_loss(
    y_hat: torch.Tensor,
    y: torch.Tensor,
    basin_std: torch.Tensor,
    eps: float = 0.1,
) -> torch.Tensor:
    """Calcula la pérdida NSE* normalizada por cuenca (Kratzert et al., 2019).

    Fórmula:
        L = mean( (y_hat_k - y_k)^2 / (s_{b(k)} + eps)^2 )
    calculada únicamente sobre los pasos donde `y_k` no es NaN.

    Args:
        y_hat: Predicciones del modelo, shape [B] o [B, 1].
        y: Caudales observados en unidades físicas, shape [B] (puede contener NaN).
        basin_std: Desviación estándar del caudal de cada cuenca s_b (calculada en train), shape [B].
        eps: Constante de estabilidad numérica para evitar división por cero (default: 0.1).

    Returns:
        Escalar `torch.Tensor` (0D) con la pérdida media del batch.
    """
    # TODO 1: Si y_hat tiene forma [B, 1] (y_hat.ndim == 2 and y_hat.shape[-1] == 1),
    # conviértelo a [B] usando `.squeeze(-1)`.
    #
    if y_hat.dim() == 2 and y_hat.shape[-1] == 1:
        y_hat = y_hat.squeeze(-1)
    # TODO 2: Verifica con `assert` que `y_hat.shape == y.shape == basin_std.shape`.
    #
    assert y_hat.shape == y.shape and y.shape == basin_std.shape
    # TODO 3: Construye la máscara booleana `valid = ~torch.isnan(y)`.
    # Caso borde defensivo: si `not valid.any()`, devuelve `y_hat.sum() * 0.0`.
    valid = ~torch.isnan(y)
    if not valid.any():
        return y_hat.sum() * 0.0
    # TODO 4: Filtra `y_hat`, `y` y `basin_std` con `[valid]` y calcula la pérdida NSE*.
    y_hat = y_hat[valid]
    y = y[valid]
    basin_std = basin_std[valid]

    L = torch.mean((y_hat - y) ** 2 / (basin_std + eps) ** 2)

    return L


def masked_mse_loss(
    y_hat: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """Calcula el error cuadrático medio (MSE) ignorando pasos donde `y` es NaN (usado en E3).

    Args:
        y_hat: Predicciones del modelo, shape [B] o [B, 1].
        y: Caudales observados en unidades físicas, shape [B] (puede contener NaN).

    Returns:
        Escalar `torch.Tensor` (0D) con el MSE medio sobre pasos válidos.
    """
    if y_hat.dim() == 2 and y_hat.shape[-1] == 1:
        y_hat = y_hat.squeeze(-1)
    assert y_hat.shape == y.shape
    # Caso borde defensivo: si `not valid.any()`, devuelve `y_hat.sum() * 0.0`.
    valid = ~torch.isnan(y)
    if not valid.any():
        return y_hat.sum() * 0.0
    # TODO 4: Filtra `y_hat`, `y` y `basin_std` con `[valid]` y calcula la pérdida NSE*.
    y_hat = y_hat[valid]
    y = y[valid]

    L = torch.mean((y_hat - y) ** 2)

    return L

    # TODO 5: Misma lógica de squeeze [B, 1] -> [B], assert de formas, máscara `~torch.isnan(y)`,
    # guarda defensiva si no hay válidos, y promedio de `(y_hat_v - y_v) ** 2`.
