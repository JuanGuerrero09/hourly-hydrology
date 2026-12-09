"""Pruebas unitarias de dimensiones, enmascarado de NaN y gradientes para losses.py."""

import pytest
import torch

from hourly_hydrology.losses import masked_mse_loss, nse_star_loss


def test_nse_star_exact_value_and_shape() -> None:
    y_hat = torch.tensor([[2.0], [4.0]], dtype=torch.float32)  # [B=2, 1]
    y = torch.tensor([1.0, 2.0], dtype=torch.float32)          # [B=2]
    s_b = torch.tensor([0.9, 1.9], dtype=torch.float32)        # [B=2]

    # Con eps=0.1: (2-1)^2 / (0.9+0.1)^2 = 1.0; (4-2)^2 / (1.9+0.1)^2 = 4/4 = 1.0 -> media = 1.0
    loss = nse_star_loss(y_hat, y, s_b, eps=0.1)
    assert loss.ndim == 0
    assert torch.isclose(loss, torch.tensor(1.0), atol=1e-6)


def test_nse_star_masks_nans_and_preserves_finite_grad() -> None:
    y_hat = torch.tensor([1.5, 2.5, 3.5], dtype=torch.float32, requires_grad=True)
    y = torch.tensor([1.0, float("nan"), 3.0], dtype=torch.float32)
    s_b = torch.tensor([0.9, 0.9, 0.9], dtype=torch.float32)

    loss = nse_star_loss(y_hat, y, s_b, eps=0.1)
    assert torch.isfinite(loss)
    loss.backward()

    assert y_hat.grad is not None
    assert torch.isfinite(y_hat.grad).all()
    # El paso con NaN (índice 1) no debe recibir gradiente
    assert y_hat.grad[1].item() == pytest.approx(0.0)


def test_nse_star_all_nan_batch_returns_zero() -> None:
    y_hat = torch.tensor([1.0, 2.0], dtype=torch.float32, requires_grad=True)
    y = torch.tensor([float("nan"), float("nan")], dtype=torch.float32)
    s_b = torch.tensor([0.5, 1.0], dtype=torch.float32)

    loss = nse_star_loss(y_hat, y, s_b)
    assert loss.item() == pytest.approx(0.0)
    loss.backward()
    assert y_hat.grad is not None
    assert torch.all(y_hat.grad == 0.0)


def test_masked_mse_exact_and_nan_masking() -> None:
    y_hat = torch.tensor([[3.0], [5.0], [10.0]], dtype=torch.float32, requires_grad=True)
    y = torch.tensor([1.0, 3.0, float("nan")], dtype=torch.float32)

    # Errores válidos: (3-1)^2 = 4 y (5-3)^2 = 4 -> media = 4.0
    loss = masked_mse_loss(y_hat, y)
    assert torch.isclose(loss, torch.tensor(4.0), atol=1e-6)
    loss.backward()
    assert y_hat.grad is not None
    assert y_hat.grad[2].item() == pytest.approx(0.0)
