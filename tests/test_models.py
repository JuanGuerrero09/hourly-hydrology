"""Pruebas unitarias de dimensiones, modos train/eval y gradientes para LSTM y EA-LSTM."""

import torch

from hourly_hydrology.models.ealstm import HydrologyEALSTM
from hourly_hydrology.models.lstm import HydrologyLSTM
from hourly_hydrology.models.mflstm import HydrologyMFLSTM
from hourly_hydrology.models.mtslstm import HydrologyMTSLSTM


def test_lstm_with_static_attributes_daily() -> None:
    model = HydrologyLSTM(dyn_dim=4, stat_dim=12, hidden_size=128, dropout=0.4)
    x_dyn = torch.randn(8, 365, 4, dtype=torch.float32)  # [B=8, L=365, D_dyn=4]
    x_stat = torch.randn(8, 12, dtype=torch.float32)     # [B=8, D_stat=12]

    y_hat = model(x_dyn, x_stat)
    assert y_hat.shape == (8,)
    assert torch.isfinite(y_hat).all()


def test_lstm_without_static_attributes_e2() -> None:
    model = HydrologyLSTM(dyn_dim=4, stat_dim=0, hidden_size=128, dropout=0.4)
    x_dyn = torch.randn(8, 365, 4, dtype=torch.float32)

    y_hat = model(x_dyn, x_stat=None)
    assert y_hat.shape == (8,)
    assert torch.isfinite(y_hat).all()


def test_lstm_hourly_sequence_length_and_gradients() -> None:
    model = HydrologyLSTM(dyn_dim=4, stat_dim=12, hidden_size=128, dropout=0.4)
    x_dyn = torch.randn(4, 336, 4, dtype=torch.float32)  # [B=4, L=336h, D_dyn=4]
    x_stat = torch.randn(4, 12, dtype=torch.float32)

    y_hat = model(x_dyn, x_stat)
    assert y_hat.shape == (4,)

    loss = y_hat.pow(2).mean()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Gradiente faltante en {name}"
        assert torch.isfinite(param.grad).all(), f"Gradiente no finito en {name}"


def test_lstm_eval_mode_is_deterministic() -> None:
    model = HydrologyLSTM(dyn_dim=4, stat_dim=12, hidden_size=128, dropout=0.4)
    model.eval()
    x_dyn = torch.randn(4, 30, 4, dtype=torch.float32)
    x_stat = torch.randn(4, 12, dtype=torch.float32)

    with torch.no_grad():
        y1 = model(x_dyn, x_stat)
        y2 = model(x_dyn, x_stat)
    assert torch.allclose(y1, y2)


def test_ealstm_shape_and_input_gate_range() -> None:
    model = HydrologyEALSTM(dyn_dim=4, stat_dim=12, hidden_size=128, dropout=0.4)
    x_dyn = torch.randn(6, 30, 4, dtype=torch.float32)  # [B=6, L=30, D_dyn=4]
    x_stat = torch.randn(6, 12, dtype=torch.float32)    # [B=6, D_stat=12]

    i_gate = model.get_input_gate(x_stat)
    assert i_gate.shape == (6, 128)
    assert torch.all((i_gate > 0.0) & (i_gate < 1.0))

    y_hat = model(x_dyn, x_stat)
    assert y_hat.shape == (6,)
    assert torch.isfinite(y_hat).all()


def test_ealstm_gradients_and_eval_determinism() -> None:
    model = HydrologyEALSTM(dyn_dim=4, stat_dim=12, hidden_size=64, dropout=0.4)
    x_dyn = torch.randn(4, 20, 4, dtype=torch.float32)
    x_stat = torch.randn(4, 12, dtype=torch.float32)

    y_hat = model(x_dyn, x_stat)
    loss = y_hat.pow(2).mean()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Gradiente faltante en {name}"
        assert torch.isfinite(param.grad).all(), f"Gradiente no finito en {name}"

    model.eval()
    with torch.no_grad():
        y1 = model(x_dyn, x_stat)
        y2 = model(x_dyn, x_stat)
    assert torch.allclose(y1, y2)


def test_mflstm_shape_and_gradients() -> None:
    model = HydrologyMFLSTM(dyn_dim=4, stat_dim=12, hidden_size=64, embed_dim=8, dropout=0.4)
    x_dyn = torch.randn(4, 313, 4, dtype=torch.float32)  # [B, 24+193+96, 4]
    x_stat = torch.randn(4, 12, dtype=torch.float32)

    y_hat = model(x_dyn, x_stat)
    assert y_hat.shape == (4,)
    assert torch.isfinite(y_hat).all()

    y_hat.pow(2).mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Gradiente faltante en {name}"
        assert torch.isfinite(param.grad).all(), f"Gradiente no finito en {name}"


def test_mtslstm_shape_and_gradients() -> None:
    model = HydrologyMTSLSTM(dyn_dim=4, stat_dim=12, hidden_size=64, dropout=0.4)
    x_dyn = torch.randn(4, 687, 4, dtype=torch.float32)  # [B, 351+336, 4]
    x_stat = torch.randn(4, 12, dtype=torch.float32)

    y_hat = model(x_dyn, x_stat)
    assert y_hat.shape == (4,)
    assert torch.isfinite(y_hat).all()

    y_hat.pow(2).mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Gradiente faltante en {name}"
        assert torch.isfinite(param.grad).all(), f"Gradiente no finito en {name}"
