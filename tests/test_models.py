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


def test_mtslstm_dual_head_daily_and_hourly() -> None:
    model = HydrologyMTSLSTM(
        dyn_dim=4, stat_dim=12, hidden_size=64, dropout=0.4, predict_daily=True
    )
    x_dyn = torch.randn(4, 687, 4, dtype=torch.float32)  # [B, 351+336, 4]
    x_stat = torch.randn(4, 12, dtype=torch.float32)

    out = model(x_dyn, x_stat)
    assert isinstance(out, tuple) and len(out) == 2
    y_hourly, y_daily = out
    assert y_hourly.shape == (4,)
    assert y_daily.shape == (4,)
    assert torch.isfinite(y_hourly).all() and torch.isfinite(y_daily).all()

    (y_hourly.pow(2).mean() + y_daily.pow(2).mean()).backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Gradiente faltante en {name}"
        assert torch.isfinite(param.grad).all(), f"Gradiente no finito en {name}"


def test_cross_timescale_consistency_loss() -> None:
    from hourly_hydrology.losses import cross_timescale_consistency_loss

    y_h = torch.full((4, 24), 0.5, dtype=torch.float32)  # 0.5 mm/h * 24h = 12.0 mm/d
    y_d_sum = torch.full((4,), 12.0, dtype=torch.float32)
    y_d_mean = torch.full((4,), 0.5, dtype=torch.float32)

    assert torch.isclose(cross_timescale_consistency_loss(y_h, y_d_sum, mode="sum"), torch.tensor(0.0))
    assert torch.isclose(cross_timescale_consistency_loss(y_h, y_d_mean, mode="mean"), torch.tensor(0.0))

    y_d_off = torch.full((4,), 14.0, dtype=torch.float32)  # error = 2.0 -> MSE = 4.0
    assert torch.isclose(cross_timescale_consistency_loss(y_h, y_d_off, mode="sum"), torch.tensor(4.0))


def test_mtslstm_dual_head_with_hourly_24_and_consistency_grad() -> None:
    from hourly_hydrology.losses import cross_timescale_consistency_loss

    model = HydrologyMTSLSTM(
        dyn_dim=4, stat_dim=12, hidden_size=64, dropout=0.4, predict_daily=True
    )
    x_dyn = torch.randn(4, 687, 4, dtype=torch.float32)
    x_stat = torch.randn(4, 12, dtype=torch.float32)

    y_h, y_d, y_h_24 = model(x_dyn, x_stat, return_hourly_24=True)
    assert y_h.shape == (4,)
    assert y_d.shape == (4,)
    assert y_h_24.shape == (4, 24)
    assert torch.isfinite(y_h_24).all()

    loss = y_h.pow(2).mean() + 0.5 * y_d.pow(2).mean() + 0.1 * cross_timescale_consistency_loss(
        y_h_24, y_d, mode="mean"
    )
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Gradiente faltante en {name}"
        assert torch.isfinite(param.grad).all(), f"Gradiente no finito en {name}"
