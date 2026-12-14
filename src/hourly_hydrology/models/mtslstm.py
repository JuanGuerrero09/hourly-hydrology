"""Multi-Timescale LSTM (MTS-LSTM, Gauch et al., 2021).

Usa DOS `nn.LSTM` nativos conectados mediante transferencia de estados:
1. `lstm_daily`: recorre los primeros 351 días del año y resume la memoria estacional `(h_d, c_d)`.
2. Capas lineales `transfer_h`, `transfer_c`: proyectan `(h_d, c_d)` al espacio del LSTM horario.
3. `lstm_hourly`: arranca con ese estado inicial y recorre las últimas 336 horas (14 días)
   para predecir el caudal horario final.
"""

import torch
import torch.nn as nn

from hourly_hydrology.data.multifreq_dataset import MTS_DAILY_STEPS, MTS_HOURLY_STEPS


class HydrologyMTSLSTM(nn.Module):
    """MTS-LSTM con transferencia de estado (h, c) de escala diaria a horaria."""

    def __init__(
        self,
        dyn_dim: int,
        stat_dim: int,
        hidden_size: int = 128,
        dropout: float = 0.4,
        predict_daily: bool = False,
    ) -> None:
        super().__init__()
        self.dyn_dim = dyn_dim
        self.stat_dim = stat_dim
        self.hidden_size = hidden_size
        self.predict_daily = predict_daily
        input_size = dyn_dim + stat_dim

        self.lstm_daily = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        # Transferencia lineal del estado final diario al estado inicial horario (Gauch 2021)
        self.transfer_h = nn.Linear(hidden_size, hidden_size)
        self.transfer_c = nn.Linear(hidden_size, hidden_size)

        self.lstm_hourly = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(p=dropout)
        self.head = nn.Linear(hidden_size, 1)

        if self.predict_daily:
            self.head_daily = nn.Linear(hidden_size, 1)

    def forward(
        self,
        x_dyn: torch.Tensor,
        x_stat: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Paso hacia adelante de MTS-LSTM.

        Args:
            x_dyn: Secuencia empaquetada [351 diarios || 336 horarios], shape [B, 687, D_dyn].
            x_stat: Atributos estáticos, shape [B, D_stat].

        Returns:
            Si `predict_daily=False`: `y_hourly` (mm/h), shape [B].
            Si `predict_daily=True`: tupla `(y_hourly, y_daily)`, ambas con shape [B].
        """
        expected_len = MTS_DAILY_STEPS + MTS_HOURLY_STEPS
        assert x_dyn.shape[1] == expected_len, (
            f"Esperado L={expected_len}, recibido {x_dyn.shape[1]}"
        )

        x_d = x_dyn[:, :MTS_DAILY_STEPS, :]  # [B, 351, D_dyn]
        x_h = x_dyn[:, MTS_DAILY_STEPS:, :]  # [B, 336, D_dyn]

        stat_d = x_stat.unsqueeze(1).expand(-1, MTS_DAILY_STEPS, -1)  # [B, 351, D_stat]
        stat_h = x_stat.unsqueeze(1).expand(
            -1, MTS_HOURLY_STEPS, -1
        )  # [B, 336, D_stat]

        # 1) Rama diaria: construye memoria estacional de ~1 año
        out_d, (h_d, c_d) = self.lstm_daily(
            torch.cat([x_d, stat_d], dim=-1)
        )  # out_d: [B, 351, H], h_d/c_d: [1, B, H]

        # 2) Transferencia de estado diario -> horario
        h_0 = self.transfer_h(h_d)  # [1, B, H]
        c_0 = self.transfer_c(c_d)  # [1, B, H]

        # 3) Rama horaria: arranca desde (h_0, c_0) y procesa los últimos 14 días (336 h)
        out_h, _ = self.lstm_hourly(
            torch.cat([x_h, stat_h], dim=-1), (h_0, c_0)
        )  # [B, 336, H]
        h_last = self.dropout(out_h[:, -1, :])  # [B, H]
        y_hourly = self.head(h_last).squeeze(-1)  # [B]

        if self.predict_daily:
            d_last = self.dropout(out_d[:, -1, :])  # [B, H]
            y_daily = self.head_daily(d_last).squeeze(-1)  # [B]
            return (y_hourly, y_daily)
        else:
            return y_hourly
