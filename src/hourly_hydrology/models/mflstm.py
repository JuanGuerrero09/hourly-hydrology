"""Multi-Frequency LSTM (MF-LSTM, Acuña Espinoza et al., 2025 / CAMELS-DE-1h).

Usa UNA sola celda `nn.LSTM` (rápida en C++/CUDA) alimentada con una secuencia
telescópica de 313 pasos que cubre 1 año completo (8,760 h):
- 24 pasos semanales (~6 meses antiguos) -> capa embedding semanal
- 193 pasos diarios (~6 meses intermedios) -> capa embedding diario
- 96 pasos horarios (últimos 4 días) -> capa embedding horario
"""

import torch
import torch.nn as nn

from hourly_hydrology.data.multifreq_dataset import (
    MF_DAILY_STEPS,
    MF_HOURLY_STEPS,
    MF_WEEKLY_STEPS,
)


class HydrologyMFLSTM(nn.Module):
    """MF-LSTM con proyecciones por frecuencia y una única celda nn.LSTM."""

    def __init__(
        self,
        dyn_dim: int,
        stat_dim: int,
        hidden_size: int = 128,
        embed_dim: int = 8,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.dyn_dim = dyn_dim
        self.stat_dim = stat_dim
        self.hidden_size = hidden_size
        self.embed_dim = embed_dim

        # Capas de embedding específicas por frecuencia (Dolich et al., 2026 usa embed_dim=8)
        self.embed_weekly = nn.Linear(dyn_dim, embed_dim)
        self.embed_daily = nn.Linear(dyn_dim, embed_dim)
        self.embed_hourly = nn.Linear(dyn_dim, embed_dim)

        self.lstm = nn.LSTM(
            input_size=embed_dim + stat_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(p=dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(
        self,
        x_dyn: torch.Tensor,
        x_stat: torch.Tensor,
    ) -> torch.Tensor:
        """Paso hacia adelante de MF-LSTM.

        Args:
            x_dyn: Secuencia multifrecuencia empaquetada, shape [B, 313, D_dyn].
            x_stat: Atributos estáticos, shape [B, D_stat].

        Returns:
            Predicción de caudal específico horario `y_hat` (mm/h), shape [B].
        """
        w_end = MF_WEEKLY_STEPS
        d_end = w_end + MF_DAILY_STEPS
        expected_len = d_end + MF_HOURLY_STEPS
        assert x_dyn.shape[1] == expected_len, f"Esperado L={expected_len}, recibido {x_dyn.shape[1]}"

        # Proyectar cada frecuencia con su propia capa lineal -> [B, L_freq, E]
        e_w = self.embed_weekly(x_dyn[:, :w_end, :])     # [B, 24, E]
        e_d = self.embed_daily(x_dyn[:, w_end:d_end, :]) # [B, 193, E]
        e_h = self.embed_hourly(x_dyn[:, d_end:, :])     # [B, 96, E]
        x_emb = torch.cat([e_w, e_d, e_h], dim=1)        # [B, 313, E]

        # Concatenar atributos estáticos repetidos a lo largo de los 313 pasos
        x_stat_rep = x_stat.unsqueeze(1).expand(-1, expected_len, -1)  # [B, 313, D_stat]
        x_in = torch.cat([x_emb, x_stat_rep], dim=-1)                  # [B, 313, E + D_stat]

        out, _ = self.lstm(x_in)                         # [B, 313, H]
        h_last = self.dropout(out[:, -1, :])             # [B, H]
        return self.head(h_last).squeeze(-1)             # [B]
