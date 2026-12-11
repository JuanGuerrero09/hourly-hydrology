"""LSTM regional estándar para modelación lluvia-escorrentía (Kratzert et al., 2018)."""

import torch
from torch import nn


class HydrologyLSTM(nn.Module):
    """LSTM many-to-one con concatenación opcional de atributos estáticos."""

    def __init__(
        self,
        dyn_dim: int,
        stat_dim: int = 0,
        hidden_size: int = 128,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.dyn_dim = dyn_dim
        self.stat_dim = stat_dim
        self.hidden_size = hidden_size
        self.input_size = dyn_dim + stat_dim

        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(p=dropout)
        self.head = nn.Linear(in_features=self.hidden_size, out_features=1)

    def forward(
        self,
        x_dyn: torch.Tensor,
        x_stat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x_dyn: Entradas dinámicas, shape [B, L, D_dyn].
            x_stat: Atributos estáticos, shape [B, D_stat], o None si `stat_dim == 0`.

        Returns:
            Predicción de caudal específico `y_hat`, shape [B].
        """
        if self.stat_dim > 0:
            assert x_stat is not None
            seq_len = x_dyn.shape[1]
            x_stat_rep = x_stat.unsqueeze(1).expand(-1, seq_len, -1)  # [B, L, D_stat]
            x = torch.cat([x_dyn, x_stat_rep], dim=-1)                # [B, L, D_dyn + D_stat]
        else:
            x = x_dyn                                                 # [B, L, D_dyn]

        out, _ = self.lstm(x)                  # [B, L, H]
        h_last = self.dropout(out[:, -1, :])   # [B, H]
        return self.head(h_last).squeeze(-1)   # [B]
