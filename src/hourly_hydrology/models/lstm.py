"""LSTM regional estándar para modelación lluvia-escorrentía (Kratzert et al., 2018).

Soporta tanto el caso con atributos estáticos concatenados (E1, E3, E4, E5)
como la ablación sin atributos estáticos (E2, cuando `stat_dim=0` y `x_stat=None`).
"""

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
        """Inicializa las capas del modelo.

        Args:
            dyn_dim: Número de variables meteorológicas dinámicas (D_dyn, ej. 4).
            stat_dim: Número de atributos estáticos de cuenca (D_stat, ej. 12; 0 en E2).
            hidden_size: Dimensión del estado oculto del LSTM (default: 128).
            dropout: Probabilidad de dropout sobre h_L antes de la cabeza lineal (default: 0.4).
        """
        # TODO 1: Llama a `super().__init__()`.
        #
        super().__init__()
        # TODO 2: Guarda `self.dyn_dim`, `self.stat_dim` y `self.hidden_size`.
        # Calcula `input_size = dyn_dim + stat_dim`.
        self.dyn_dim = dyn_dim
        self.stat_dim = stat_dim
        self.hidden_size = hidden_size
        self.input_size = dyn_dim + stat_dim
        # TODO 3: Define las 3 capas del modelo:
        # - `self.lstm`: `nn.LSTM(input_size=..., hidden_size=..., num_layers=1, batch_first=True)`
        # - `self.dropout`: `nn.Dropout(p=...)`
        # - `self.head`: `nn.Linear(in_features=..., out_features=1)`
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
        """Paso hacia adelante (forward pass).

        Args:
            x_dyn: Entradas dinámicas, shape [B, L, D_dyn].
            x_stat: Atributos estáticos, shape [B, D_stat], o None si `stat_dim == 0`.

        Returns:
            Predicción de caudal específico `y_hat`, shape [B].
        """
        # TODO 4: Si `self.stat_dim > 0`:
        #   - Verifica que `x_stat is not None`.
        #   - Obtén `seq_len = x_dyn.shape[1]` (L).
        #   - Expande `x_stat` de [B, D_stat] -> [B, 1, D_stat] -> [B, L, D_stat]
        #     usando `.unsqueeze(1).expand(-1, seq_len, -1)`.
        #   - Concatena `x_dyn` y `x_stat_rep` en la última dimensión (`dim=-1`) -> [B, L, D_dyn + D_stat].
        # Si `self.stat_dim == 0`:
        #   - `x = x_dyn`  # [B, L, D_dyn]
        if self.stat_dim > 0:
            assert x_stat is not None
            seq_len = x_dyn.shape[1]
            x_stat = x_stat.unsqueeze(1).expand(-1, seq_len, -1)
            x = torch.cat([x_dyn, x_stat], dim=-1)
        else:
            x = x_dyn

        # TODO 5: Pasa `x` por `self.lstm(x)` -> `out, (h_n, c_n)` donde `out` tiene shape [B, L, H].
        out, (h_n, c_n) = self.lstm(x)
        # TODO 6: Extrae el último paso temporal `h_last = out[:, -1, :]` -> [B, H],
        h_last = out[:, -1, :]
        # aplica `self.dropout(h_last)` -> [B, H],
        h_last = self.dropout(h_last)
        # pasa por `self.head(...)` -> [B, 1],
        y = self.head(h_last).squeeze(-1)
        # y comprime la última dimensión con `.squeeze(-1)` -> [B].
        return y
