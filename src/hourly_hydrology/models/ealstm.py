"""Entity-Aware LSTM (EA-LSTM) para modelación hidrológica regional (Kratzert et al., 2019)."""

import torch
import torch.nn as nn


class HydrologyEALSTM(nn.Module):
    """EA-LSTM many-to-one con compuerta de entrada estática interpretable (E1b)."""

    def __init__(
        self,
        dyn_dim: int,
        stat_dim: int,
        hidden_size: int = 128,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.dyn_dim = dyn_dim
        self.stat_dim = stat_dim
        self.hidden_size = hidden_size

        self.static_gate = nn.Linear(stat_dim, hidden_size)
        self.x2h = nn.Linear(dyn_dim, 3 * hidden_size)
        self.h2h = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.dropout = nn.Dropout(p=dropout)
        self.head = nn.Linear(hidden_size, 1)

    def get_input_gate(self, x_stat: torch.Tensor) -> torch.Tensor:
        """Compuerta de entrada estática `i` en (0, 1), shape [B, H]."""
        return torch.sigmoid(self.static_gate(x_stat))

    def forward(
        self,
        x_dyn: torch.Tensor,
        x_stat: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x_dyn: Entradas dinámicas, shape [B, L, D_dyn].
            x_stat: Atributos estáticos, shape [B, D_stat].

        Returns:
            Predicción de caudal específico `y_hat`, shape [B].
        """
        batch_size, seq_len, _ = x_dyn.shape
        i = self.get_input_gate(x_stat)  # [B, H]
        x_proj = self.x2h(x_dyn)         # [B, L, 3*H]

        c = torch.zeros((batch_size, self.hidden_size), device=x_dyn.device, dtype=x_dyn.dtype)
        h = torch.zeros((batch_size, self.hidden_size), device=x_dyn.device, dtype=x_dyn.dtype)

        for t in range(seq_len):
            gates = x_proj[:, t, :] + self.h2h(h)               # [B, 3*H]
            f_raw, g_raw, o_raw = torch.chunk(gates, 3, dim=-1) # [B, H] cada uno
            f = torch.sigmoid(f_raw)
            g = torch.tanh(g_raw)
            o = torch.sigmoid(o_raw)
            c = f * c + i * g                                   # [B, H]
            h = o * torch.tanh(c)                               # [B, H]

        out = self.dropout(h)                 # [B, H]
        return self.head(out).squeeze(-1)     # [B]
