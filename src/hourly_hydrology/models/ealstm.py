"""Entity-Aware LSTM (EA-LSTM) para modelación hidrológica regional (Kratzert et al., 2019).

A diferencia del LSTM estándar, la compuerta de entrada `i` se calcula una sola vez
a partir de los atributos estáticos `x_stat`, separando la identidad física de la cuenca
de la dinámica meteorológica diaria `x_dyn`.
"""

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
        """Inicializa las capas del EA-LSTM.

        Args:
            dyn_dim: Número de variables meteorológicas dinámicas (D_dyn, ej. 4).
            stat_dim: Número de atributos estáticos de cuenca (D_stat, ej. 12).
            hidden_size: Dimensión del estado oculto/celda H (default: 128).
            dropout: Probabilidad de dropout sobre h_L antes de la cabeza lineal (default: 0.4).
        """
        # TODO 1: Llama a `super().__init__()` y guarda `self.dyn_dim`, `self.stat_dim`,
        # `self.hidden_size`.
        super().__init__()
        self.dyn_dim = dyn_dim
        self.stat_dim = stat_dim
        self.hidden_size = hidden_size
        self.input_size = dyn_dim + stat_dim

        #
        # TODO 2: Define las 5 capas del EA-LSTM:
        # - `self.static_gate`: `nn.Linear(stat_dim, hidden_size)`          -> para i
        # - `self.x2h`: `nn.Linear(dyn_dim, 3 * hidden_size)`               -> W_f, W_g, W_o + bias
        # - `self.h2h`: `nn.Linear(hidden_size, 3 * hidden_size, bias=False)` -> U_f, U_g, U_o
        # - `self.dropout`: `nn.Dropout(p=dropout)`
        # - `self.head`: `nn.Linear(hidden_size, 1)`
        self.static_gate = nn.Linear(stat_dim, hidden_size)
        self.x2h = nn.Linear(dyn_dim, 3 * hidden_size)
        self.h2h = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.dropout = nn.Dropout(p=dropout)
        self.head = nn.Linear(hidden_size, 1)

    def get_input_gate(self, x_stat: torch.Tensor) -> torch.Tensor:
        """Calcula la compuerta de entrada estática `i` (útil para clustering PCA/UMAP en E1b).

        Args:
            x_stat: Atributos estáticos de cuenca, shape [B, D_stat].

        Returns:
            Activaciones de la compuerta estática `i` en (0, 1), shape [B, H].
        """
        # TODO 3: Devuelve `torch.sigmoid(self.static_gate(x_stat))` -> shape [B, H].
        return torch.sigmoid(self.static_gate(x_stat))

    def forward(
        self,
        x_dyn: torch.Tensor,
        x_stat: torch.Tensor,
    ) -> torch.Tensor:
        """Paso hacia adelante (forward pass) del EA-LSTM.

        Args:
            x_dyn: Entradas dinámicas, shape [B, L, D_dyn].
            x_stat: Atributos estáticos, shape [B, D_stat].

        Returns:
            Predicción de caudal específico `y_hat`, shape [B].
        """
        # TODO 4: Obtén `batch_size, seq_len, _ = x_dyn.shape`.
        # Calcula:
        #   - `i = self.get_input_gate(x_stat)`      # [B, H]
        #   - `x_proj = self.x2h(x_dyn)`             # [B, L, 3*H]
        batch_size, seq_len, _ = x_dyn.shape
        i = self.get_input_gate(x_stat)
        x_proj = self.x2h(x_dyn)
        #
        # TODO 5: Inicializa `h` y `c` en ceros de forma [B, H] con
        # `device=x_dyn.device` y `dtype=x_dyn.dtype`.
        c = torch.zeros(
            (batch_size, self.hidden_size), device=x_dyn.device, dtype=x_dyn.dtype
        )
        h = torch.zeros(
            (batch_size, self.hidden_size), device=x_dyn.device, dtype=x_dyn.dtype
        )
        #
        # TODO 6: Recorre `for t in range(seq_len):`
        #   - `gates = x_proj[:, t, :] + self.h2h(h)`           # [B, 3*H]
        #   - `f_raw, g_raw, o_raw = torch.chunk(gates, 3, dim=-1)`  # cada uno [B, H]
        #   - `f = torch.sigmoid(f_raw)`
        #   - `g = torch.tanh(g_raw)`
        #   - `o = torch.sigmoid(o_raw)`
        #   - `c = f * c + i * g`                                # [B, H]
        #   - `h = o * torch.tanh(c)`                            # [B, H]
        for t in range(seq_len):
            gates = x_proj[:, t, :] + self.h2h(h)
            f_raw, g_raw, o_raw = torch.chunk(gates, 3, dim=-1)
            f = torch.sigmoid(f_raw)
            g = torch.tanh(g_raw)
            o = torch.sigmoid(o_raw)
            c = f * c + i * g
            h = o * torch.tanh(c)
        # TODO 7: Aplica `self.dropout(h)` -> `self.head(...)` -> `.squeeze(-1)` -> [B]
        h = self.dropout(h)
        y_hat = self.head(h).squeeze(-1)
        return y_hat
        # y devuelve `y_hat`.
