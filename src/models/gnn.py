"""Rezydualny GNN w układzie encode-process-decode na stałej siatce.

Model przewiduje przyrost stanu w jednym kroku. Graf jest wspólny dla całego batcha, więc
wystarcza `index_select` / `index_add` na osi węzłów, bez torch-geometric.
"""

from __future__ import annotations

import torch
from torch import nn


def mlp(n_in: int, hidden: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, n_out))


class InteractionLayer(nn.Module):
    """Aktualizacja krawędzi, średnia komunikatów, aktualizacja węzłów (obie rezydualne)."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.edge_mlp = mlp(3 * hidden, hidden, hidden)
        self.node_mlp = mlp(2 * hidden, hidden, hidden)
        self.edge_norm = nn.LayerNorm(hidden)
        self.node_norm = nn.LayerNorm(hidden)

    def forward(self, x, e, edge_index, inv_degree):
        if edge_index.shape[1] == 0:  # ablacja bez grafu: węzeł widzi tylko siebie
            agg = torch.zeros_like(x)
        else:
            src, dst = edge_index
            pair = torch.cat([x.index_select(1, src), x.index_select(1, dst), e], dim=-1)
            e = e + self.edge_norm(self.edge_mlp(pair))
            agg = torch.zeros(x.shape, dtype=e.dtype, device=x.device).index_add(1, dst, e)
            agg = agg * inv_degree
        x = x + self.node_norm(self.node_mlp(torch.cat([x, agg], dim=-1)))
        return x, e


class ResidualGNN(nn.Module):
    """Wejście na węzeł: X_t (4), X_t - X_{t-1} (4), zegar (4), cechy stałe (4) = 16.

    Para (X_t, przyrost) niesie tę samą informację co (X_{t-1}, X_t), ale przyrost jest
    podzielony przez swoją typową wielkość, więc nie ginie przy dużych wartościach stanu.
    """

    def __init__(
        self,
        static: torch.Tensor,        # (N, S)
        edge_index: torch.Tensor,    # (2, E)
        edge_attr: torch.Tensor,     # (E, 3)
        delta_scale: torch.Tensor,   # (V,) typowy przyrost w skali Z-score
        hidden: int = 64,
        layers: int = 5,
        n_clock: int = 4,
    ) -> None:
        super().__init__()
        n_vars = len(delta_scale)
        for name, value in (('static', static), ('edge_index', edge_index),
                            ('edge_attr', edge_attr), ('delta_scale', delta_scale)):
            self.register_buffer(name, value, persistent=False)
        degree = torch.bincount(edge_index[1], minlength=len(static)).clamp(min=1)
        self.register_buffer('inv_degree', (1.0 / degree)[:, None], persistent=False)

        self.node_encoder = mlp(2 * n_vars + n_clock + static.shape[1], hidden, hidden)
        self.edge_encoder = mlp(edge_attr.shape[1], hidden, hidden)
        self.layers = nn.ModuleList(InteractionLayer(hidden) for _ in range(layers))
        self.decoder = mlp(hidden, hidden, n_vars)
        # Zerowe wyjście na starcie: niewytrenowany model to dokładnie persistence.
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, x_prev, x_curr, clock):
        """(B, N, V), (B, N, V), (B, 4) -> następny stan (B, N, V) w skali Z-score."""
        b, n, _ = x_curr.shape
        h = self.node_encoder(torch.cat([
            x_curr,
            (x_curr - x_prev) / self.delta_scale,
            clock[:, None, :].expand(b, n, -1),
            self.static[None].expand(b, n, -1),
        ], dim=-1))
        e = self.edge_encoder(self.edge_attr)[None].expand(b, -1, -1)
        for layer in self.layers:
            h, e = layer(h, e, self.edge_index, self.inv_degree)
        return x_curr + self.decoder(h).float() * self.delta_scale


def rollout(model: ResidualGNN, x_prev, x_curr, clocks):
    """Generator kolejnych stanów. `clocks[k]` to zegar chwili t+k.

    Predykcja wraca na wejście bez `detach`, więc strata z kroku k uczy też kroków
    wcześniejszych.
    """
    for clock in clocks:
        x_next = model(x_prev, x_curr, clock)
        yield x_next
        x_prev, x_curr = x_curr, x_next
