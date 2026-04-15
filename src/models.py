from __future__ import annotations

import torch
from torch import nn


class RelationalMessagePassingLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_bond_types: int = 4, dropout: float = 0.1):
        super().__init__()
        self.self_linear = nn.Linear(hidden_dim, hidden_dim)
        self.edge_linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_bond_types)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, node_states: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        updated = self.self_linear(node_states)
        if edge_index.numel() > 0:
            src, dst = edge_index
            for bond_id, projection in enumerate(self.edge_linears):
                mask = edge_type == bond_id
                if not torch.any(mask):
                    continue
                selected_src = src[mask]
                selected_dst = dst[mask]
                messages = projection(node_states[selected_src])
                aggregated = torch.zeros_like(node_states)
                aggregated.index_add_(0, selected_dst, messages)
                updated = updated + aggregated
        return self.dropout(self.activation(self.norm(updated)))


class MolecularMPNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 3,
        dropout: float = 0.1,
        readout: str = "mean",
        fingerprint_dim: int = 0,
    ):
        super().__init__()
        self.readout = readout
        self.fingerprint_dim = fingerprint_dim
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [RelationalMessagePassingLayer(hidden_dim=hidden_dim, dropout=dropout) for _ in range(num_layers)]
        )
        head_input_dim = hidden_dim + fingerprint_dim
        self.classifier = nn.Sequential(
            nn.Linear(head_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def _pool(self, node_states: torch.Tensor, batch_index: torch.Tensor) -> torch.Tensor:
        batch_size = int(batch_index.max().item()) + 1
        pooled = torch.zeros(batch_size, node_states.shape[1], device=node_states.device)
        pooled.index_add_(0, batch_index, node_states)
        if self.readout == "mean":
            counts = torch.bincount(batch_index, minlength=batch_size).clamp_min(1).unsqueeze(1)
            pooled = pooled / counts
        elif self.readout != "sum":
            raise ValueError(f"Unsupported readout: {self.readout}")
        return pooled

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        batch_index: torch.Tensor,
        fingerprints: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        node_states = self.input_projection(node_features)
        for layer in self.layers:
            node_states = layer(node_states, edge_index, edge_type)
        graph_embedding = self._pool(node_states, batch_index)
        if fingerprints is not None:
            graph_embedding = torch.cat([graph_embedding, fingerprints], dim=1)
        logits = self.classifier(graph_embedding)
        return logits, graph_embedding
