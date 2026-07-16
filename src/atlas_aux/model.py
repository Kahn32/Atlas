from __future__ import annotations

import torch
from torch import nn


class AuxJetTransformer(nn.Module):
    def __init__(self, n_features: int, hidden_dim: int, num_heads: int, num_layers: int,
                 dropout: float, n_flavours: int = 4, n_origins: int = 8):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(n_features, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        layer = nn.TransformerEncoderLayer(hidden_dim, num_heads, 4 * hidden_dim, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, nn.LayerNorm(hidden_dim))
        self.flavour_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
                                          nn.Linear(hidden_dim, n_flavours))
        self.origin_head = nn.Linear(hidden_dim, n_origins)
        self.vertex_head = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        tracks = self.encoder(self.embed(features), src_key_padding_mask=~mask)
        pooled = (tracks * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return {"flavour": self.flavour_head(pooled), "origin": self.origin_head(tracks), "tracks": tracks}

    def vertex_logits(self, tracks: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        batch = torch.arange(tracks.shape[0], device=tracks.device)[:, None]
        left = tracks[batch, pairs[..., 0]]
        right = tracks[batch, pairs[..., 1]]
        return self.vertex_head(torch.cat((left, right), -1)).squeeze(-1)
