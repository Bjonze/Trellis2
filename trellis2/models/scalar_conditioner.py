from typing import Optional
import torch
import torch.nn as nn


class ScalarFeatureConditioner(nn.Module):
    def __init__(
        self,
        num_features: int,
        token_channels: int = 128,
        hidden_channels: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_features = num_features
        self.token_channels = token_channels
        self.hidden_channels = hidden_channels

        self.scalar_mlp = nn.Sequential(
            nn.Linear(1, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, token_channels),
        )
        self.feature_embedding = nn.Parameter(torch.zeros(num_features, token_channels))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=token_channels,
            nhead=num_heads,
            dim_feedforward=int(token_channels * mlp_ratio),
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(token_channels)

        self.initialize_weights()

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.feature_embedding, std=0.02)

    def forward(self, features: torch.Tensor, feature_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError(f'Expected features with shape [B, F], got {tuple(features.shape)}')
        if features.shape[1] != self.num_features:
            raise ValueError(
                f'Expected {self.num_features} scalar features, got {features.shape[1]}'
            )

        tokens = self.scalar_mlp(features.unsqueeze(-1))
        tokens = tokens + self.feature_embedding.unsqueeze(0)
        if feature_mask is not None:
            if feature_mask.shape != features.shape:
                raise ValueError(
                    f'feature_mask shape mismatch: expected {tuple(features.shape)}, got {tuple(feature_mask.shape)}'
                )
            tokens = tokens.masked_fill(~feature_mask.unsqueeze(-1), 0)
            key_padding_mask = ~feature_mask.bool()
        else:
            key_padding_mask = None
        tokens = self.encoder(tokens, src_key_padding_mask=key_padding_mask)
        tokens = self.out_norm(tokens)
        return tokens