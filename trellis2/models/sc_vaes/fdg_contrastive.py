"""
Contrastive encoder for FlexiDualGrid 3D shapes.

Reuses the SparseUnetVaeEncoder backbone but replaces the VAE bottleneck
(2*latent_channels mean/logvar) with a deterministic latent projection,
followed by global mean pooling and a SimCLR-style projection head.
"""

from typing import *

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...modules import sparse as sp
from .sparse_unet_vae import SparseUnetVaeEncoder


def sparse_global_mean_pool(x: sp.SparseTensor) -> torch.Tensor:
    """
    Mean-pool a SparseTensor over active voxels per batch element.

    Args:
        x: SparseTensor with coords[:, 0] as batch index, feats (N, C)

    Returns:
        Tensor of shape (B, C) — one vector per batch element
    """
    B = x.shape[0]
    C = x.feats.shape[-1]
    batch_idx = x.coords[:, 0].long()

    pooled = torch.zeros(B, C, device=x.feats.device, dtype=x.feats.dtype)
    pooled.scatter_add_(0, batch_idx.unsqueeze(-1).expand_as(x.feats), x.feats)

    counts = torch.bincount(batch_idx, minlength=B).float().unsqueeze(-1)  # (B, 1)
    pooled = pooled / counts.clamp(min=1.0)

    return pooled


class SparseUnetContrastiveEncoder(SparseUnetVaeEncoder):
    """
    Sparse U-Net encoder for contrastive learning.

    Identical backbone to SparseUnetVaeEncoder but:
    - to_latent maps to latent_channels (not 2*latent_channels)
    - No mean/logvar split, no sampling
    - Adds global mean pooling and a 3-layer projection head (SimCLR v2)

    Args:
        in_channels: Number of input feature channels.
        model_channels: Channel counts at each resolution level.
        latent_channels: Dimensionality of the voxel-level latent features
                         (before global pooling).
        num_blocks: Number of standard blocks per resolution level.
        block_type: Block class name at each level (e.g. 'SparseConvNeXtBlock3d').
        down_block_type: Downsampling block class name between levels.
        block_args: Per-level kwargs passed to block constructors.
        projection_dim: Output dimensionality of the projection head.
        projection_hidden_dim: Hidden dim of the projection MLP.
                               Defaults to 2 * latent_channels.
        use_fp16: Use FP16 for the backbone.
    """

    def __init__(
        self,
        in_channels: int,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        down_block_type: List[str],
        block_args: List[Dict[str, Any]],
        projection_dim: int = 128,
        projection_hidden_dim: Optional[int] = None,
        use_fp16: bool = False,
    ):
        super().__init__(
            in_channels,
            model_channels,
            latent_channels,
            num_blocks,
            block_type,
            down_block_type,
            block_args,
            use_fp16,
        )

        # Replace the VAE's 2*latent_channels projection with a single latent_channels one
        del self.to_latent
        self.to_latent = sp.SparseLinear(model_channels[-1], latent_channels)

        # Projection head: 3-layer MLP with BN + ReLU (SimCLR v2 style)
        hidden = projection_hidden_dim if projection_hidden_dim is not None else 2 * latent_channels
        self.projection_head = nn.Sequential(
            nn.Linear(latent_channels, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, projection_dim),
        )

        # Initialize the new layers
        for m in [self.to_latent, self.projection_head]:
            for layer in (m.modules() if hasattr(m, 'modules') else [m]):
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.constant_(layer.bias, 0)

    def forward(
        self,
        x: sp.SparseTensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: SparseTensor (N, in_channels)

        Returns:
            projections:     (B, projection_dim) L2-normalized projections for NT-Xent loss
            representations: (B, latent_channels) global mean-pooled representations
        """
        # --- backbone (same as SparseUnetVaeEncoder.forward but no mean/logvar split) ---
        h = self.input_layer(x)
        h = h.type(self.dtype)
        for res in self.blocks:
            for block in res:
                h = block(h)
        h = h.type(x.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        h = self.to_latent(h)   # SparseTensor (N, latent_channels)

        # --- global mean pooling ---
        representations = sparse_global_mean_pool(h)   # (B, latent_channels)

        # --- projection head ---
        projections = self.projection_head(representations)   # (B, projection_dim)
        projections = F.normalize(projections, dim=-1)

        return projections, representations


class FlexiDualGridContrastiveEncoder(SparseUnetContrastiveEncoder):
    """
    Contrastive encoder for FlexiDualGrid inputs (vertices + intersected flags).

    Preprocesses the 6-channel input (3 vertex coords + 3 intersection flags)
    in the same way as FlexiDualGridVaeEncoder, then runs the contrastive backbone.

    Args:
        model_channels, latent_channels, num_blocks, block_type, down_block_type,
        block_args, projection_dim, projection_hidden_dim, use_fp16:
            See SparseUnetContrastiveEncoder.
    """

    def __init__(
        self,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        down_block_type: List[str],
        block_args: List[Dict[str, Any]],
        projection_dim: int = 128,
        projection_hidden_dim: Optional[int] = None,
        use_fp16: bool = False,
    ):
        super().__init__(
            in_channels=6,   # 3 vertex coords + 3 intersection flags
            model_channels=model_channels,
            latent_channels=latent_channels,
            num_blocks=num_blocks,
            block_type=block_type,
            down_block_type=down_block_type,
            block_args=block_args,
            projection_dim=projection_dim,
            projection_hidden_dim=projection_hidden_dim,
            use_fp16=use_fp16,
        )

    def forward(
        self,
        vertices: sp.SparseTensor,
        intersected: sp.SparseTensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            vertices:    SparseTensor with dual vertex positions (N, 3) in [0, 1]
            intersected: SparseTensor with edge intersection flags (N, 3) bool

        Returns:
            projections:     (B, projection_dim) L2-normalized
            representations: (B, latent_channels)
        """
        x = vertices.replace(torch.cat([
            vertices.feats - 0.5,
            intersected.feats.float() - 0.5,
        ], dim=1))
        return super().forward(x)
