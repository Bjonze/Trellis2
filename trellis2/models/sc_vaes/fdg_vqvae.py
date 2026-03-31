from typing import *
import torch
import torch.nn.functional as F
from ...modules import sparse as sp
from .sparse_unet_vqvae import SparseUnetVQEncoder
from .fdg_vae import (
    FlexiDualGridVaeDecoder,
    SparseResBlockDownsample3d,
    SparseResBlockUpsample3d,
    SparseResBlockS2C3d,
    SparseResBlockC2S3d,
    SparseResBlock3d,
    SparseConvNeXtBlock3d,
)


class FlexiDualGridVQEncoder(SparseUnetVQEncoder):
    """
    FlexiDualGrid VQ encoder.

    Wraps SparseUnetVQEncoder with the same 6-channel input preprocessing
    used by FlexiDualGridVaeEncoder (vertex positions + intersection flags,
    each normalised to [-0.5, 0.5]).

    Constructor signature is identical to FlexiDualGridVaeEncoder with the
    addition of VQ-specific hyperparameters.
    """

    def __init__(
        self,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        down_block_type: List[str],
        block_args: List[Dict[str, Any]],
        # VQ-specific
        num_codes: int = 512,
        commitment_beta: float = 0.25,
        ema_decay: float = 0.99,
        ema_eps: float = 1e-5,
        distance_metric: str = 'l2',
        dead_code_threshold: float = 1.0,
        buffer_size: int = 512,
        use_fp16: bool = False,
    ):
        super().__init__(
            in_channels=6,
            model_channels=model_channels,
            latent_channels=latent_channels,
            num_blocks=num_blocks,
            block_type=block_type,
            down_block_type=down_block_type,
            block_args=block_args,
            num_codes=num_codes,
            commitment_beta=commitment_beta,
            ema_decay=ema_decay,
            ema_eps=ema_eps,
            distance_metric=distance_metric,
            dead_code_threshold=dead_code_threshold,
            buffer_size=buffer_size,
            use_fp16=use_fp16,
        )

    def forward(
        self,
        vertices: sp.SparseTensor,
        intersected: sp.SparseTensor,
    ):
        """
        Concatenate vertex positions and intersection flags, then run VQ encoder.

        Returns:
            training: (z_q, vq_loss, (perplexity, indices))
            eval:      z_q
        """
        x = vertices.replace(torch.cat([
            vertices.feats - 0.5,
            intersected.feats.float() - 0.5,
        ], dim=1))
        return super().forward(x)


# The FDG decoder is unchanged — FlexiDualGridVaeDecoder already expects
# latent_channels-dimensional input produced by the encoder.
FlexiDualGridVQDecoder = FlexiDualGridVaeDecoder
