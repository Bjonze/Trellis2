from typing import *
import torch
import torch.nn.functional as F
from ...modules import sparse as sp
from ...modules.sparse.vq import SparseVectorQuantizer
from .sparse_unet_vae import SparseUnetVaeEncoder, SparseUnetVaeDecoder


class SparseUnetVQEncoder(SparseUnetVaeEncoder):
    """
    Sparse U-Net encoder with a vector-quantized bottleneck.

    Identical to SparseUnetVaeEncoder in every respect except that the
    Gaussian reparameterisation bottleneck (to_latent → mean/logvar → sample)
    is replaced by a SparseVectorQuantizer.

    Forward returns:
        training mode  → (z_q, vq_loss, (perplexity, indices))
        eval mode      → z_q
    where z_q is a SparseTensor with the same spatial structure as the encoder
    output but with quantized features.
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
        # Build the full encoder backbone (creates to_latent, which we replace).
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

        # Replace the VAE bottleneck with a VQ bottleneck.
        del self.to_latent
        self.to_pre_quant = sp.SparseLinear(model_channels[-1], latent_channels)
        self.quantizer = SparseVectorQuantizer(
            num_codes=num_codes,
            codebook_dim=latent_channels,
            commitment_beta=commitment_beta,
            ema_decay=ema_decay,
            ema_eps=ema_eps,
            distance_metric=distance_metric,
            dead_code_threshold=dead_code_threshold,
            buffer_size=buffer_size,
        )

        # Initialise the new projection layer with the same scheme as the rest.
        torch.nn.init.xavier_uniform_(self.to_pre_quant.weight)
        if self.to_pre_quant.bias is not None:
            torch.nn.init.constant_(self.to_pre_quant.bias, 0)

    def forward(self, x: sp.SparseTensor):
        """
        Run encoder backbone → layer-norm → pre-quant projection → VQ.

        Returns:
            training: (z_q, vq_loss, (perplexity, indices))
            eval:      z_q
        """
        h = self.input_layer(x)
        h = h.type(self.dtype)
        for res in self.blocks:
            for block in res:
                h = block(h)
        h = h.type(x.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        h = self.to_pre_quant(h)
        z_q, vq_loss, info = self.quantizer(h)

        if self.training:
            return z_q, vq_loss, info
        return z_q


# The decoder is unchanged — SparseUnetVaeDecoder already accepts latent_channels-dim
# input, which is exactly what SparseUnetVQEncoder produces.
SparseUnetVQDecoder = SparseUnetVaeDecoder
