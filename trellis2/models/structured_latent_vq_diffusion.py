"""
Sparse transformer denoiser for VQ-Diffusion on structured latents.

Predicts logits over K+1 classes (K codebook entries + [MASK]) given noised
discrete token indices, a timestep, and cross-attention conditioning tokens.

Architecture mirrors SLatFlowModel with two key changes:
  1. Input:  nn.Embedding(num_classes, model_channels) replaces SparseLinear.
  2. Output: sp.SparseLinear(model_channels, num_classes) produces per-class logits.
"""

from typing import *
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from ..modules.utils import convert_module_to, manual_cast, str_to_dtype
from ..modules.transformer import AbsolutePositionEmbedder
from ..modules import sparse as sp
from ..modules.sparse.transformer import ModulatedSparseTransformerCrossBlock
from .sparse_structure_flow import TimestepEmbedder
from .sparse_elastic_mixin import SparseTransformerElasticMixin


class SLatVQDiffusionModel(nn.Module):
    """
    Sparse transformer denoiser for discrete VQ-Diffusion.

    Args:
        resolution:       Spatial resolution of the sparse latent grid.
        num_classes:      Total number of discrete classes including [MASK] (K + 1).
        model_channels:   Hidden dimension of the transformer.
        cond_channels:    Dimension of cross-attention conditioning tokens.
        num_blocks:       Number of transformer blocks.
        num_heads:        Number of attention heads (overrides num_head_channels).
        num_head_channels: Head dimension when num_heads is None.
        mlp_ratio:        MLP expansion ratio.
        pe_mode:          Positional encoding: "ape" (absolute) or "rope".
        rope_freq:        RoPE frequency parameters.
        dtype:            Compute dtype for the transformer torso.
        use_checkpoint:   Gradient checkpointing.
        share_mod:        Share adaLN modulation across blocks.
        initialization:   Weight initialisation scheme ("vanilla" or "scaled").
        qk_rms_norm:      RMS-normalise self-attention QK.
        qk_rms_norm_cross: RMS-normalise cross-attention QK.
    """

    def __init__(
        self,
        resolution: int,
        num_classes: int,
        model_channels: int,
        cond_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        pe_mode: Literal["ape", "rope"] = "ape",
        rope_freq: Tuple[float, float] = (1.0, 10000.0),
        dtype: str = 'float32',
        use_checkpoint: bool = False,
        share_mod: bool = False,
        initialization: str = 'vanilla',
        qk_rms_norm: bool = False,
        qk_rms_norm_cross: bool = False,
    ):
        super().__init__()
        self.resolution = resolution
        self.num_classes = num_classes
        self.model_channels = model_channels
        self.cond_channels = cond_channels
        self.num_blocks = num_blocks
        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.pe_mode = pe_mode
        self.use_checkpoint = use_checkpoint
        self.share_mod = share_mod
        self.initialization = initialization
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_cross = qk_rms_norm_cross
        self.dtype = str_to_dtype(dtype)

        # --- Input: token embedding ---
        self.token_embedder = nn.Embedding(num_classes, model_channels)

        # --- Timestep embedding ---
        self.t_embedder = TimestepEmbedder(model_channels)
        if share_mod:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(model_channels, 6 * model_channels, bias=True),
            )

        # --- Positional encoding ---
        if pe_mode == "ape":
            self.pos_embedder = AbsolutePositionEmbedder(model_channels)

        # --- Transformer blocks ---
        self.blocks = nn.ModuleList([
            ModulatedSparseTransformerCrossBlock(
                model_channels,
                cond_channels,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
                attn_mode='full',
                use_checkpoint=self.use_checkpoint,
                use_rope=(pe_mode == "rope"),
                rope_freq=rope_freq,
                share_mod=self.share_mod,
                qk_rms_norm=self.qk_rms_norm,
                qk_rms_norm_cross=self.qk_rms_norm_cross,
            )
            for _ in range(num_blocks)
        ])

        # --- Output: logits over classes ---
        self.out_layer = sp.SparseLinear(model_channels, num_classes)

        self.initialize_weights()
        self.convert_to(self.dtype)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def convert_to(self, dtype: torch.dtype) -> None:
        self.dtype = dtype
        self.blocks.apply(partial(convert_module_to, dtype=dtype))

    def initialize_weights(self) -> None:
        if self.initialization == 'vanilla':
            def _basic_init(module):
                if isinstance(module, nn.Linear):
                    torch.nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
            self.apply(_basic_init)

            nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
            nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

            if self.share_mod:
                nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(self.adaLN_modulation[-1].bias, 0)
            else:
                for block in self.blocks:
                    nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                    nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

            nn.init.constant_(self.out_layer.weight, 0)
            nn.init.constant_(self.out_layer.bias, 0)

            # Token embedder: small init
            nn.init.normal_(self.token_embedder.weight, std=0.02)

        elif self.initialization == 'scaled':
            def _basic_init(module):
                if isinstance(module, nn.Linear):
                    torch.nn.init.normal_(module.weight, std=np.sqrt(2.0 / (5.0 * self.model_channels)))
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
            self.apply(_basic_init)

            def _scaled_init(module):
                if isinstance(module, nn.Linear):
                    torch.nn.init.normal_(module.weight, std=1.0 / np.sqrt(5 * self.num_blocks * self.model_channels))
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
            for block in self.blocks:
                block.self_attn.to_out.apply(_scaled_init)
                block.cross_attn.to_out.apply(_scaled_init)
                block.mlp.mlp[2].apply(_scaled_init)

            nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
            nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

            if self.share_mod:
                nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(self.adaLN_modulation[-1].bias, 0)
            else:
                for block in self.blocks:
                    nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                    nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

            nn.init.constant_(self.out_layer.weight, 0)
            nn.init.constant_(self.out_layer.bias, 0)

            # Token embedder: variance 1 / model_channels
            nn.init.normal_(self.token_embedder.weight, std=1.0 / np.sqrt(self.model_channels))

    def forward(
        self,
        x: sp.SparseTensor,
        t: torch.Tensor,
        cond: Union[torch.Tensor, List[torch.Tensor]],
        **kwargs,
    ) -> sp.SparseTensor:
        """
        Predict per-class logits from noised discrete tokens.

        Args:
            x:    SparseTensor with feats [N, 1] containing token indices (as float).
            t:    [B] integer timestep (in [0, T-1], will be passed to TimestepEmbedder).
            cond: [B, T_c, C_c] conditioning tokens or list thereof.

        Returns:
            SparseTensor with feats [N, num_classes] (raw logits, no softmax).
        """
        if isinstance(cond, list):
            cond = sp.VarLenTensor.from_tensor_list(cond)

        # Embed discrete tokens
        indices = x.feats.long().squeeze(-1)   # [N]
        embedded = self.token_embedder(indices) # [N, model_channels]
        h = x.replace(embedded)

        h = manual_cast(h, self.dtype)
        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb = manual_cast(t_emb, self.dtype)
        cond = manual_cast(cond, self.dtype)

        if self.pe_mode == "ape":
            pe = self.pos_embedder(h.coords[:, 1:])
            h = h + manual_cast(pe, self.dtype)

        for block in self.blocks:
            h = block(h, t_emb, cond)

        h = manual_cast(h, x.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        h = self.out_layer(h)
        return h


class ElasticSLatVQDiffusionModel(SparseTransformerElasticMixin, SLatVQDiffusionModel):
    """SLat VQ-Diffusion model with elastic memory management for low-VRAM training."""
    pass
