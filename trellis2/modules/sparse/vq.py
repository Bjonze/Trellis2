from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from .basic import VarLenTensor


class SparseVectorQuantizer(nn.Module):
    """
    EMA-based vector quantizer for sparse tensors (VarLenTensor / SparseTensor).

    Operates directly on VarLenTensor.feats of shape [N, C], where N is the total
    number of active voxels across the batch. No spatial reshaping is required
    because the sparse representation is already flat.

    Args:
        num_codes:            Codebook size K.
        codebook_dim:         Codebook / latent dimensionality C. Must match the
                              feature dimension of the incoming VarLenTensor.
        commitment_beta:      Weight for the encoder commitment loss (β in VQ-VAE).
        ema_decay:            EMA decay rate for codebook updates.
        ema_eps:              Laplace smoothing epsilon for cluster sizes.
        distance_metric:      'l2' or 'cosine'.
        dead_code_threshold:  Cluster-size threshold below which a code is
                              considered dead and will be revived.
        buffer_size:          Number of recent latent vectors kept for dead-code
                              revival.

    NOTE on DDP training:
        The EMA buffers (cluster_size, embed_avg, codebook) are updated locally on
        each GPU and are NOT all-reduced across ranks. For experiments on a single
        GPU or where slight codebook drift is acceptable this is fine. For strict
        multi-GPU consistency, add dist.all_reduce calls around the EMA updates.
    """

    def __init__(
        self,
        num_codes: int,
        codebook_dim: int,
        commitment_beta: float = 0.25,
        ema_decay: float = 0.99,
        ema_eps: float = 1e-5,
        distance_metric: str = 'l2',
        dead_code_threshold: float = 1.0,
        buffer_size: int = 1024,
    ):
        super().__init__()
        if distance_metric not in ('l2', 'cosine'):
            raise ValueError(f"distance_metric must be 'l2' or 'cosine', got {distance_metric!r}")

        self.num_codes = num_codes
        self.codebook_dim = codebook_dim
        self.commitment_beta = commitment_beta
        self.ema_decay = ema_decay
        self.ema_eps = ema_eps
        self.distance_metric = distance_metric
        self.dead_code_threshold = dead_code_threshold
        self.buffer_size = buffer_size

        # Codebook and EMA statistics — all float32, all non-trainable buffers.
        weight = torch.randn(num_codes, codebook_dim)
        if distance_metric == 'cosine':
            weight = F.normalize(weight, dim=1)
        self.register_buffer('codebook', weight)                          # [K, C]
        self.register_buffer('cluster_size', torch.zeros(num_codes))     # [K]
        self.register_buffer('embed_avg', weight.clone())                 # [K, C]

        # Rolling latent buffer for dead-code revival.
        self.register_buffer('_latent_buffer',
                             torch.zeros(buffer_size, codebook_dim))     # [B, C]
        self.register_buffer('_buffer_ptr',
                             torch.zeros(1, dtype=torch.long))           # [1]
        self.register_buffer('_items_stored',
                             torch.zeros(1, dtype=torch.long))           # [1]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_buffer(self, z_f32: torch.Tensor) -> None:
        """Append up to buffer_size latent vectors to the rolling buffer."""
        n = min(z_f32.size(0), self.buffer_size)
        new = z_f32.detach()[:n]
        ptr = int(self._buffer_ptr.item())
        first = self.buffer_size - ptr
        if n <= first:
            self._latent_buffer[ptr:ptr + n] = new
        else:
            self._latent_buffer[ptr:] = new[:first]
            self._latent_buffer[:n - first] = new[first:]
        self._buffer_ptr[0] = (ptr + n) % self.buffer_size
        self._items_stored[0] = min(int(self._items_stored.item()) + n, self.buffer_size)

    def _refresh_dead_codes(self) -> None:
        """Replace dead codebook entries with random latents from the buffer."""
        pool = int(self._items_stored.item())
        if pool == 0:
            return
        dead = (self.cluster_size < self.dead_code_threshold).nonzero(as_tuple=True)[0]
        if dead.numel() == 0:
            return
        idx = torch.randint(0, pool, (dead.numel(),), device=self.codebook.device)
        new_codes = self._latent_buffer[idx]
        if self.distance_metric == 'cosine':
            new_codes = F.normalize(new_codes, dim=1)
        self.codebook[dead] = new_codes
        self.embed_avg[dead] = new_codes
        self.cluster_size[dead] = self.dead_code_threshold

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self, z: VarLenTensor
    ) -> Tuple[VarLenTensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            z: VarLenTensor (or SparseTensor) with feats [N, C].

        Returns:
            z_q:        Same-layout VarLenTensor with straight-through quantized feats.
            loss:       Scalar commitment loss  β · MSE(z_feats, z_q_feats).
            (perplexity, indices):
                perplexity  — codebook usage diversity (scalar, detached).
                indices     — LongTensor [N], nearest codebook index per voxel.
        """
        z_feats = z.feats          # [N, C], may be fp16

        # All quantization operations (distance, lookup, EMA, buffer) are run
        # under torch.no_grad() so that no computation-graph nodes are created
        # here.  This prevents z_feats / embed_sum from being retained in the
        # graph across iterations (which would cause a memory leak).
        # Gradients flow back through z_feats exclusively via the commitment
        # loss and the straight-through estimator below.
        with torch.no_grad():
            # fp32 for numerical stability in distance computation.
            with torch.amp.autocast('cuda', enabled=False):
                z_f = z_feats.float()
                cb = self.codebook.float()   # [K, C]

                if self.distance_metric == 'l2':
                    d = (z_f.pow(2).sum(1, keepdim=True)
                         + cb.pow(2).sum(1)
                         - 2 * z_f @ cb.T)            # [N, K]
                else:  # cosine
                    z_norm = F.normalize(z_f, dim=1)
                    c_norm = F.normalize(cb, dim=1)
                    d = -(z_norm @ c_norm.T)           # [N, K]

            indices = d.argmin(dim=1)                  # [N]
            z_q_feats = F.embedding(indices, self.codebook).to(z_feats.dtype)  # [N, C]

            # Codebook usage diagnostics.
            one_hot = F.one_hot(indices, self.num_codes).float()   # [N, K]
            avg_probs = one_hot.mean(0)
            perplexity = torch.exp(
                -torch.sum(avg_probs * torch.log(avg_probs + 1e-10))
            )

            # EMA codebook update (training only).
            if self.training:
                z_for_avg = F.normalize(z_f, dim=1) if self.distance_metric == 'cosine' else z_f

                enc_sum = one_hot.sum(0)               # [K]
                self.cluster_size.mul_(self.ema_decay).add_(
                    enc_sum, alpha=1 - self.ema_decay
                )

                embed_sum = one_hot.T @ z_for_avg      # [K, C]
                self.embed_avg.mul_(self.ema_decay).add_(
                    embed_sum.to(self.embed_avg.dtype), alpha=1 - self.ema_decay
                )

                n = self.cluster_size.sum()
                smoothed = (
                    (self.cluster_size + self.ema_eps)
                    / (n + self.num_codes * self.ema_eps)
                    * n
                )
                updated = self.embed_avg / smoothed.unsqueeze(1)
                if self.distance_metric == 'cosine':
                    updated = F.normalize(updated, dim=1)
                self.codebook.copy_(updated)

                self._update_buffer(z_f)
                self._refresh_dead_codes()

        # Commitment loss: z_feats (in graph) pulled toward z_q_feats (detached,
        # computed under no_grad above).
        loss = self.commitment_beta * F.mse_loss(z_feats, z_q_feats)

        # Straight-through estimator: forward = z_q_feats, backward = identity
        # through z_feats.
        z_q_st = z_feats + (z_q_feats - z_feats).detach()

        return z.replace(z_q_st), loss, (perplexity, indices)
