from typing import *
import torch
import torch.nn.functional as F
from easydict import EasyDict as edict

from ...modules import sparse as sp
from ...representations import Mesh
from ...utils.loss_utils import l1_loss, ssim, lpips
from .shape_vae import ShapeVaeTrainer


class ShapeVQVaeTrainer(ShapeVaeTrainer):
    """
    Trainer for the Shape VQ-VAE.

    Identical to ShapeVaeTrainer except that:
      - The encoder returns (z_q, vq_loss, (perplexity, indices)) during training
        and z_q during eval.
      - The KL regularisation term is replaced by the VQ commitment loss
        weighted by lambda_vq.
      - Codebook perplexity is logged as an additional diagnostic.

    All geometry / rendering / subdivision losses and their weights are
    inherited unchanged from ShapeVaeTrainer.

    Extra constructor argument:
        lambda_vq (float): Weight applied to the VQ commitment loss. Default 1.0.
    """

    def __init__(
        self,
        *args,
        lambda_vq: float = 1.0,
        **kwargs,
    ):
        # Force lambda_kl=0.0 so the parent stores the attribute without using it.
        kwargs.pop('lambda_kl', None)
        super().__init__(*args, lambda_kl=0.0, **kwargs)
        self.lambda_vq = lambda_vq

    # ------------------------------------------------------------------
    # Training losses
    # ------------------------------------------------------------------

    def training_losses(
        self,
        vertices: sp.SparseTensor,
        intersected: sp.SparseTensor,
        mesh: List[Mesh],
        instance: Optional[List[str]] = None,
    ) -> Tuple[Dict, Dict]:
        """
        Compute training losses for the VQ-VAE.

        The VQ encoder is called in training mode and returns:
            z_q       — quantized latent SparseTensor
            vq_loss   — commitment loss scalar
            info      — (perplexity, indices)

        Everything else (decoder call, geometry losses, rendering losses)
        is identical to ShapeVaeTrainer.training_losses.
        """
        z_q, vq_loss, info = self.training_models['encoder'](vertices, intersected)
        recon, pred_vertice, pred_intersected, subs_gt, subs = \
            self.training_models['decoder'](z_q, intersected)

        terms = edict(loss=0.0)

        # Direct regression losses
        if self.lambda_intersected > 0:
            terms["direct/intersected"] = F.binary_cross_entropy_with_logits(
                pred_intersected.feats.flatten(),
                intersected.feats.flatten().float(),
            )
            terms["loss"] = terms["loss"] + self.lambda_intersected * terms["direct/intersected"]

        if self.lambda_vertice > 0:
            terms["direct/vertice"] = F.mse_loss(pred_vertice.feats, vertices.feats)
            terms["loss"] = terms["loss"] + self.lambda_vertice * terms["direct/vertice"]

        # Subdivision prediction losses
        for i, (sub_gt, sub) in enumerate(zip(subs_gt, subs)):
            terms[f"bce_sub{i}"] = F.binary_cross_entropy_with_logits(
                sub.feats, sub_gt.float()
            )
            terms["loss"] = terms["loss"] + self.lambda_subdiv * terms[f"bce_sub{i}"]

        # Rendering losses
        cameras = self._randomize_camera(len(mesh))
        gt_renders = self._render_batch(
            mesh, **cameras, return_types=['mask', 'normal', 'depth']
        )
        pred_renders = self._render_batch(
            recon, **cameras, return_types=['mask', 'normal', 'depth']
        )
        terms['render/mask'] = l1_loss(pred_renders['mask'], gt_renders['mask'])
        terms['render/depth'] = l1_loss(pred_renders['depth'], gt_renders['depth'])
        terms['render/normal/l1'] = l1_loss(pred_renders['normal'], gt_renders['normal'])
        terms['render/normal/ssim'] = 1 - ssim(pred_renders['normal'], gt_renders['normal'])
        terms['render/normal/lpips'] = lpips(pred_renders['normal'], gt_renders['normal'])
        terms['loss'] = terms['loss'] + (
            self.lambda_mask * terms['render/mask']
            + self.lambda_depth * terms['render/depth']
            + self.lambda_normal * (
                terms['render/normal/l1']
                + self.lambda_ssim * terms['render/normal/ssim']
                + self.lambda_lpips * terms['render/normal/lpips']
            )
        )

        # VQ commitment loss (replaces KL regularisation)
        perplexity, indices = info
        terms["vq/loss"] = vq_loss
        terms["vq/perplexity"] = perplexity   # already .detach()-ed in quantizer
        terms["loss"] = terms["loss"] + self.lambda_vq * vq_loss

        return terms, {}
