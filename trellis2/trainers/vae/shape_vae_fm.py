from typing import *
import torch
import torch.nn.functional as F
from easydict import EasyDict as edict

from ...modules import sparse as sp
from ...representations import Mesh
from ...utils.loss_utils import l1_loss, ssim, lpips
from .shape_vae import ShapeVaeTrainer


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """
    Focal loss for binary classification (Lin et al., 2017).

    Down-weights easy examples so the network focuses on hard,
    borderline intersection-flag predictions.
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    p = torch.sigmoid(logits)
    pt = p * targets + (1 - p) * (1 - targets)
    focal_weight = (1 - pt) ** gamma
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (alpha_t * focal_weight * bce).mean()


class ShapeVaeFMTrainer(ShapeVaeTrainer):
    """
    Shape VAE trainer with Focal loss + Multi-view hole-detection mask loss.

    Changes over ShapeVaeTrainer:
      - Intersection flag loss uses focal loss instead of BCE.
      - Renders ``num_views`` random views per sample (instead of 1).
      - Adds an asymmetric hole-detection mask penalty that only fires
        where the GT mask is solid but the predicted mask is empty.

    Extra constructor arguments:
        focal_alpha (float): Focal loss alpha (class balance). Default 0.25.
        focal_gamma (float): Focal loss gamma (focusing). Default 2.0.
        num_views (int): Number of random camera views per sample. Default 4.
        lambda_hole (float): Weight for the hole-detection mask loss. Default 2.0.
    """

    def __init__(
        self,
        *args,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        num_views: int = 4,
        lambda_hole: float = 2.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.num_views = num_views
        self.lambda_hole = lambda_hole

    def training_losses(
        self,
        vertices: sp.SparseTensor,
        intersected: sp.SparseTensor,
        mesh: List[Mesh],
        instance: Optional[List[str]] = None,
    ) -> Tuple[Dict, Dict]:
        z, mean, logvar = self.training_models['encoder'](
            vertices, intersected, sample_posterior=True, return_raw=True
        )
        recon, pred_vertice, pred_intersected, subs_gt, subs = \
            self.training_models['decoder'](z, intersected)

        terms = edict(loss=0.0)

        # ---- direct regression (focal loss for intersection flags) ----
        if self.lambda_intersected > 0:
            terms["direct/intersected"] = focal_bce_with_logits(
                pred_intersected.feats.flatten(),
                intersected.feats.flatten().float(),
                alpha=self.focal_alpha,
                gamma=self.focal_gamma,
            )
            terms["loss"] = terms["loss"] + self.lambda_intersected * terms["direct/intersected"]

        if self.lambda_vertice > 0:
            terms["direct/vertice"] = F.mse_loss(pred_vertice.feats, vertices.feats)
            terms["loss"] = terms["loss"] + self.lambda_vertice * terms["direct/vertice"]

        # ---- subdivision prediction loss ----
        for i, (sub_gt, sub) in enumerate(zip(subs_gt, subs)):
            terms[f"bce_sub{i}"] = F.binary_cross_entropy_with_logits(
                sub.feats, sub_gt.float()
            )
            terms["loss"] = terms["loss"] + self.lambda_subdiv * terms[f"bce_sub{i}"]

        # ---- multi-view rendering losses ----
        # Accumulate over num_views random viewpoints per sample.
        acc_mask = 0.0
        acc_depth = 0.0
        acc_normal_l1 = 0.0
        acc_normal_ssim = 0.0
        acc_normal_lpips = 0.0
        acc_hole = 0.0

        for _ in range(self.num_views):
            cameras = self._randomize_camera(len(mesh))
            gt_renders = self._render_batch(mesh, **cameras, return_types=['mask', 'normal', 'depth'])
            pred_renders = self._render_batch(recon, **cameras, return_types=['mask', 'normal', 'depth'])

            acc_mask = acc_mask + l1_loss(pred_renders['mask'], gt_renders['mask'])
            acc_depth = acc_depth + l1_loss(pred_renders['depth'], gt_renders['depth'])
            acc_normal_l1 = acc_normal_l1 + l1_loss(pred_renders['normal'], gt_renders['normal'])
            acc_normal_ssim = acc_normal_ssim + (1 - ssim(pred_renders['normal'], gt_renders['normal']))
            acc_normal_lpips = acc_normal_lpips + lpips(pred_renders['normal'], gt_renders['normal'])

            # Asymmetric hole-detection: penalise pixels where GT is solid
            # but the prediction has a hole (background showing through).
            hole_mask = gt_renders['mask'] * (1.0 - pred_renders['mask'])
            gt_area = gt_renders['mask'].sum().clamp(min=1.0)
            acc_hole = acc_hole + hole_mask.sum() / gt_area

        nv = self.num_views
        terms['render/mask'] = acc_mask / nv
        terms['render/depth'] = acc_depth / nv
        terms['render/normal/l1'] = acc_normal_l1 / nv
        terms['render/normal/ssim'] = acc_normal_ssim / nv
        terms['render/normal/lpips'] = acc_normal_lpips / nv
        terms['render/hole'] = acc_hole / nv

        terms['loss'] = terms['loss'] + (
            self.lambda_mask * terms['render/mask']
            + self.lambda_depth * terms['render/depth']
            + self.lambda_normal * (
                terms['render/normal/l1']
                + self.lambda_ssim * terms['render/normal/ssim']
                + self.lambda_lpips * terms['render/normal/lpips']
            )
            + self.lambda_hole * terms['render/hole']
        )

        # ---- KL regularization ----
        terms["kl"] = 0.5 * torch.mean(mean.pow(2) + logvar.exp() - logvar - 1)
        terms["loss"] = terms["loss"] + self.lambda_kl * terms["kl"]

        return terms, {}
