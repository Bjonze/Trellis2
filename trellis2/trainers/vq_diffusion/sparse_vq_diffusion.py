"""
Sparse VQ-Diffusion trainer for structured latent shape generation.

Implements discrete categorical diffusion with a [MASK] absorbing state on
sparse voxel grids.  The denoiser predicts x_0 logits and is trained with
cross-entropy loss on masked positions.

Sampling uses iterative posterior demasking following VQ-Diffusion.
"""

from typing import *
import os
import copy
import functools
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from easydict import EasyDict as edict

from ...modules import sparse as sp
from ...utils.general_utils import dict_reduce
from ...utils.data_utils import recursive_to_device, cycle, BalancedResumableSampler
from ..basic import BasicTrainer
from .schedule import MaskAbsorbingSchedule

# Reuse conditioning mixins from flow matching — they only modify get_cond /
# get_inference_cond and are agnostic to the loss formulation.
from ..flow_matching.mixins.classifier_free_guidance import ClassifierFreeGuidanceMixin
from ..flow_matching.mixins.scalar_conditioned import ScalarConditionedMixin


class SparseVQDiffusionTrainer(BasicTrainer):
    """
    Trainer for sparse discrete diffusion with mask-absorbing schedule.

    Additional args (beyond BasicTrainer):
        num_timesteps:   Number of discrete diffusion steps T.
        num_classes:     K + 1 (codebook size + [MASK]).
        mask_loss_weight: Relative weight for loss on MASK vs non-MASK positions.
        auxiliary_loss_weight: Weight for auxiliary x_0 CE on all positions.
        vqvae_ckpt_path: Path to VQVAE encoder checkpoint for codebook loading.
                         Used during snapshot to convert sampled indices back
                         to continuous features for decoder visualisation.
    """

    def __init__(
        self,
        *args,
        num_timesteps: int = 100,
        num_classes: int = 513,
        mask_loss_weight: float = 1.0,
        auxiliary_loss_weight: float = 0.0,
        vqvae_ckpt_path: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.num_timesteps = num_timesteps
        self.num_classes = num_classes
        self.mask_index = num_classes - 1
        self.mask_loss_weight = mask_loss_weight
        self.auxiliary_loss_weight = auxiliary_loss_weight

        self.schedule = MaskAbsorbingSchedule(num_timesteps, num_classes)
        self.schedule.to(self.device)

        # Load VQ codebook for inference-time feature lookup
        self.vq_codebook = None
        if vqvae_ckpt_path is not None:
            self._load_vq_codebook(vqvae_ckpt_path)

    def _load_vq_codebook(self, path: str) -> None:
        """Load codebook from a VQVAE encoder checkpoint."""
        state = torch.load(path, map_location='cpu', weights_only=True)
        for key in state:
            if 'codebook' in key.lower():
                self.vq_codebook = state[key].float()
                return
        # Try nested keys
        for key, val in state.items():
            if isinstance(val, torch.Tensor) and val.ndim == 2:
                if 'quantizer' in key and 'codebook' in key:
                    self.vq_codebook = val.float()
                    return

    # ------------------------------------------------------------------
    # Conditioning interface (overridden by mixins)
    # ------------------------------------------------------------------

    def get_cond(self, cond, **kwargs):
        return cond

    def get_inference_cond(self, cond, **kwargs):
        return {'cond': cond, **kwargs}

    def vis_cond(self, **kwargs):
        return {}

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def prepare_dataloader(self, **kwargs):
        self.data_sampler = BalancedResumableSampler(
            self.dataset,
            shuffle=True,
            batch_size=self.batch_size_per_gpu,
        )
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size_per_gpu,
            num_workers=int(np.ceil(os.cpu_count() / torch.cuda.device_count())),
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
            collate_fn=functools.partial(
                self.dataset.collate_fn, split_size=self.batch_split,
            ),
            sampler=self.data_sampler,
        )
        self.data_iterator = cycle(self.dataloader)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_losses(
        self,
        x_0: sp.SparseTensor,
        indices: torch.LongTensor,
        cond=None,
        **kwargs,
    ) -> Tuple[Dict, Dict]:
        """
        Compute VQ-Diffusion training losses.

        Args:
            x_0:     SparseTensor with continuous feats (used for layout/structure).
            indices: [total_N] clean codebook indices in [0, K-1].
            cond:    [B, F] scalar conditioning features.

        Returns:
            (loss_dict, status_dict)
        """
        indices = indices.to(self.device)
        batch_size = x_0.shape[0]
        layout = x_0.layout

        # Expand per-instance timestep to per-voxel
        t_per_instance = torch.randint(
            0, self.num_timesteps, (batch_size,), device=self.device,
        )
        t_per_voxel = torch.zeros(indices.shape[0], dtype=torch.long, device=self.device)
        for i in range(batch_size):
            t_per_voxel[layout[i]] = t_per_instance[i]

        # Forward diffusion: sample x_t ~ q(x_t | x_0)
        x_t = self.schedule.q_sample(indices, t_per_voxel)

        # Build SparseTensor input for denoiser (feats = indices as float [N, 1])
        x_t_sparse = x_0.replace(x_t.float().unsqueeze(-1))

        # Condition
        cond = self.get_cond(cond, **kwargs)

        # Model prediction: logits [N, num_classes]
        logits = self.training_models['denoiser'](
            x_t_sparse, t_per_instance.float(), cond, **kwargs,
        )
        logits = logits.feats  # [N, num_classes]

        # --- Loss: cross-entropy on masked positions ---
        is_masked = (x_t == self.mask_index)
        terms = edict()

        if is_masked.any():
            masked_logits = logits[is_masked]           # [M, num_classes]
            masked_targets = indices[is_masked]          # [M] in [0, K-1]
            ce_masked = F.cross_entropy(masked_logits, masked_targets)
            terms['ce_masked'] = ce_masked
        else:
            terms['ce_masked'] = torch.tensor(0.0, device=self.device)

        # Optional: auxiliary loss on non-masked positions
        if self.auxiliary_loss_weight > 0.0 and (~is_masked).any():
            unmasked_logits = logits[~is_masked]
            unmasked_targets = indices[~is_masked]
            ce_unmasked = F.cross_entropy(unmasked_logits, unmasked_targets)
            terms['ce_unmasked'] = ce_unmasked
        else:
            terms['ce_unmasked'] = torch.tensor(0.0, device=self.device)

        terms['loss'] = terms['ce_masked'] + self.auxiliary_loss_weight * terms['ce_unmasked']

        # --- Diagnostics ---
        with torch.no_grad():
            mask_ratio = is_masked.float().mean()
            terms['mask_ratio'] = mask_ratio

            # Per-instance accuracy on masked positions
            if is_masked.any():
                preds = logits[is_masked].argmax(dim=-1)
                terms['acc_masked'] = (preds == indices[is_masked]).float().mean()
            else:
                terms['acc_masked'] = torch.tensor(0.0, device=self.device)

            # Log per time-bin metrics
            t_np = t_per_instance.cpu().numpy()
            bins = np.linspace(0, self.num_timesteps, 11)
            time_bin = np.digitize(t_np, bins) - 1
            for b_idx in range(10):
                instances_in_bin = np.where(time_bin == b_idx)[0]
                if len(instances_in_bin) == 0:
                    continue
                bin_ce = []
                for inst_idx in instances_in_bin:
                    s = layout[inst_idx]
                    inst_masked = is_masked[s]
                    if inst_masked.any():
                        inst_logits = logits[s][inst_masked]
                        inst_targets = indices[s][inst_masked]
                        bin_ce.append(F.cross_entropy(inst_logits, inst_targets).item())
                if bin_ce:
                    terms[f'bin_{b_idx}'] = {'ce': np.mean(bin_ce)}

        return terms, {}

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    @torch.no_grad()
    def sample_indices(
        self,
        model: nn.Module,
        coords: torch.IntTensor,
        layout: List[slice],
        batch_size: int,
        cond=None,
        neg_cond=None,
        num_steps: Optional[int] = None,
        guidance_strength: float = 1.0,
        temperature: float = 1.0,
    ) -> torch.LongTensor:
        """
        Sample discrete indices via iterative posterior demasking.

        Args:
            model:    Denoiser model (EMA or training).
            coords:   [total_N, 4] sparse coordinates with batch index.
            layout:   Per-instance voxel slices.
            batch_size: Number of samples in the batch.
            cond:     Conditioning tokens.
            neg_cond: Negative conditioning for CFG.
            num_steps: Override number of sampling steps.
            guidance_strength: CFG guidance strength (1.0 = no guidance).
            temperature: Sampling temperature.

        Returns:
            [total_N] sampled indices in [0, K-1].
        """
        T = num_steps or self.num_timesteps
        device = coords.device
        total_N = coords.shape[0]

        # Start from all-MASK
        x_t = torch.full((total_N,), self.mask_index, dtype=torch.long, device=device)

        # Build timestep-to-voxel mapping
        for step in reversed(range(T)):
            t_per_instance = torch.full((batch_size,), step, dtype=torch.long, device=device)
            t_per_voxel = torch.zeros(total_N, dtype=torch.long, device=device)
            for i in range(batch_size):
                t_per_voxel[layout[i]] = t_per_instance[i]

            # Build SparseTensor input
            x_t_sparse = sp.SparseTensor(
                coords=coords,
                feats=x_t.float().unsqueeze(-1),
            )
            x_t_sparse._shape = torch.Size([batch_size, 1])
            x_t_sparse.register_spatial_cache('layout', layout)

            # Get model logits
            logits = model(x_t_sparse, t_per_instance.float(), cond).feats  # [N, num_classes]

            # Classifier-free guidance
            if guidance_strength != 1.0 and neg_cond is not None:
                logits_uncond = model(
                    x_t_sparse, t_per_instance.float(), neg_cond,
                ).feats
                logits = guidance_strength * logits + (1.0 - guidance_strength) * logits_uncond

            # Apply temperature
            if temperature != 1.0:
                logits = logits / temperature

            if step > 0:
                # Compute x_0 prediction (exclude MASK from prediction targets)
                log_x_0_pred = F.log_softmax(logits[:, :self.mask_index], dim=-1)  # [N, K]

                # Compute posterior q(x_{t-1} | x_t, x_0_pred)
                log_posterior = self.schedule.log_q_posterior(
                    log_x_0_pred, x_t, t_per_voxel,
                )  # [N, num_classes]

                # Sample from posterior
                x_t = self.schedule.gumbel_sample(log_posterior)
            else:
                # At t=0: take argmax over non-MASK classes
                x_t = logits[:, :self.mask_index].argmax(dim=-1)

        return x_t

    # ------------------------------------------------------------------
    # Snapshot (evaluation visualisation)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def run_snapshot(
        self,
        num_samples: int,
        batch_size: int,
        verbose: bool = False,
    ) -> Dict:
        dataloader = DataLoader(
            self.eval_dataset,
            batch_size=num_samples,
            shuffle=True,
            num_workers=0,
            collate_fn=self.eval_dataset.collate_fn if hasattr(self.eval_dataset, 'collate_fn') else None,
        )
        data = next(iter(dataloader))

        sample_list = []
        cond_vis_list = []

        for i in range(0, num_samples, batch_size):
            batch_data = {k: v[i:i+batch_size] for k, v in data.items()}
            batch_data = recursive_to_device(batch_data, 'cuda')
            cond_vis_list.append(self.vis_cond(**batch_data))

            x_0 = batch_data['x_0']
            bs = x_0.shape[0]

            # Prepare conditioning
            cond_kwargs = {k: v for k, v in batch_data.items() if k not in ['x_0', 'indices', 'instance']}
            args = self.get_inference_cond(**cond_kwargs)
            cond = args.pop('cond', None)
            neg_cond = args.pop('neg_cond', None)

            # Sample indices
            sampled_indices = self.sample_indices(
                model=self.models['denoiser'],
                coords=x_0.coords.clone(),
                layout=x_0.layout,
                batch_size=bs,
                cond=cond,
                neg_cond=neg_cond,
                guidance_strength=3.0,
            )

            # Convert sampled indices to continuous features for visualisation
            if self.vq_codebook is not None:
                sampled_feats = F.embedding(
                    sampled_indices, self.vq_codebook.to(sampled_indices.device),
                )
            else:
                # Fallback: use the ground-truth continuous features (won't reflect sample quality)
                sampled_feats = x_0.feats.clone()

            sampled_sparse = sp.SparseTensor(
                coords=x_0.coords.clone(),
                feats=sampled_feats,
            )
            sampled_sparse._shape = x_0._shape
            sampled_sparse.register_spatial_cache('layout', list(x_0.layout))
            sample_list.append(sampled_sparse)

        sample = sp.sparse_cat(sample_list)

        sample_gt = {k: v for k, v in data.items()}
        sample_out = {k: v if k != 'x_0' else sample for k, v in data.items()}

        sample_dict = {
            'sample_gt': {'value': sample_gt, 'type': 'sample'},
            'sample': {'value': sample_out, 'type': 'sample'},
        }
        sample_dict.update(dict_reduce(cond_vis_list, None, {
            'value': lambda x: torch.cat(x, dim=0),
            'type': lambda x: x[0],
        }))
        return sample_dict


# ======================================================================
# Composed trainer classes (mixin pattern matches flow matching trainers)
# ======================================================================

class SparseVQDiffusionCFGTrainer(ClassifierFreeGuidanceMixin, SparseVQDiffusionTrainer):
    """VQ-Diffusion trainer with classifier-free guidance."""

    def get_sampler(self, **kwargs):
        # VQ-Diffusion does not use a continuous-flow sampler.
        # Sampling is handled by sample_indices() inside run_snapshot().
        return None


class ScalarConditionedSparseVQDiffusionCFGTrainer(
    ScalarConditionedMixin, SparseVQDiffusionCFGTrainer,
):
    """Scalar-conditioned VQ-Diffusion trainer with classifier-free guidance."""
    pass
