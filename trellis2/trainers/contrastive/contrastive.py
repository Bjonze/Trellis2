"""
SimCLR-style contrastive learning trainer for sparse 3D shape representations.

Expects a single 'encoder' model (FlexiDualGridContrastiveEncoder) and a dataset
that returns two augmented views per sample (ContrastiveOvoxFlexiDualGridDataset).
"""

from typing import *
import os
import functools

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader
from easydict import EasyDict as edict

from ..basic import BasicTrainer
from ...modules import sparse as sp
from ...utils.data_utils import recursive_to_device, cycle, BalancedResumableSampler


class ContrastiveTrainer(BasicTrainer):
    """
    SimCLR-style contrastive learning trainer.

    Args:
        models (dict): Must contain key 'encoder' pointing to a
                       FlexiDualGridContrastiveEncoder (or compatible).
        dataset: ContrastiveOvoxFlexiDualGridDataset (or compatible) — must return
                 'view1_vertices', 'view1_intersected', 'view2_vertices',
                 'view2_intersected' SparseTensors per sample.
        temperature (float): NT-Xent temperature. Default 0.07.
        gather_distributed (bool): Gather projections across all GPUs before
                                   computing the loss (larger effective batch).
                                   Default True.
        All other args: forwarded to BasicTrainer.
    """

    def __init__(
        self,
        *args,
        temperature: float = 0.07,
        gather_distributed: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.temperature = temperature
        self.gather_distributed = gather_distributed

    def prepare_dataloader(self, **kwargs):
        """Set up the DataLoader with balanced sampling and the dataset's collate_fn."""
        self.data_sampler = BalancedResumableSampler(
            self.dataset,
            shuffle=True,
            batch_size=self.batch_size_per_gpu,
        )
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size_per_gpu,
            num_workers=int(np.ceil(os.cpu_count() / max(torch.cuda.device_count(), 1))),
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
            collate_fn=functools.partial(
                self.dataset.collate_fn, split_size=self.batch_split
            ),
            sampler=self.data_sampler,
        )
        self.data_iterator = cycle(self.dataloader)

    def training_losses(
        self,
        view1_vertices: sp.SparseTensor,
        view1_intersected: sp.SparseTensor,
        view2_vertices: sp.SparseTensor,
        view2_intersected: sp.SparseTensor,
        instance: Optional[List[str]] = None,
    ) -> Tuple[Dict, Dict]:
        """
        Compute NT-Xent contrastive loss between two augmented views.

        Args:
            view1_vertices:    SparseTensor — augmented view 1 vertex positions
            view1_intersected: SparseTensor — augmented view 1 intersection flags
            view2_vertices:    SparseTensor — augmented view 2 vertex positions
            view2_intersected: SparseTensor — augmented view 2 intersection flags
            instance: list of instance names (unused, for compatibility)

        Returns:
            (terms dict with 'loss', extras dict)
        """
        # Encode both views with the shared encoder
        z1, repr1 = self.training_models['encoder'](view1_vertices, view1_intersected)
        z2, repr2 = self.training_models['encoder'](view2_vertices, view2_intersected)

        # Gather projections across all GPUs for a larger effective batch
        if self.gather_distributed and dist.is_initialized() and self.world_size > 1:
            z1_all = self._all_gather_with_grad(z1)
            z2_all = self._all_gather_with_grad(z2)
        else:
            z1_all, z2_all = z1, z2

        loss = self._nt_xent_loss(z1_all, z2_all)

        terms = edict(loss=loss)

        return terms, {}

    def _nt_xent_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        NT-Xent (Normalized Temperature-scaled Cross-Entropy) loss.

        Given B pairs of L2-normalized projections (z1, z2), each element i in z1
        is a positive pair with element i in z2 and vice versa. All other 2(B-1)
        combinations are negatives.

        Args:
            z1: (B, D) L2-normalized projections from view 1
            z2: (B, D) L2-normalized projections from view 2

        Returns:
            Scalar loss.
        """
        B = z1.shape[0]
        z = torch.cat([z1, z2], dim=0)   # (2B, D)

        # Pairwise cosine similarity (vectors are already L2-normalized)
        sim = torch.mm(z, z.t()) / self.temperature   # (2B, 2B)

        # Mask out self-similarity on the diagonal
        mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
        sim.masked_fill_(mask, float('-inf'))

        # Positive pair labels:
        #   row i in [0, B)   -> positive is row i+B
        #   row i in [B, 2B)  -> positive is row i-B
        labels = torch.cat([
            torch.arange(B, 2 * B, device=z.device),
            torch.arange(0, B, device=z.device),
        ])   # (2B,)

        loss = F.cross_entropy(sim, labels)
        return loss

    def _all_gather_with_grad(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        All-gather a tensor from all ranks, preserving gradients for the local shard.

        Args:
            tensor: (B, D) tensor on the current rank

        Returns:
            (world_size * B, D) tensor with gradients flowing through the local shard
        """
        gathered = [torch.zeros_like(tensor) for _ in range(self.world_size)]
        dist.all_gather(gathered, tensor.detach())
        # Replace the local shard with the original tensor to keep gradients
        gathered[self.rank] = tensor
        return torch.cat(gathered, dim=0)

    @torch.no_grad()
    def run_snapshot(
        self,
        num_samples: int,
        batch_size: int,
        verbose: bool = False,
    ) -> Dict:
        """
        Compute a pairwise cosine similarity matrix over eval samples.

        The diagonal should be close to 1 for a well-trained encoder; off-diagonal
        elements reflect learned shape similarities.

        Returns a dict with a 'similarity' heatmap image.
        """
        dataloader = DataLoader(
            self.eval_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=1,
            collate_fn=self.eval_dataset.collate_fn
            if hasattr(self.eval_dataset, 'collate_fn')
            else None,
        )

        representations = []
        self.models['encoder'].eval()

        for _ in range(0, num_samples, batch_size):
            batch = min(batch_size, num_samples - len(representations) * batch_size
                        if representations else batch_size)
            if batch <= 0:
                break
            data = next(iter(dataloader))
            args = recursive_to_device(data, self.device)

            _, repr_ = self.models['encoder'](
                args['view1_vertices'], args['view1_intersected']
            )
            representations.append(repr_)

            if sum(r.shape[0] for r in representations) >= num_samples:
                break

        self.models['encoder'].train()

        if not representations:
            return {}

        reps = torch.cat(representations, dim=0)[:num_samples]   # (M, C)
        reps = F.normalize(reps, dim=-1)

        # Pairwise cosine similarity matrix -> heatmap image
        sim_matrix = torch.mm(reps, reps.t())   # (M, M)

        # Normalize to [0, 1] for visualization
        sim_img = (sim_matrix.unsqueeze(0) + 1.0) / 2.0   # (1, M, M)
        # Expand to 3-channel image by repeating
        sim_img = sim_img.expand(3, -1, -1)   # (3, M, M)

        return {
            'similarity': {'value': sim_img.unsqueeze(0), 'type': 'image'},
        }
