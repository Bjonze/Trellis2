"""
Scalar-conditioned shape-latent dataset for VQ-Diffusion training.

Each sample contains:
  - coords:   [N, 3]  sparse voxel coordinates
  - feats:    [N, C]  continuous codebook features (for decoder visualisation)
  - indices:  [N]     codebook index per voxel (training target)
  - cond:     [F]     scalar conditioning features
"""

import os
import glob
import json
from typing import *
import numpy as np
import torch
from torch.utils.data import Dataset
from ..modules.sparse import SparseTensor
from ..utils.data_utils import load_balanced_group_indices
from .structured_latent_shape import SLatShapeVisMixin


class ScalarConditionedSLatShapeVQ(SLatShapeVisMixin, Dataset):
    """
    Shape-latent VQ dataset conditioned on external scalar feature vectors.

    Loads pre-encoded latent files containing ``coords``, ``feats``, and
    ``indices`` arrays (produced by ``data_toolkit/encode_shape_latent_ovox.py``
    with a VQ encoder).

    Continuous ``feats`` are kept un-normalised (they are codebook vectors
    already in the decoder's feature space) and are used only for ground-truth
    visualisation.  The ``indices`` are the training targets.

    Args:
        roots:             Directory containing latent ``.npz`` files.
        resolution:        Render resolution for visualisation.
        conditioning_root: Directory containing scalar-feature ``.npz`` files.
        feature_names:     Ordered list of scalar feature names.
        instance_list:     Filter to specific instances.
        file_pattern:      Glob for latent files.
        conditioning_suffixes_to_strip: Suffixes removed from latent stems for matching.
        max_tokens:        Maximum voxel count per sample.
    """

    def __init__(
        self,
        roots: str,
        *,
        resolution: int,
        conditioning_root: str,
        feature_names: Optional[List[str]] = None,
        instance_list: Optional[Union[str, List[str]]] = None,
        file_pattern: str = '*.npz',
        conditioning_suffixes_to_strip: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
        pretrained_slat_dec: str = 'microsoft/TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16',
        slat_dec_path: Optional[str] = None,
        slat_dec_ckpt: Optional[str] = None,
    ):
        # SLatShapeVisMixin stores decoder info for snapshot visualisation.
        # We explicitly set normalization=None so decode_latent won't rescale.
        super().__init__(
            pretrained_slat_dec=pretrained_slat_dec,
            slat_dec_path=slat_dec_path,
            slat_dec_ckpt=slat_dec_ckpt,
        )
        self.latent_root = roots
        self.resolution = resolution
        self.conditioning_root = conditioning_root
        self.file_pattern = file_pattern
        self.conditioning_suffixes_to_strip = conditioning_suffixes_to_strip or ['_ovox']
        self.max_tokens = max_tokens
        self.normalization = None
        self.value_range = (0, 1)
        allowed_instances = self._load_instance_list(instance_list)

        latent_paths = sorted(glob.glob(os.path.join(self.latent_root, file_pattern)))
        if not latent_paths:
            raise ValueError(f'No latent files found in {self.latent_root}')

        self.records = []
        for latent_path in latent_paths:
            instance = self._latent_path_to_instance(latent_path)
            if allowed_instances is not None and instance not in allowed_instances:
                continue
            cond_path = os.path.join(self.conditioning_root, f'{instance}.npz')
            if not os.path.exists(cond_path):
                continue
            if self.max_tokens is not None:
                with np.load(latent_path) as d:
                    if d['coords'].shape[0] > self.max_tokens:
                        continue
            self.records.append({
                'instance': instance,
                'latent_path': latent_path,
                'cond_path': cond_path,
            })

        if not self.records:
            raise ValueError(
                f'No matching latent/conditioning pairs found between '
                f'{self.latent_root} and {self.conditioning_root}'
            )

        self.feature_names = feature_names or self._infer_feature_names(self.records[0]['cond_path'])
        self.num_features = len(self.feature_names)
        self.instances = [r['instance'] for r in self.records]
        self.loads = []
        for r in self.records:
            with np.load(r['latent_path']) as d:
                self.loads.append(int(d['coords'].shape[0]))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _latent_path_to_instance(self, latent_path: str) -> str:
        stem = os.path.splitext(os.path.basename(latent_path))[0]
        for suffix in self.conditioning_suffixes_to_strip:
            if stem.endswith(suffix):
                stem = stem[:-len(suffix)]
        return stem

    def _load_instance_list(self, instance_list: Optional[Union[str, List[str]]]) -> Optional[Set[str]]:
        if instance_list is None:
            return None
        if isinstance(instance_list, list):
            return set(instance_list)
        if os.path.exists(instance_list):
            with open(instance_list, 'r') as f:
                return {line.strip() for line in f if line.strip()}
        path_like = (
            instance_list.endswith('.txt')
            or os.path.sep in instance_list
            or (os.path.altsep is not None and os.path.altsep in instance_list)
        )
        if path_like:
            raise FileNotFoundError(f'instance_list file not found: {instance_list}')
        return {item.strip() for item in instance_list.split(',') if item.strip()}

    def _infer_feature_names(self, cond_path: str) -> List[str]:
        with np.load(cond_path) as d:
            return [k for k in d.files if k != 'filename']

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with np.load(record['latent_path']) as d:
            coords = torch.tensor(d['coords']).int()
            feats = torch.tensor(d['feats']).float()
            indices = torch.tensor(d['indices']).long()

        with np.load(record['cond_path']) as d:
            cond = torch.tensor([
                float(d[name]) for name in self.feature_names
            ], dtype=torch.float32)

        return {
            'coords': coords,      # [N, 3]
            'feats': feats,         # [N, C]  continuous (un-normalised)
            'indices': indices,     # [N]     codebook indices
            'cond': cond,           # [F]
            'instance': record['instance'],
        }

    def __str__(self):
        lines = [
            self.__class__.__name__,
            f'  - Total instances: {len(self)}',
            f'  - Latent root: {self.latent_root}',
            f'  - Conditioning root: {self.conditioning_root}',
            f'  - Num scalar features: {self.num_features}',
        ]
        if self.max_tokens is not None:
            lines.append(f'  - Max tokens: {self.max_tokens}')
        return '\n'.join(lines)

    @staticmethod
    def collate_fn(batch, split_size=None):
        """
        Collate a list of samples into batched tensors.

        Returns a dict (or list of dicts when ``split_size`` is set) with:
          ``x_0``      : SparseTensor (feats = continuous codebook features)
          ``indices``  : LongTensor [total_N] codebook indices
          ``cond``     : FloatTensor [B, F]
          ``instance`` : list of str
        """
        if split_size is None:
            group_idx = [list(range(len(batch)))]
        else:
            group_idx = load_balanced_group_indices(
                [b['coords'].shape[0] for b in batch], split_size,
            )

        packs = []
        for group in group_idx:
            sub_batch = [batch[i] for i in group]
            pack = {}
            coords_list = []
            feats_list = []
            indices_list = []
            layout = []
            start = 0
            for i, b in enumerate(sub_batch):
                n = b['coords'].shape[0]
                batch_col = torch.full((n, 1), i, dtype=torch.int32)
                coords_list.append(torch.cat([batch_col, b['coords']], dim=-1))
                feats_list.append(b['feats'])
                indices_list.append(b['indices'])
                layout.append(slice(start, start + n))
                start += n

            coords = torch.cat(coords_list)
            feats = torch.cat(feats_list)
            pack['x_0'] = SparseTensor(coords=coords, feats=feats)
            pack['x_0']._shape = torch.Size([len(group), *sub_batch[0]['feats'].shape[1:]])
            pack['x_0'].register_spatial_cache('layout', layout)

            pack['indices'] = torch.cat(indices_list)
            pack['cond'] = torch.stack([b['cond'] for b in sub_batch])
            pack['instance'] = [b['instance'] for b in sub_batch]

            packs.append(pack)

        return packs[0] if split_size is None else packs
