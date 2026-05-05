"""
Contrastive learning dataset for O-Voxel FlexiDualGrid shapes.

Returns two independently-augmented views of each sample for SimCLR-style
contrastive training. Does not load meshes (no reconstruction loss needed).
"""

import os
import glob
import json
from typing import *

import numpy as np
import torch
from torch.utils.data import Dataset

from ..modules import sparse as sp
from ..utils.data_utils import load_balanced_group_indices
from .augmentations import apply_augmentations
from .ovox_flexi_dual_grid import OvoxFlexiDualGridDataset


class ContrastiveOvoxFlexiDualGridDataset(Dataset):
    """
    Contrastive variant of OvoxFlexiDualGridDataset.

    Each call to __getitem__ returns two independently-augmented views of the
    same shape as SparseTensors. No mesh loading is performed.

    Args:
        roots: Directory or directories containing .npz o-voxel files.
        resolution: Expected grid resolution. Inferred from files if None.
        max_active_voxels: Filter out samples with more voxels than this.
        file_pattern: Glob pattern to match files (default: '*.npz').
        elastic_config: Kwargs for elastic_deformation augmentation, or None to skip.
        cutout_config: Kwargs for random_cubic_cutout augmentation, or None to skip.
    """

    def __init__(
        self,
        roots,
        resolution: Optional[int] = None,
        max_active_voxels: Optional[int] = None,
        file_pattern: str = '*.npz',
        elastic_config: Optional[dict] = None,
        cutout_config: Optional[dict] = None,
    ):
        super().__init__()
        self.roots = OvoxFlexiDualGridDataset._parse_roots(roots)
        self.file_pattern = file_pattern
        self.max_active_voxels = max_active_voxels
        self.elastic_config = elastic_config
        self.cutout_config = cutout_config
        self.value_range = (0, 1)

        self.files = []
        for root in self.roots:
            if not os.path.isdir(root):
                raise FileNotFoundError(f'Root directory not found: {root}')
            self.files.extend(sorted(glob.glob(os.path.join(root, file_pattern))))

        if len(self.files) == 0:
            raise FileNotFoundError(
                f'No files matching {file_pattern} found in: {self.roots}'
            )

        self.resolution = resolution
        self.loads = []
        filtered_files = []
        inferred_resolution = None

        for path in self.files:
            with np.load(path) as data:
                voxel_indices = data['voxel_indices']
                load = int(len(voxel_indices))
                file_resolution = int(voxel_indices.max()) + 1

            if inferred_resolution is None:
                inferred_resolution = file_resolution
            elif inferred_resolution != file_resolution:
                raise ValueError(
                    f'Mixed resolutions in dataset. Expected {inferred_resolution}, '
                    f'got {file_resolution} in {path}'
                )

            if self.resolution is not None and self.resolution != file_resolution:
                raise ValueError(
                    f'Resolution mismatch for {path}. '
                    f'Expected {self.resolution}, got {file_resolution}'
                )

            if self.max_active_voxels is not None and load > self.max_active_voxels:
                continue

            filtered_files.append(path)
            self.loads.append(load)

        self.files = filtered_files
        if len(self.files) == 0:
            raise ValueError('No files remain after filtering.')

        self.resolution = inferred_resolution if self.resolution is None else self.resolution

    def _load_raw(self, path: str):
        """Load raw tensors from a .npz file."""
        with np.load(path) as data:
            voxel_indices = torch.from_numpy(data['voxel_indices']).int()
            # Use the parent class's decode methods via delegation
            dual_vertices = OvoxFlexiDualGridDataset._decode_dual_vertices(
                self, voxel_indices, data['dual_vertices']
            )
            intersected = OvoxFlexiDualGridDataset._decode_intersected(
                data['intersected']
            )
        return voxel_indices, dual_vertices, intersected

    def _decode_dual_vertices(self, voxel_indices: torch.Tensor, dual_vertices: np.ndarray) -> torch.Tensor:
        """Decode dual vertices to local [0, 1] coordinates (delegates to parent logic)."""
        dual_vertices = torch.from_numpy(dual_vertices).float()
        voxel_indices_f = voxel_indices.float()

        global_to_local = dual_vertices * self.resolution - voxel_indices_f
        if torch.all(global_to_local >= -1e-3) and torch.all(global_to_local <= 1 + 1e-3):
            dual_vertices = global_to_local
        elif not (torch.all(dual_vertices >= -1e-3) and torch.all(dual_vertices <= 1 + 1e-3)):
            raise ValueError(
                'dual_vertices are neither valid global nor valid local coordinates in [0, 1].'
            )

        return torch.clamp(dual_vertices, 0.0, 1.0)

    def _build_sparse_tensor(
        self,
        voxel_indices: torch.Tensor,
        dual_vertices: torch.Tensor,
        intersected: torch.Tensor,
    ) -> Tuple[sp.SparseTensor, sp.SparseTensor]:
        """Build a (vertices, intersected) pair of SparseTensors from raw data."""
        coords = torch.cat([
            torch.zeros_like(voxel_indices[:, :1]),
            voxel_indices,
        ], dim=-1)
        vertices_sp = sp.SparseTensor(dual_vertices, coords)
        intersected_sp = vertices_sp.replace(intersected)
        return vertices_sp, intersected_sp

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index) -> Dict[str, Any]:
        path = self.files[index]
        instance = os.path.splitext(os.path.basename(path))[0]

        # Load raw data
        with np.load(path) as data:
            voxel_indices = torch.from_numpy(data['voxel_indices']).int()
            dual_vertices = self._decode_dual_vertices(voxel_indices, data['dual_vertices'])
            intersected = OvoxFlexiDualGridDataset._decode_intersected(data['intersected'])

        # Generate two independently-augmented views
        vi1, dv1, inter1 = apply_augmentations(
            voxel_indices, dual_vertices, intersected,
            self.resolution,
            elastic_config=self.elastic_config,
            cutout_config=self.cutout_config,
        )
        vi2, dv2, inter2 = apply_augmentations(
            voxel_indices, dual_vertices, intersected,
            self.resolution,
            elastic_config=self.elastic_config,
            cutout_config=self.cutout_config,
        )

        v1_sp, i1_sp = self._build_sparse_tensor(vi1, dv1, inter1)
        v2_sp, i2_sp = self._build_sparse_tensor(vi2, dv2, inter2)

        return {
            'view1_vertices': v1_sp,
            'view1_intersected': i1_sp,
            'view2_vertices': v2_sp,
            'view2_intersected': i2_sp,
            'instance': instance,
        }

    def __str__(self) -> str:
        lines = [
            self.__class__.__name__,
            f'  - Total instances: {len(self)}',
            f'  - Resolution: {self.resolution}',
            f'  - Roots: {", ".join(self.roots)}',
        ]
        if self.max_active_voxels is not None:
            lines.append(f'  - Max active voxels: {self.max_active_voxels}')
        if self.elastic_config is not None:
            lines.append(f'  - Elastic deformation: {self.elastic_config}')
        if self.cutout_config is not None:
            lines.append(f'  - Cubic cutout: {self.cutout_config}')
        return '\n'.join(lines)

    @staticmethod
    def collate_fn(batch: List[Dict], split_size: Optional[int] = None) -> Any:
        """
        Collate a list of samples into a batch (or list of micro-batches).

        Uses view1_vertices load for balanced splitting.
        """
        if split_size is None:
            group_idx = [list(range(len(batch)))]
        else:
            group_idx = load_balanced_group_indices(
                [b['view1_vertices'].feats.shape[0] for b in batch],
                split_size,
            )

        packs = []
        for group in group_idx:
            sub_batch = [batch[i] for i in group]
            pack = {}

            keys = list(sub_batch[0].keys())
            for k in keys:
                if isinstance(sub_batch[0][k], torch.Tensor):
                    pack[k] = torch.stack([b[k] for b in sub_batch])
                elif isinstance(sub_batch[0][k], sp.SparseTensor):
                    pack[k] = sp.sparse_cat([b[k] for b in sub_batch], dim=0)
                elif isinstance(sub_batch[0][k], list):
                    pack[k] = sum([b[k] for b in sub_batch], [])
                else:
                    pack[k] = [b[k] for b in sub_batch]

            packs.append(pack)

        if split_size is None:
            return packs[0]
        return packs
