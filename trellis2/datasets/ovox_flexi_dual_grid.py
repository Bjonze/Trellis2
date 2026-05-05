import os
import glob
import json
from typing import *

import numpy as np
import torch
import trimesh
import utils3d
from torch.utils.data import Dataset

from ..modules import sparse as sp
from ..renderers import MeshRenderer
from ..representations import Mesh
from ..utils.data_utils import load_balanced_group_indices


class OvoxFlexiDualGridVisMixin:
    @torch.no_grad()
    def visualize_sample(self, x: dict):
        mesh = x['mesh']

        renderer = MeshRenderer({'near': 1, 'far': 3}, device='cuda')
        renderer.rendering_options.resolution = 512
        renderer.rendering_options.ssaa = 4

        yaws = [0, np.pi / 2, np.pi, 3 * np.pi / 2]
        yaws_offset = np.random.uniform(-np.pi / 4, np.pi / 4)
        yaws = [y + yaws_offset for y in yaws]
        pitch = [np.random.uniform(-np.pi / 4, np.pi / 4) for _ in range(4)]

        exts = []
        ints = []
        for yaw, pitch in zip(yaws, pitch):
            orig = torch.tensor([
                np.sin(yaw) * np.cos(pitch),
                np.cos(yaw) * np.cos(pitch),
                np.sin(pitch),
            ]).float().cuda() * 2
            fov = torch.deg2rad(torch.tensor(30)).cuda()
            extrinsics = utils3d.torch.extrinsics_look_at(
                orig,
                torch.tensor([0, 0, 0]).float().cuda(),
                torch.tensor([0, 0, 1]).float().cuda(),
            )
            intrinsics = utils3d.torch.intrinsics_from_fov(fov_x=fov, fov_y=fov)
            exts.append(extrinsics)
            ints.append(intrinsics)

        images = []
        for m in mesh:
            image = torch.zeros(3, 1024, 1024).cuda()
            tile = [2, 2]
            for j, (ext, intr) in enumerate(zip(exts, ints)):
                image[:, 512 * (j // tile[1]):512 * (j // tile[1] + 1), 512 * (j % tile[1]):512 * (j % tile[1] + 1)] = \
                    renderer.render(m.cuda(), ext, intr)['normal']
            images.append(image)
        images = torch.stack(images)

        return images


class OvoxFlexiDualGridDataset(OvoxFlexiDualGridVisMixin, Dataset):
    """
    Flexible dual-grid dataset backed by O-Voxel ``.npz`` files.

    Each file is expected to contain:
        - ``voxel_indices``: ``(N, 3)`` integer voxel coordinates
        - ``dual_vertices``: ``(N, 3)`` dual-vertex positions
        - ``intersected``: ``(N, 3)`` bool flags or packed edge flags

    The stored ``dual_vertices`` can be either:
        - global coordinates in ``[0, 1]`` over the full grid, or
        - local coordinates in ``[0, 1]`` inside each occupied voxel.
    """

    def __init__(
        self,
        roots,
        mesh_root: str,
        resolution: Optional[int] = None,
        max_active_voxels: Optional[int] = None,
        file_pattern: str = '*.npz',
    ):
        super().__init__()
        self.roots = self._parse_roots(roots)
        self.mesh_root = mesh_root
        self.file_pattern = file_pattern
        self.max_active_voxels = max_active_voxels
        self.value_range = (0, 1)

        if not os.path.isdir(self.mesh_root):
            raise FileNotFoundError(f'Mesh directory not found: {self.mesh_root}')

        self.files = []
        for root in self.roots:
            if not os.path.isdir(root):
                raise FileNotFoundError(f'Root directory not found: {root}')
            self.files.extend(sorted(glob.glob(os.path.join(root, file_pattern))))

        if len(self.files) == 0:
            raise FileNotFoundError(f'No files matching {file_pattern} found in: {self.roots}')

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
                    f'Found mixed resolutions in dataset. Expected {inferred_resolution}, got {file_resolution} in {path}'
                )

            if self.resolution is not None and self.resolution != file_resolution:
                raise ValueError(
                    f'Resolution mismatch for {path}. Expected {self.resolution}, got {file_resolution}'
                )

            if self.max_active_voxels is not None and load > self.max_active_voxels:
                continue

            filtered_files.append(path)
            self.loads.append(load)

        self.files = filtered_files
        if len(self.files) == 0:
            raise ValueError('No files remain after filtering.')

        self.resolution = inferred_resolution if self.resolution is None else self.resolution

    @staticmethod
    def _parse_roots(roots) -> List[str]:
        if isinstance(roots, str):
            try:
                parsed = json.loads(roots)
                if isinstance(parsed, str):
                    return [parsed]
                if isinstance(parsed, list):
                    return parsed
            except Exception:
                pass
            return [r for r in roots.split(',') if r]
        if isinstance(roots, (list, tuple)):
            return list(roots)
        raise TypeError(f'Unsupported roots type: {type(roots)}')

    @staticmethod
    def _decode_intersected(intersected: np.ndarray) -> torch.Tensor:
        intersected = torch.from_numpy(intersected)
        if intersected.ndim == 1:
            intersected = intersected[:, None]
        if intersected.shape[-1] == 1:
            intersected = torch.cat([
                intersected % 2,
                intersected // 2 % 2,
                intersected // 4 % 2,
            ], dim=-1)
        elif intersected.shape[-1] != 3:
            raise ValueError(f'Expected intersected to have shape (N,), (N,1), or (N,3), got {tuple(intersected.shape)}')
        return intersected.bool()

    def _decode_dual_vertices(self, voxel_indices: torch.Tensor, dual_vertices: np.ndarray) -> torch.Tensor:
        dual_vertices = torch.from_numpy(dual_vertices).float()
        voxel_indices_f = voxel_indices.float()

        global_to_local = dual_vertices * self.resolution - voxel_indices_f
        if torch.all(global_to_local >= -1e-3) and torch.all(global_to_local <= 1 + 1e-3):
            dual_vertices = global_to_local
        elif not (torch.all(dual_vertices >= -1e-3) and torch.all(dual_vertices <= 1 + 1e-3)):
            raise ValueError('dual_vertices are neither valid global nor valid local coordinates in [0, 1].')

        return torch.clamp(dual_vertices, 0.0, 1.0)

    @staticmethod
    def _mesh_name_from_instance(instance: str) -> str:
        if not instance.endswith('_ovox'):
            raise ValueError(f'Unexpected O-Voxel instance name: {instance}')
        return f'{instance[:-5]}.ply'

    def _read_mesh(self, instance: str) -> List[Mesh]:
        mesh_path = os.path.join(self.mesh_root, self._mesh_name_from_instance(instance))
        if not os.path.isfile(mesh_path):
            raise FileNotFoundError(f'Mesh file not found for {instance}: {mesh_path}')

        mesh = trimesh.load(mesh_path, force='mesh', process=False)
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f'Expected a trimesh.Trimesh from {mesh_path}, got {type(mesh)}')
        if mesh.vertices.size == 0 or mesh.faces.size == 0:
            raise ValueError(f'Empty mesh found at {mesh_path}')

        vertices = torch.from_numpy(np.asarray(mesh.vertices)).float()
        faces = torch.from_numpy(np.asarray(mesh.faces)).long()

        vertices_min = vertices.min(dim=0)[0]
        vertices_max = vertices.max(dim=0)[0]
        center = (vertices_min + vertices_max) / 2
        scale = 0.99999 / (vertices_max - vertices_min).max()
        vertices = (vertices - center) * scale

        assert torch.all(vertices >= -0.5) and torch.all(vertices <= 0.5), 'vertices out of range'
        return [Mesh(vertices=vertices, faces=faces)]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index) -> Dict[str, Any]:
        path = self.files[index]
        instance = os.path.splitext(os.path.basename(path))[0]
        with np.load(path) as data:
            voxel_indices = torch.from_numpy(data['voxel_indices']).int()
            dual_vertices = self._decode_dual_vertices(voxel_indices, data['dual_vertices'])
            intersected = self._decode_intersected(data['intersected'])

        coords = torch.cat([torch.zeros_like(voxel_indices[:, :1]), voxel_indices], dim=-1)
        vertices = sp.SparseTensor(dual_vertices, coords)
        intersected = vertices.replace(intersected)

        return {
            'mesh': self._read_mesh(instance),
            'vertices': vertices,
            'intersected': intersected,
            'instance': instance,
        }

    def __str__(self):
        lines = [
            self.__class__.__name__,
            f'  - Total instances: {len(self)}',
            f'  - Resolution: {self.resolution}',
            f'  - Roots: {", ".join(self.roots)}',
            f'  - Mesh root: {self.mesh_root}',
        ]
        if self.max_active_voxels is not None:
            lines.append(f'  - Max active voxels: {self.max_active_voxels}')
        return '\n'.join(lines)

    @staticmethod
    def collate_fn(batch, split_size=None):
        if split_size is None:
            group_idx = [list(range(len(batch)))]
        else:
            group_idx = load_balanced_group_indices([b['vertices'].feats.shape[0] for b in batch], split_size)
        packs = []
        for group in group_idx:
            sub_batch = [batch[i] for i in group]
            pack = {}

            keys = [k for k in sub_batch[0].keys()]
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