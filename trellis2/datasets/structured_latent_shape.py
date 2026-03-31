import os
import glob
import json
from typing import *
import numpy as np
import torch
from torch.utils.data import Dataset
from .. import models
from .components import ImageConditionedMixin
from ..modules.sparse import SparseTensor
from .structured_latent import SLatVisMixin, SLat
from ..utils.render_utils import get_renderer, yaw_pitch_r_fov_to_extrinsics_intrinsics
from ..utils.data_utils import load_balanced_group_indices


class SLatShapeVisMixin(SLatVisMixin):
    def _loading_slat_dec(self):
        if self.slat_dec is not None:
            return
        if self.slat_dec_path is not None:
            cfg = json.load(open(os.path.join(self.slat_dec_path, 'config.json'), 'r'))
            decoder = getattr(models, cfg['models']['decoder']['name'])(**cfg['models']['decoder']['args'])
            ckpt_step = self._resolve_slat_ckpt()
            ckpt_path = os.path.join(self.slat_dec_path, 'ckpts', f'decoder_{ckpt_step}.pt')
            decoder.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True))
        else:
            decoder = models.from_pretrained(self.pretrained_slat_dec)
        decoder.set_resolution(self.resolution)
        self.slat_dec = decoder.cuda().eval()

    @torch.no_grad()
    def visualize_sample(self, x_0: Union[SparseTensor, dict]):
        x_0 = x_0 if isinstance(x_0, SparseTensor) else x_0['x_0']
        reps = self.decode_latent(x_0.cuda())
        
        # build camera
        yaw = [0, np.pi/2, np.pi, 3*np.pi/2]
        yaw_offset = -16 / 180 * np.pi
        yaw = [y + yaw_offset for y in yaw]
        pitch = [20 / 180 * np.pi for _ in range(4)]
        exts, ints = yaw_pitch_r_fov_to_extrinsics_intrinsics(yaw, pitch, 2, 30)
        
        # render
        renderer = get_renderer(reps[0])
        images = []
        for representation in reps:
            image = torch.zeros(3, 1024, 1024).cuda()
            tile = [2, 2]
            for j, (ext, intr) in enumerate(zip(exts, ints)):
                res = renderer.render(representation, ext, intr)
                image[:, 512 * (j // tile[1]):512 * (j // tile[1] + 1), 512 * (j % tile[1]):512 * (j % tile[1] + 1)] = res['normal']
            images.append(image)
        images = torch.stack(images)
        return images
    
    
class SLatShape(SLatShapeVisMixin, SLat):
    """
    structured latent for shape generation
    
    Args:
        roots (str): path to the dataset
        resolution (int): resolution of the shape
        min_aesthetic_score (float): minimum aesthetic score
        max_tokens (int): maximum number of tokens
        latent_key (str): key of the latent to be used
        normalization (dict): normalization stats
        pretrained_slat_dec (str): name of the pretrained slat decoder
        slat_dec_path (str): path to the slat decoder, if given, will override the pretrained_slat_dec
        slat_dec_ckpt (str): name of the slat decoder checkpoint
    """
    def __init__(self,
        roots: str,
        *,
        resolution: int,
        min_aesthetic_score: float = 5.0,
        max_tokens: int = 32768,
        normalization: Optional[dict] = None,
        pretrained_slat_dec: str = 'microsoft/TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16',
        slat_dec_path: Optional[str] = None,
        slat_dec_ckpt: Optional[str] = None,
    ):
        super().__init__(
            roots,
            min_aesthetic_score=min_aesthetic_score,
            max_tokens=max_tokens,
            latent_key='shape_latent',
            normalization=normalization,
            pretrained_slat_dec=pretrained_slat_dec,
            slat_dec_path=slat_dec_path,
            slat_dec_ckpt=slat_dec_ckpt,
        )
        self.resolution = resolution


class ImageConditionedSLatShape(ImageConditionedMixin, SLatShape):
    """
    Image conditioned structured latent for shape generation
    """
    pass


class ScalarConditionedSLatShape(SLatShapeVisMixin, Dataset):
    """
    Shape-latent dataset conditioned on external scalar feature vectors.

    Args:
        roots: Directory containing latent `.npz` files with `coords` and `feats` arrays.
        resolution: Decoder/render resolution for visualization.
        conditioning_root: Directory containing scalar-feature `.npz` files.
        feature_names: Optional explicit ordered list of scalar feature names.
        file_pattern: Glob pattern for latent files.
        conditioning_suffixes_to_strip: Suffixes stripped from latent stems when matching conditioning files.
        max_tokens: Maximum number of latent tokens to keep.
        normalization: Optional latent normalization stats.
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
        normalization: Optional[dict] = None,
        pretrained_slat_dec: str = 'microsoft/TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16',
        slat_dec_path: Optional[str] = None,
        slat_dec_ckpt: Optional[str] = None,
    ):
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
        self.normalization = normalization
        if self.normalization is None:
            stats_path = os.path.join(self.latent_root, 'stats.json')
            if os.path.exists(stats_path):
                with open(stats_path, 'r') as f:
                    stats = json.load(f)
                self.normalization = stats.get('normalization')
        self.value_range = (0, 1)
        allowed_instances = self._load_instance_list(instance_list)

        if self.normalization is not None:
            self.mean = torch.tensor(self.normalization['mean']).reshape(1, -1)
            self.std = torch.tensor(self.normalization['std']).reshape(1, -1)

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
                with np.load(latent_path) as latent_data:
                    if latent_data['coords'].shape[0] > self.max_tokens:
                        continue
            self.records.append({
                'instance': instance,
                'latent_path': latent_path,
                'cond_path': cond_path,
            })

        if not self.records:
            raise ValueError(
                f'No matching latent/conditioning pairs found between {self.latent_root} and {self.conditioning_root}'
            )

        self.feature_names = feature_names or self._infer_feature_names(self.records[0]['cond_path'])
        self.num_features = len(self.feature_names)
        self.instances = [record['instance'] for record in self.records]
        self.loads = []
        for record in self.records:
            with np.load(record['latent_path']) as latent_data:
                self.loads.append(int(latent_data['coords'].shape[0]))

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
        with np.load(cond_path) as cond_data:
            return [key for key in cond_data.files if key != 'filename']

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with np.load(record['latent_path']) as latent_data:
            coords = torch.tensor(latent_data['coords']).int()
            feats = torch.tensor(latent_data['feats']).float()
        if self.normalization is not None:
            feats = (feats - self.mean) / self.std

        with np.load(record['cond_path']) as cond_data:
            cond = torch.tensor([
                float(cond_data[name]) for name in self.feature_names
            ], dtype=torch.float32)

        return {
            'coords': coords,
            'feats': feats,
            'cond': cond,
            'instance': record['instance'],
        }

    def __str__(self):
        lines = []
        lines.append(self.__class__.__name__)
        lines.append(f'  - Total instances: {len(self)}')
        lines.append(f'  - Latent root: {self.latent_root}')
        lines.append(f'  - Conditioning root: {self.conditioning_root}')
        lines.append(f'  - Num scalar features: {self.num_features}')
        if self.max_tokens is not None:
            lines.append(f'  - Max tokens: {self.max_tokens}')
        return '\n'.join(lines)

    @staticmethod
    def collate_fn(batch, split_size=None):
        if split_size is None:
            group_idx = [list(range(len(batch)))]
        else:
            group_idx = load_balanced_group_indices([b['coords'].shape[0] for b in batch], split_size)
        packs = []
        for group in group_idx:
            sub_batch = [batch[i] for i in group]
            pack = {}
            coords = []
            feats = []
            layout = []
            start = 0
            for i, b in enumerate(sub_batch):
                coords.append(torch.cat([torch.full((b['coords'].shape[0], 1), i, dtype=torch.int32), b['coords']], dim=-1))
                feats.append(b['feats'])
                layout.append(slice(start, start + b['coords'].shape[0]))
                start += b['coords'].shape[0]
            coords = torch.cat(coords)
            feats = torch.cat(feats)
            pack['x_0'] = SparseTensor(
                coords=coords,
                feats=feats,
            )
            pack['x_0']._shape = torch.Size([len(group), *sub_batch[0]['feats'].shape[1:]])
            pack['x_0'].register_spatial_cache('layout', layout)

            keys = [k for k in sub_batch[0].keys() if k not in ['coords', 'feats']]
            for k in keys:
                if isinstance(sub_batch[0][k], torch.Tensor):
                    pack[k] = torch.stack([b[k] for b in sub_batch])
                elif isinstance(sub_batch[0][k], list):
                    pack[k] = sum([b[k] for b in sub_batch], [])
                else:
                    pack[k] = [b[k] for b in sub_batch]
            packs.append(pack)

        if split_size is None:
            return packs[0]
        return packs
