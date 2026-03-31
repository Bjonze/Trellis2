import os
import glob
import json
import argparse
import sys
from typing import *

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from easydict import EasyDict as edict

import trellis2.models as models
import trellis2.modules.sparse as sp
from trellis2.modules.sparse import SparseTensor


def parse_args():
    parser = argparse.ArgumentParser(description='Encode O-Voxel sparse inputs into shape latents using a trained SC-VAE encoder.')
    parser.add_argument('--input_dir', type=str, required=True, help='Directory with O-Voxel .npz files.')
    parser.add_argument('--model_dir', type=str, required=True, help='Directory containing SC-VAE config.json and ckpts/.')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save encoded latent .npz files.')
    parser.add_argument('--ckpt', type=str, default='latest', help='Checkpoint step to use, or latest.')
    parser.add_argument('--ema_rate', type=str, default='0.9999', help='EMA rate to use. Set to none to use non-EMA encoder weights.')
    parser.add_argument('--file_pattern', type=str, default='*.npz', help='Glob for input O-Voxel files.')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for encoding.')
    parser.add_argument('--num_workers', type=int, default=0, help='Reserved for future use.')
    parser.add_argument('--limit', type=int, default=None, help='Optional limit on number of files to encode.')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing latent files.')
    return parser.parse_args()


def resolve_latest_step(ckpt_dir: str) -> str:
    misc_files = glob.glob(os.path.join(ckpt_dir, 'misc_step*.pt'))
    if misc_files:
        return max(
            [os.path.basename(path).split('step')[-1].split('.pt')[0] for path in misc_files],
            key=lambda x: int(x),
        )

    encoder_files = glob.glob(os.path.join(ckpt_dir, 'encoder_step*.pt'))
    if not encoder_files:
        raise FileNotFoundError(f'No misc_step*.pt or encoder_step*.pt found in {ckpt_dir}')
    return max(
        [os.path.basename(path).split('step')[-1].split('.pt')[0] for path in encoder_files],
        key=lambda x: int(x),
    )


def resolve_encoder_ckpt(model_dir: str, ckpt: str, ema_rate: Optional[str]) -> Tuple[str, str]:
    ckpt_dir = os.path.join(model_dir, 'ckpts')
    step = resolve_latest_step(ckpt_dir) if ckpt == 'latest' else str(int(ckpt)).zfill(7)
    if ema_rate is not None and ema_rate.lower() != 'none':
        ckpt_name = f'encoder_ema{ema_rate}_step{step}.pt'
    else:
        ckpt_name = f'encoder_step{step}.pt'
    ckpt_path = os.path.join(ckpt_dir, ckpt_name)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'Encoder checkpoint not found: {ckpt_path}')
    return ckpt_path, step


def load_encoder(model_dir: str, ckpt: str, ema_rate: Optional[str]) -> Tuple[torch.nn.Module, dict, str, bool]:
    config_path = os.path.join(model_dir, 'config.json')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f'Config file not found: {config_path}')
    cfg = edict(json.load(open(config_path, 'r')))
    encoder = getattr(models, cfg.models.encoder.name)(**cfg.models.encoder.args)
    ckpt_path, step = resolve_encoder_ckpt(model_dir, ckpt, ema_rate)
    state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    encoder.load_state_dict(state_dict, strict=False)
    encoder.eval().cuda()
    is_vq = hasattr(encoder, 'quantizer')
    return encoder, cfg, step, is_vq


def recover_vq_indices(z_q_feats: torch.Tensor, codebook: torch.Tensor) -> np.ndarray:
    """Recover codebook indices from quantized features via nearest-neighbour lookup.

    In eval+no_grad mode the straight-through estimator collapses to the identity,
    so z_q.feats contains exact codebook vectors and the argmin is lossless.
    """
    z_f = z_q_feats.float()
    cb = codebook.float()
    d = z_f.pow(2).sum(1, keepdim=True) + cb.pow(2).sum(1) - 2 * z_f @ cb.T  # [N, K]
    return d.argmin(dim=1).cpu().numpy().astype(np.int32)


def decode_intersected(intersected: np.ndarray) -> torch.Tensor:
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


def decode_dual_vertices(voxel_indices: torch.Tensor, dual_vertices: np.ndarray, resolution: int) -> torch.Tensor:
    dual_vertices = torch.from_numpy(dual_vertices).float()
    voxel_indices_f = voxel_indices.float()

    global_to_local = dual_vertices * resolution - voxel_indices_f
    if torch.all(global_to_local >= -1e-3) and torch.all(global_to_local <= 1 + 1e-3):
        dual_vertices = global_to_local
    elif not (torch.all(dual_vertices >= -1e-3) and torch.all(dual_vertices <= 1 + 1e-3)):
        raise ValueError('dual_vertices are neither valid global nor valid local coordinates in [0, 1].')

    return torch.clamp(dual_vertices, 0.0, 1.0)


def choose_coord_dtype(coords: np.ndarray):
    max_val = int(coords.max()) if coords.size > 0 else 0
    if max_val <= np.iinfo(np.uint8).max:
        return np.uint8
    if max_val <= np.iinfo(np.uint16).max:
        return np.uint16
    return np.uint32


def load_input(path: str, resolution: int) -> Tuple[str, SparseTensor, SparseTensor]:
    instance = os.path.splitext(os.path.basename(path))[0]
    with np.load(path) as data:
        voxel_indices = torch.from_numpy(data['voxel_indices']).int()
        dual_vertices = decode_dual_vertices(voxel_indices, data['dual_vertices'], resolution)
        intersected = decode_intersected(data['intersected'])

    coords = torch.cat([torch.zeros_like(voxel_indices[:, :1]), voxel_indices], dim=-1)
    vertices = sp.SparseTensor(dual_vertices, coords)
    intersected = vertices.replace(intersected)
    return instance, vertices, intersected


def collate_sparse_batch(samples: List[Tuple[str, SparseTensor, SparseTensor]]):
    instances = [sample[0] for sample in samples]
    vertices = sp.sparse_cat([sample[1] for sample in samples], dim=0)
    intersected = sp.sparse_cat([sample[2] for sample in samples], dim=0)
    return instances, vertices, intersected


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    encoder, cfg, step, is_vq = load_encoder(args.model_dir, args.ckpt, args.ema_rate)
    resolution = int(cfg.dataset.args.resolution)
    latent_channels = int(cfg.models.encoder.args.latent_channels)
    if is_vq:
        num_codes = int(encoder.quantizer.num_codes)
        print(f'VQ encoder detected — codebook size: {num_codes}. Indices will be saved alongside feats.')

    input_paths = sorted(glob.glob(os.path.join(args.input_dir, args.file_pattern)))
    if not input_paths:
        raise FileNotFoundError(f'No files matching {args.file_pattern} in {args.input_dir}')
    if args.limit is not None:
        input_paths = input_paths[:args.limit]

    if not args.overwrite:
        remaining_paths = []
        for path in input_paths:
            instance = os.path.splitext(os.path.basename(path))[0]
            out_path = os.path.join(args.output_dir, f'{instance}.npz')
            if not os.path.exists(out_path):
                remaining_paths.append(path)
        input_paths = remaining_paths

    if not input_paths:
        print('No files to encode.')
        return

    records = []
    feat_sum = None
    feat_sq_sum = None
    feat_count = 0
    latent_resolution = None

    with torch.no_grad():
        for start in tqdm(range(0, len(input_paths), args.batch_size), desc='Encoding shape latents'):
            batch_paths = input_paths[start:start + args.batch_size]
            samples = [load_input(path, resolution) for path in batch_paths]
            instances, vertices, intersected = collate_sparse_batch(samples)
            z = encoder(vertices.cuda(), intersected.cuda())

            for batch_idx, instance in enumerate(instances):
                z_i = z[batch_idx]
                coords = z_i.coords[:, 1:].cpu().numpy()
                feats = z_i.feats.cpu().numpy().astype(np.float32)
                if latent_resolution is None and coords.size > 0:
                    latent_resolution = int(coords.max()) + 1

                coord_dtype = choose_coord_dtype(coords)
                out_path = os.path.join(args.output_dir, f'{instance}.npz')
                save_arrays = dict(coords=coords.astype(coord_dtype), feats=feats)
                if is_vq:
                    save_arrays['indices'] = recover_vq_indices(
                        z_i.feats, encoder.quantizer.codebook
                    )
                np.savez_compressed(out_path, **save_arrays)
                records.append({
                    'instance': instance,
                    'shape_latent_encoded': True,
                    'shape_latent_tokens': int(coords.shape[0]),
                })

                batch_sum = feats.sum(axis=0)
                batch_sq_sum = np.square(feats).sum(axis=0)
                feat_sum = batch_sum if feat_sum is None else feat_sum + batch_sum
                feat_sq_sum = batch_sq_sum if feat_sq_sum is None else feat_sq_sum + batch_sq_sum
                feat_count += feats.shape[0]

    records_df = pd.DataFrame.from_records(records).sort_values('instance')
    records_df.to_csv(os.path.join(args.output_dir, 'metadata.csv'), index=False)

    stats = {
        'model_dir': args.model_dir,
        'checkpoint_step': step,
        'ema_rate': None if args.ema_rate.lower() == 'none' else args.ema_rate,
        'input_dir': args.input_dir,
        'num_instances': int(len(records)),
        'num_tokens': int(feat_count),
        'latent_channels': latent_channels,
        'latent_resolution': latent_resolution,
        'is_vq': is_vq,
    }
    if is_vq:
        stats['codebook_size'] = num_codes
    if feat_count > 0:
        mean = feat_sum / feat_count
        var = np.maximum(feat_sq_sum / feat_count - np.square(mean), 1e-12)
        stats['normalization'] = {
            'mean': mean.astype(np.float32).tolist(),
            'std': np.sqrt(var).astype(np.float32).tolist(),
        }

    with open(os.path.join(args.output_dir, 'stats.json'), 'w') as f:
        json.dump(stats, f, indent=4)

    print(f'Encoded {len(records)} latent files to {args.output_dir}')
    print(f'Checkpoint step: {step}')
    if latent_resolution is not None:
        print(f'Latent resolution: {latent_resolution}')
    print(f'Wrote metadata to {os.path.join(args.output_dir, "metadata.csv")}')
    print(f'Wrote stats to {os.path.join(args.output_dir, "stats.json")}')


if __name__ == '__main__':
    main()
