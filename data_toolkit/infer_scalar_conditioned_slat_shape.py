import os
import glob
import json
import argparse
import sys
from typing import *

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
import cumesh
from torch.utils.data import DataLoader
from tqdm import tqdm
from easydict import EasyDict as edict

from trellis2 import datasets, models
from trellis2.pipelines import samplers
from trellis2.modules import sparse as sp
from trellis2.utils.data_utils import recursive_to_device
from trellis2.trainers.vq_diffusion.schedule import MaskAbsorbingSchedule


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run scalar-conditioned shape latent inference and export decoded meshes as STL files.'
    )
    parser.add_argument('--flow_dir', type=str, default='outputs/slat_flow_scalar2shape_dit_16_bf16', help='Directory containing the trained model config and checkpoints.')
    parser.add_argument('--data_dir', type=str, default='/home/bmsha/latent_codes', help='Directory containing latent .npz files used as sparse support during sampling.')
    parser.add_argument('--output_dir', type=str, default='/home/bmsha/visualization/decoded/slat_flow_scalar2shape_dit_16_bf16', help='Directory to save decoded meshes.')
    parser.add_argument('--config', type=str, default=None, help='Optional config path. Defaults to <flow_dir>/config.json.')
    parser.add_argument('--ckpt', type=str, default='latest', help='Checkpoint step to use, or latest.')
    parser.add_argument('--ema_rate', type=str, default='0.9999', help='EMA rate to use. Set to none to use raw weights.')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size for inference.')
    parser.add_argument('--decode_batch_size', type=int, default=4, help='Batch size for decoder forward passes.')
    parser.add_argument('--steps', type=int, default=50, help='Number of sampling steps (Euler steps for flow matching, demasking steps for VQ diffusion).')
    parser.add_argument('--guidance_strength', type=float, default=10.0, help='Classifier-free guidance strength.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for sampling noise.')
    parser.add_argument('--limit', type=int, default=None, help='Optional limit on number of test instances to generate.')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite already-exported mesh files.')
    parser.add_argument('--format', type=str, default='glb', choices=['glb', 'stl'], help='Output mesh format.')
    parser.add_argument('--verbose', action='store_true', help='Show progress and mesh stats.')
    parser.add_argument('--simplify_target', type=int, default=1000000, help='Target number of vertices for mesh simplification. Set to 0 to skip.')
    parser.add_argument('--hole_fill_perimeter', type=float, default=3e-2, help='Maximum hole perimeter for cumesh hole filling.')
    return parser.parse_args()


def resolve_latest_step(ckpt_dir: str) -> str:
    misc_files = glob.glob(os.path.join(ckpt_dir, 'misc_step*.pt'))
    if misc_files:
        return max(
            [os.path.basename(path).split('step')[-1].split('.pt')[0] for path in misc_files],
            key=lambda x: int(x),
        )

    model_files = glob.glob(os.path.join(ckpt_dir, 'denoiser_step*.pt'))
    if not model_files:
        raise FileNotFoundError(f'No misc_step*.pt or denoiser_step*.pt found in {ckpt_dir}')
    return max(
        [os.path.basename(path).split('step')[-1].split('.pt')[0] for path in model_files],
        key=lambda x: int(x),
    )


def resolve_model_ckpt(model_dir: str, model_name: str, ckpt: str, ema_rate: Optional[str]) -> Tuple[str, str]:
    ckpt_dir = os.path.join(model_dir, 'ckpts')
    step = resolve_latest_step(ckpt_dir) if ckpt == 'latest' else str(int(ckpt)).zfill(7)
    if ema_rate is not None and ema_rate.lower() != 'none':
        ckpt_name = f'{model_name}_ema{ema_rate}_step{step}.pt'
    else:
        ckpt_name = f'{model_name}_step{step}.pt'
    ckpt_path = os.path.join(ckpt_dir, ckpt_name)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')
    return ckpt_path, step


def load_config(args) -> edict:
    config_path = args.config or os.path.join(args.flow_dir, 'config.json')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f'Config not found: {config_path}')
    with open(config_path, 'r') as f:
        return edict(json.load(f))


def load_models(cfg: edict, args, device: torch.device):
    model_dict = {}
    step = None
    for name, model_cfg in cfg.models.items():
        model = getattr(models, model_cfg.name)(**model_cfg.args).to(device)
        ckpt_path, step = resolve_model_ckpt(args.flow_dir, name, args.ckpt, args.ema_rate)
        state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        model_dict[name] = model
    return model_dict, step


def build_eval_dataset(cfg: edict, data_dir: str):
    if 'eval_dataset' not in cfg:
        raise KeyError('Expected eval_dataset in flow config.')
    return getattr(datasets, cfg.eval_dataset.name)(data_dir, **cfg.eval_dataset.args)


def maybe_limit_dataset(dataset, limit: Optional[int]):
    if limit is None or limit >= len(dataset):
        return dataset
    indices = list(range(limit))
    return datasets.components.DatasetSubset(dataset, indices, name='eval_limited')


# ------------------------------------------------------------------
# Model type detection
# ------------------------------------------------------------------

def is_vq_diffusion(cfg: edict) -> bool:
    return 'VQDiffusion' in cfg.trainer.name


# ------------------------------------------------------------------
# VQ-Diffusion sampling utilities
# ------------------------------------------------------------------

def load_vq_codebook(path: str, device: torch.device) -> torch.Tensor:
    state = torch.load(path, map_location='cpu', weights_only=True)
    for key in state:
        if 'codebook' in key.lower():
            return state[key].float().to(device)
    for key, val in state.items():
        if isinstance(val, torch.Tensor) and val.ndim == 2:
            if 'quantizer' in key and 'codebook' in key:
                return val.float().to(device)
    raise RuntimeError(f'Could not find codebook in {path}')


@torch.no_grad()
def sample_vq_indices(
    model: torch.nn.Module,
    schedule: MaskAbsorbingSchedule,
    coords: torch.IntTensor,
    layout: List[slice],
    batch_size: int,
    num_classes: int,
    num_steps: int,
    cond=None,
    neg_cond=None,
    guidance_strength: float = 1.0,
    temperature: float = 1.0,
) -> torch.LongTensor:
    """Sample discrete indices via iterative posterior demasking."""
    mask_index = num_classes - 1
    device = coords.device
    total_N = coords.shape[0]

    x_t = torch.full((total_N,), mask_index, dtype=torch.long, device=device)

    for step in reversed(range(num_steps)):
        t_per_instance = torch.full((batch_size,), step, dtype=torch.long, device=device)
        t_per_voxel = torch.zeros(total_N, dtype=torch.long, device=device)
        for i in range(batch_size):
            t_per_voxel[layout[i]] = t_per_instance[i]

        x_t_sparse = sp.SparseTensor(
            coords=coords,
            feats=x_t.float().unsqueeze(-1),
        )
        x_t_sparse._shape = torch.Size([batch_size, 1])
        x_t_sparse.register_spatial_cache('layout', layout)

        logits = model(x_t_sparse, t_per_instance.float(), cond).feats

        if guidance_strength != 1.0 and neg_cond is not None:
            logits_uncond = model(
                x_t_sparse, t_per_instance.float(), neg_cond,
            ).feats
            logits = guidance_strength * logits + (1.0 - guidance_strength) * logits_uncond

        if temperature != 1.0:
            logits = logits / temperature

        if step > 0:
            log_x_0_pred = F.log_softmax(logits[:, :mask_index], dim=-1)
            log_posterior = schedule.log_q_posterior(log_x_0_pred, x_t, t_per_voxel)
            x_t = schedule.gumbel_sample(log_posterior)
        else:
            x_t = logits[:, :mask_index].argmax(dim=-1)

    return x_t


# ------------------------------------------------------------------
# Decode & mesh export
# ------------------------------------------------------------------

def decode_shape_latents(dataset, z: sp.SparseTensor, batch_size: int = 4):
    dataset._loading_slat_dec()
    reps = []
    if dataset.normalization:
        z = z.replace(z.feats * dataset.std.to(z.device) + dataset.mean.to(z.device))
    for i in range(0, z.shape[0], batch_size):
        reps.extend(dataset.slat_dec(z[i:i + batch_size]))
    return reps


def export_mesh(
    mesh,
    path: str,
    simplify_target: int = 1000000,
    hole_fill_perimeter: float = 3e-2,
    verbose: bool = False,
):
    """
    Process and export a decoded Mesh object as STL using cumesh.

    Follows the geometry processing pipeline from o_voxel.postprocess.to_glb:
    hole fill -> simplify (3x target) -> cleanup -> simplify (target) -> cleanup -> export.
    """
    vertices = mesh.vertices.cuda()
    faces = mesh.faces.cuda()

    cm = cumesh.CuMesh()
    cm.init(vertices, faces)

    # Initial hole fill
    cm.fill_holes(max_hole_perimeter=hole_fill_perimeter)
    if verbose:
        print(f'  After hole fill: {cm.num_vertices} verts, {cm.num_faces} faces')

    if simplify_target > 0:
        # Aggressive simplification (3x target)
        cm.simplify(simplify_target * 3, verbose=verbose)
        if verbose:
            print(f'  After initial simplify: {cm.num_vertices} verts, {cm.num_faces} faces')

        # Topology cleanup
        cm.remove_duplicate_faces()
        cm.repair_non_manifold_edges()
        cm.remove_small_connected_components(1e-5)
        cm.fill_holes(max_hole_perimeter=hole_fill_perimeter)

        # Final simplification to target
        cm.simplify(simplify_target, verbose=verbose)
        if verbose:
            print(f'  After final simplify: {cm.num_vertices} verts, {cm.num_faces} faces')

    # Final cleanup
    cm.remove_duplicate_faces()
    cm.repair_non_manifold_edges()
    cm.remove_small_connected_components(1e-5)
    cm.fill_holes(max_hole_perimeter=hole_fill_perimeter)
    cm.unify_face_orientations()

    out_verts, out_faces = cm.read()
    out_verts_np = out_verts.cpu().numpy()
    out_faces_np = out_faces.cpu().numpy()

    # Coordinate system swap for GLB (Y-up): swap Y/Z, invert Y
    out_verts_np[:, 1], out_verts_np[:, 2] = out_verts_np[:, 2].copy(), -out_verts_np[:, 1].copy()

    tri_mesh = trimesh.Trimesh(
        vertices=out_verts_np,
        faces=out_faces_np,
        process=False,
    )

    ext = os.path.splitext(path)[1].lower()
    if ext == '.glb' or ext == '.gltf':
        tri_mesh.export(path, file_type='glb')
    else:
        tri_mesh.export(path, file_type=ext.lstrip('.'))


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = load_config(args)
    eval_dataset = build_eval_dataset(cfg, args.data_dir)
    if args.limit is not None:
        from trellis2.datasets.components import DatasetSubset
        eval_dataset = DatasetSubset(eval_dataset, list(range(min(args.limit, len(eval_dataset)))), name='eval_limited')

    data_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=eval_dataset.collate_fn if hasattr(eval_dataset, 'collate_fn') else None,
    )

    model_dict, step = load_models(cfg, args, device)
    denoiser = model_dict['denoiser']
    conditioner = model_dict['conditioner']

    vq_mode = is_vq_diffusion(cfg)
    if vq_mode:
        num_timesteps = cfg.trainer.args.num_timesteps
        num_classes = cfg.trainer.args.num_classes
        schedule = MaskAbsorbingSchedule(num_timesteps, num_classes).to(device)
        vq_codebook = load_vq_codebook(cfg.trainer.args.vqvae_ckpt_path, device)
        print(f'VQ-Diffusion mode: {num_timesteps} steps, {num_classes} classes, codebook shape {vq_codebook.shape}')
    else:
        sigma_min = cfg.trainer.args.sigma_min
        sampler = samplers.FlowEulerCfgSampler(sigma_min)

    generated = 0
    skipped = 0
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Generating test meshes'):
            instances = batch['instance']
            target_paths = [os.path.join(args.output_dir, f'{instance}.{args.format}') for instance in instances]
            if not args.overwrite:
                keep_mask = [not os.path.exists(path) for path in target_paths]
                if not any(keep_mask):
                    skipped += len(instances)
                    continue
                keep_idx = [i for i, keep in enumerate(keep_mask) if keep]
                instances = [instances[i] for i in keep_idx]
                target_paths = [target_paths[i] for i in keep_idx]
                batch = {
                    k: (v[keep_idx] if isinstance(v, torch.Tensor) or isinstance(v, sp.SparseTensor) else [v[i] for i in keep_idx])
                    for k, v in batch.items()
                }

            x_0 = batch['x_0'].to(device)
            cond = batch['cond'].to(device)
            cond_tokens = conditioner(cond)
            neg_cond = torch.zeros_like(cond_tokens)

            if vq_mode:
                sampled_indices = sample_vq_indices(
                    model=denoiser,
                    schedule=schedule,
                    coords=x_0.coords.clone(),
                    layout=x_0.layout,
                    batch_size=x_0.shape[0],
                    num_classes=num_classes,
                    num_steps=args.steps,
                    cond=cond_tokens,
                    neg_cond=neg_cond,
                    guidance_strength=args.guidance_strength,
                )
                sampled_feats = F.embedding(sampled_indices, vq_codebook)
                result_sparse = sp.SparseTensor(
                    coords=x_0.coords.clone(),
                    feats=sampled_feats,
                )
                result_sparse._shape = x_0._shape
                result_sparse.register_spatial_cache('layout', list(x_0.layout))
                meshes = decode_shape_latents(eval_dataset, result_sparse, batch_size=args.decode_batch_size)
            else:
                noise = x_0.replace(torch.randn_like(x_0.feats))
                result = sampler.sample(
                    denoiser,
                    noise=noise,
                    cond=cond_tokens,
                    neg_cond=neg_cond,
                    steps=args.steps,
                    guidance_strength=args.guidance_strength,
                    verbose=args.verbose,
                )
                meshes = decode_shape_latents(eval_dataset, result.samples, batch_size=args.decode_batch_size)

            for instance, mesh, path in zip(instances, meshes, target_paths):
                try:
                    export_mesh(
                        mesh,
                        path,
                        simplify_target=args.simplify_target,
                        hole_fill_perimeter=args.hole_fill_perimeter,
                        verbose=args.verbose,
                    )
                    generated += 1
                except Exception as exc:
                    print(f'Failed to export {instance} to {path}: {exc}')

    if hasattr(eval_dataset, '_delete_slat_dec'):
        eval_dataset._delete_slat_dec()

    print(f'Checkpoint step: {step}')
    print(f'Generated meshes: {generated}')
    print(f'Skipped existing meshes: {skipped}')
    print(f'Output directory: {args.output_dir}')


if __name__ == '__main__':
    main()
