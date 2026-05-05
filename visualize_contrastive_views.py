#!/usr/bin/env python
"""
Visualize contrastive augmentation views as image montages.

Columns = observations, rows = [GT, View 1, View 2].
Each cell is rendered via pyvista with a pvcc-inspired camera matching
the meshViewer camera convention.

Usage:
    python visualize_contrastive_views.py --num_montages 10 --obs_per_montage 10
    python visualize_contrastive_views.py --num_montages 1 --obs_per_montage 5 --out_dir ./montages
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import pyvista as pv
import torch
from PIL import Image, ImageDraw, ImageFont

from trellis2.datasets.augmentations import apply_augmentations
from trellis2.datasets.ovox_flexi_dual_grid import OvoxFlexiDualGridDataset

# ── Augmentation config matching configs/scvae/contrastive_ovox_128.json ─────
ELASTIC_CONFIG = {"control_grid_size": 12, "magnitude": 15.0, "min_survival_ratio": 0.5}
CUTOUT_CONFIG = None  # Disabled for cleaner montages
RESOLUTION = 128

# ── Camera (from meshViewer/mesh_montage.py pvcc reference) ──────────────────
PVCC_REF_POSITION = np.array([218.05188563393307, -75.71617470489691, 127.66243956294119])
PVCC_REF_FOCAL = np.array([60.99999999999994, 75.49999999999999, 61.50000000000005])
PVCC_REF_VIEW_UP = np.array([0.4796604538744727, 0.7185276937240639, 0.5036306209321597])
CAMERA_DISTANCE_FACTOR = 1.8
CAMERA_VIEW_ANGLE = 30.0

# ── Rendering ────────────────────────────────────────────────────────────────
CELL_SIZE = (400, 400)
ROW_LABELS = ["GT", "View 1", "View 2"]
LABEL_FONT_SIZE = 16
SMALL_FONT_SIZE = 9
GAP = 4
PADDING = 6


def load_raw_sample(path: str):
    """Load a raw .npz sample and decode fields."""
    with np.load(path) as f:
        vi = torch.from_numpy(f["voxel_indices"]).int()
        dv = torch.from_numpy(f["dual_vertices"]).float()
        inter = OvoxFlexiDualGridDataset._decode_intersected(f["intersected"])
    global_to_local = dv * RESOLUTION - vi.float()
    if torch.all(global_to_local >= -1e-3) and torch.all(global_to_local <= 1 + 1e-3):
        dv = global_to_local
    dv = dv.clamp(0.0, 1.0)
    return vi, dv, inter


def voxels_to_surface_mesh(voxel_indices: np.ndarray) -> pv.PolyData:
    """Convert voxel indices to a surface mesh via marching cubes on a binary volume."""
    R = RESOLUTION
    vol = np.zeros((R, R, R), dtype=np.float32)
    vi = voxel_indices.astype(int)
    vol[vi[:, 0], vi[:, 1], vi[:, 2]] = 1.0

    grid = pv.ImageData(dimensions=(R, R, R))
    grid.origin = (-0.5, -0.5, -0.5)
    grid.spacing = (1.0 / (R - 1), 1.0 / (R - 1), 1.0 / (R - 1))
    grid.point_data["values"] = vol.ravel(order="F")

    surface = grid.contour([0.5], scalars="values", method="marching_cubes")
    if surface.n_points > 0:
        surface["z_height"] = surface.points[:, 2].copy()
    return surface


def camera_for_bounds(bounds: np.ndarray):
    """Compute pvcc-inspired camera position for given bounds (xmin,xmax,ymin,ymax,zmin,zmax)."""
    spans = np.array([bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4]])
    diag = max(float(np.linalg.norm(spans)), 1e-8)
    center = np.array([
        0.5 * (bounds[0] + bounds[1]),
        0.5 * (bounds[2] + bounds[3]),
        0.5 * (bounds[4] + bounds[5]),
    ])
    view_dir = PVCC_REF_POSITION - PVCC_REF_FOCAL
    view_dir = view_dir / max(np.linalg.norm(view_dir), 1e-8)
    view_up = PVCC_REF_VIEW_UP / max(np.linalg.norm(PVCC_REF_VIEW_UP), 1e-8)
    position = center + CAMERA_DISTANCE_FACTOR * diag * view_dir
    return [tuple(position), tuple(center), tuple(view_up)]


def render_mesh(mesh: pv.PolyData, camera_position) -> np.ndarray:
    """Render a surface mesh to an RGB numpy array with shading."""
    pl = pv.Plotter(off_screen=True, window_size=CELL_SIZE)
    pl.set_background("white")
    if mesh.n_points > 0:
        pl.add_mesh(mesh, scalars="z_height", cmap="coolwarm",
                    smooth_shading=True, show_scalar_bar=False,
                    specular=0.3, specular_power=15, diffuse=0.7, ambient=0.2)
    pl.camera_position = camera_position
    pl.camera.view_angle = CAMERA_VIEW_ANGLE
    pl.enable_anti_aliasing()
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def crop_to_content(img: np.ndarray, margin: int = 4) -> np.ndarray:
    """Crop an RGB image (white bg) to the bounding box of non-white pixels."""
    mask = np.any(img < 245, axis=-1)
    if not mask.any():
        return img
    ys, xs = np.where(mask)
    y0 = max(0, ys.min() - margin)
    y1 = min(img.shape[0], ys.max() + 1 + margin)
    x0 = max(0, xs.min() - margin)
    x1 = min(img.shape[1], xs.max() + 1 + margin)
    return img[y0:y1, x0:x1]


def build_montage(files: list, out_path: str):
    """Build and save one montage: 3 rows (GT, V1, V2) × len(files) columns."""
    n = len(files)

    # Pre-render all cells
    cells = []  # list of (row, col, np.ndarray)
    for col, path in enumerate(files):
        vi, dv, inter = load_raw_sample(path)
        vi_np = vi.numpy()

        vi1, _, _ = apply_augmentations(vi, dv, inter, RESOLUTION, ELASTIC_CONFIG, CUTOUT_CONFIG)
        vi2, _, _ = apply_augmentations(vi, dv, inter, RESOLUTION, ELASTIC_CONFIG, CUTOUT_CONFIG)

        for row, vox in enumerate([vi_np, vi1.numpy(), vi2.numpy()]):
            mesh = voxels_to_surface_mesh(vox)
            cam = camera_for_bounds(mesh.bounds)
            img = render_mesh(mesh, cam)
            img = crop_to_content(img, margin=6)
            cells.append((row, col, img))

    # Find max cell size after cropping for uniform grid
    max_h = max(c[2].shape[0] for c in cells)
    max_w = max(c[2].shape[1] for c in cells)

    # Assemble montage with PIL
    label_w = 60
    montage_w = PADDING + label_w + n * max_w + (n - 1) * GAP + PADDING
    montage_h = PADDING + 3 * max_h + 2 * GAP + PADDING
    montage = Image.new("RGB", (montage_w, montage_h), "white")

    for row, col, img_arr in cells:
        cell_img = Image.fromarray(img_arr)
        # Centre in the uniform cell slot
        x = PADDING + label_w + col * (max_w + GAP) + (max_w - img_arr.shape[1]) // 2
        y = PADDING + row * (max_h + GAP) + (max_h - img_arr.shape[0]) // 2
        montage.paste(cell_img, (x, y))

    # Row labels
    draw = ImageDraw.Draw(montage)
    font = ImageFont.load_default()
    for row, label in enumerate(ROW_LABELS):
        y = PADDING + row * (max_h + GAP) + max_h // 2 - 5
        draw.text((PADDING + 2, int(y)), label, fill="#cc3333", font=font)

    # Column headers (instance name)
    for col, path in enumerate(files):
        name = Path(path).stem.replace("_ovox", "")
        x = PADDING + label_w + col * (max_w + GAP)
        draw.text((int(x), 1), name, fill="#666666", font=font)

    montage.save(out_path)
    w, h = montage.size
    print(f"Saved {out_path}  ({w}x{h})")


def main():
    parser = argparse.ArgumentParser(description="Visualize contrastive augmentation views")
    parser.add_argument("--data_dir", type=str, default="/data/Data/bjorn/data/ovox_meshes")
    parser.add_argument("--num_montages", type=int, default=10)
    parser.add_argument("--obs_per_montage", type=int, default=10)
    parser.add_argument("--out_dir", type=str, default="./montages")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(Path(args.data_dir).glob("*.npz"))
    assert len(files) > 0, f"No .npz files found in {args.data_dir}"

    rng = random.Random(args.seed)
    total_needed = args.num_montages * args.obs_per_montage
    pool = [str(f) for f in files]
    rng.shuffle(pool)
    if total_needed > len(pool):
        print(f"Warning: requested {total_needed} obs but only {len(pool)} files. Sampling with replacement.")
        pool = rng.choices(pool, k=total_needed)
    else:
        pool = pool[:total_needed]

    for i in range(args.num_montages):
        batch = pool[i * args.obs_per_montage : (i + 1) * args.obs_per_montage]
        out_path = os.path.join(args.out_dir, f"montage_{i:03d}.png")
        build_montage(batch, out_path)

    print(f"\nDone. {args.num_montages} montages in {args.out_dir}/")


if __name__ == "__main__":
    main()
