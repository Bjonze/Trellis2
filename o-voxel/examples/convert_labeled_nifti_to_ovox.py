"""
Convert preprocessed NIfTI labelmaps + STL surfaces to labeled O-Voxel .npz files.

Each output .npz contains:
    - voxel_indices (N, 3): integer voxel coordinates
    - dual_vertices (N, 3): dual-vertex positions (local, in [0,1])
    - intersected (N, 3): edge intersection flags
    - labels (N,): per-voxel anatomical class (0=bg, 1=LA, 2=LAA, 3=PV)

Usage:
    conda run -n trellis python convert_labeled_nifti_to_ovox.py \
        --seg_dir /data/Data/LAAAnalysis-October-2025/Preprocessed_07 \
        --mesh_dir /data/Data/LAAAnalysis-October-2025/surfaces/combined \
        --output_dir /data/Data/LAAAnalysis-October-2025/ovox_labeled \
        --resolution 256
"""

import os
import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import trimesh
import o_voxel
from tqdm import tqdm


def normalize_mesh(mesh: trimesh.Trimesh):
    """Normalize mesh to [-0.5, 0.5] cube. Returns (mesh, center, scale)."""
    aabb = mesh.bounding_box.bounds
    center = (aabb[0] + aabb[1]) / 2
    scale = 0.99999 / (aabb[1] - aabb[0]).max()
    mesh.apply_translation(-center)
    mesh.apply_scale(scale)
    return mesh, center, scale


def convert_one(
    seg_path: str,
    mesh_path: str,
    output_path: str,
    resolution: int,
):
    """Convert a single NIfTI labelmap + STL mesh to labeled O-Voxel .npz."""
    # Load labelmap
    img = sitk.ReadImage(seg_path)
    labelmap = sitk.GetArrayFromImage(img)  # (Z, Y, X)

    # Load and normalize mesh
    mesh = trimesh.load(mesh_path, force='mesh', process=False)
    mesh, center, scale = normalize_mesh(mesh)

    vertices = torch.from_numpy(np.asarray(mesh.vertices)).float()
    faces = torch.from_numpy(np.asarray(mesh.faces)).long()

    # O-Voxel encoding
    voxel_indices, dual_vertices, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
        vertices, faces,
        grid_size=resolution,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        face_weight=1.0,
        boundary_weight=0.2,
        regularization_weight=1e-2,
        timing=False,
    )

    # Sort by serialized index for deterministic ordering
    vid = o_voxel.serialize.encode_seq(voxel_indices)
    mapping = torch.argsort(vid)
    voxel_indices = voxel_indices[mapping]
    dual_vertices = dual_vertices[mapping]
    intersected = intersected[mapping]

    # Assign labels by mapping O-Voxel voxel centers back to image voxel indices.
    #
    # O-Voxel voxel (i,j,k) center in normalized space:
    #   norm_pos = (index + 0.5) / resolution - 0.5
    # Undo normalization to get physical coords:
    #   phys_pos = norm_pos / scale + center
    # Then use SimpleITK to go from physical to image voxel index.
    #
    # Since the mesh surface straddles foreground/background, ~50% of surface
    # voxels land on background. For those, we search the nearest foreground
    # label in a small neighborhood using scipy.ndimage.distance_transform_edt.
    vi_np = voxel_indices.cpu().numpy()  # (N, 3) — XYZ order from O-Voxel
    norm_pos = (vi_np + 0.5) / resolution - 0.5  # normalized XYZ
    phys_pos = norm_pos / scale + center  # physical XYZ

    # Map physical coordinates to image voxel indices (fully vectorized).
    # SimpleITK: voxel_index = D^-1 @ (phys - origin) / spacing
    # where D is the 3x3 direction matrix.
    img_origin = np.array(img.GetOrigin())
    img_spacing = np.array(img.GetSpacing())
    img_direction = np.array(img.GetDirection()).reshape(3, 3)
    img_direction_inv = np.linalg.inv(img_direction)
    img_size_xyz = np.array(labelmap.shape[::-1])  # XYZ

    continuous_idx = (img_direction_inv @ (phys_pos - img_origin).T).T / img_spacing
    img_indices = np.round(continuous_idx).astype(np.int64)

    # Clip to image bounds
    ix = np.clip(img_indices[:, 0], 0, img_size_xyz[0] - 1)
    iy = np.clip(img_indices[:, 1], 0, img_size_xyz[1] - 1)
    iz = np.clip(img_indices[:, 2], 0, img_size_xyz[2] - 1)
    labels = labelmap[iz, iy, ix].astype(np.int64)  # ZYX indexing

    # For O-Voxels that landed on background (label=0), assign the nearest
    # foreground label. These are surface voxels on the outside of the mesh.
    bg_mask = labels == 0
    if bg_mask.any():
        from scipy.ndimage import distance_transform_edt
        # Crop to foreground bounding box + padding for faster EDT
        fg_coords = np.argwhere(labelmap > 0)
        pad = 5
        bb_min = np.maximum(fg_coords.min(axis=0) - pad, 0)
        bb_max = np.minimum(fg_coords.max(axis=0) + pad + 1, labelmap.shape)
        slices = tuple(slice(lo, hi) for lo, hi in zip(bb_min, bb_max))
        crop = labelmap[slices]
        _, nearest_idx_crop = distance_transform_edt(~(crop > 0), return_indices=True)

        # For background O-Voxels, look up the label at the nearest foreground voxel
        bg_iz, bg_iy, bg_ix = iz[bg_mask], iy[bg_mask], ix[bg_mask]
        # Shift to cropped coordinates
        cz, cy, cx = bg_iz - bb_min[0], bg_iy - bb_min[1], bg_ix - bb_min[2]
        # Clip to crop bounds (surface voxels should be within pad distance)
        crop_shape = np.array(crop.shape)
        cz = np.clip(cz, 0, crop_shape[0] - 1)
        cy = np.clip(cy, 0, crop_shape[1] - 1)
        cx = np.clip(cx, 0, crop_shape[2] - 1)
        nearest_z = nearest_idx_crop[0, cz, cy, cx]
        nearest_y = nearest_idx_crop[1, cz, cy, cx]
        nearest_x = nearest_idx_crop[2, cz, cy, cx]
        labels[bg_mask] = crop[nearest_z, nearest_y, nearest_x].astype(np.int64)

    # Move to CPU numpy
    voxel_indices = voxel_indices.cpu().numpy()
    dual_vertices = dual_vertices.cpu().numpy()
    intersected = intersected.cpu().numpy()

    np.savez_compressed(
        output_path,
        voxel_indices=voxel_indices,
        dual_vertices=dual_vertices,
        intersected=intersected,
        labels=labels,
    )

    return len(voxel_indices), np.bincount(labels, minlength=4)


def main():
    parser = argparse.ArgumentParser(description='Convert labeled NIfTI + STL to O-Voxel .npz')
    parser.add_argument('--seg_dir', type=str, required=True,
                        help='Directory with *_labels.nii.gz segmentation files')
    parser.add_argument('--mesh_dir', type=str, required=True,
                        help='Directory with *_labels.stl surface mesh files')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for .npz files')
    parser.add_argument('--resolution', type=int, default=256,
                        help='O-Voxel grid resolution (should match image size)')
    parser.add_argument('--skip_existing', action='store_true',
                        help='Skip files that already exist in output_dir')
    args = parser.parse_args()

    seg_dir = Path(args.seg_dir)
    mesh_dir = Path(args.mesh_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all segmentation files
    seg_files = sorted(seg_dir.glob('*_labels.nii.gz'))
    print(f'Found {len(seg_files)} segmentation files')

    skipped = 0
    errors = []
    for i, seg_path in tqdm(enumerate(seg_files), total=len(seg_files)):
        stem = seg_path.name.replace('.nii.gz', '')  # e.g. CGPS-1_0000_SERIES0014_labels
        mesh_path = mesh_dir / f'{stem}.stl'
        output_path = output_dir / f'{stem}_ovox.npz'

        if args.skip_existing and output_path.exists():
            skipped += 1
            continue

        if not mesh_path.exists():
            errors.append(f'Missing mesh: {mesh_path}')
            continue

        try:
            n_voxels, label_counts = convert_one(
                str(seg_path), str(mesh_path), str(output_path), args.resolution
            )
        except Exception as e:
            errors.append(f'{stem}: {e}')
            continue

    if skipped:
        print(f'Skipped {skipped} existing files')
    if errors:
        print(f'\n{len(errors)} errors:')
        for e in errors:
            print(f'  {e}')
    else:
        print('All files converted successfully')


if __name__ == '__main__':
    main()
