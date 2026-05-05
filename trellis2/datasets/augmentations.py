"""
3D augmentations for sparse occupancy grids used in contrastive learning.

All functions operate on raw tensors (before SparseTensor construction):
  - voxel_indices: (N, 3) int tensor of voxel grid coordinates
  - dual_vertices: (N, 3) float tensor of per-voxel vertex positions in [0, 1] (local coords)
  - intersected: (N, 3) bool tensor of edge intersection flags
  - resolution: int, the grid resolution (e.g. 128)

Each function returns (voxel_indices, dual_vertices, intersected), potentially
with a different N if voxels are added or removed.
"""

from typing import Tuple, Optional
import torch
import torch.nn.functional as F


def _gaussian_kernel_1d(kernel_size: int, sigma: float, device: torch.device) -> torch.Tensor:
    """Create a normalized 1D Gaussian kernel."""
    x = torch.arange(kernel_size, device=device, dtype=torch.float32) - kernel_size // 2
    kernel = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return kernel / kernel.sum()


def elastic_deformation(
    voxel_indices: torch.Tensor,
    dual_vertices: torch.Tensor,
    intersected: torch.Tensor,
    resolution: int,
    control_grid_size: int = 8,
    magnitude: float = 8.0,
    min_survival_ratio: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Apply a smooth elastic deformation to a sparse occupancy grid.

    Uses forward warping (displace each voxel) followed by Gaussian smoothing
    on the dense volume to fill single-voxel gaps left by the rounding step.
    This preserves thin structures better than inverse warping, which destroys
    features thinner than a few voxels via trilinear interpolation.

    Args:
        voxel_indices: (N, 3) int tensor of voxel coordinates in [0, resolution-1]
        dual_vertices: (N, 3) float tensor of local vertex positions in [0, 1]
        intersected:   (N, 3) bool tensor of edge intersection flags
        resolution:    grid resolution (e.g. 128)
        control_grid_size: number of control points per axis for the displacement field
        magnitude:     maximum displacement in voxel units
        min_survival_ratio: if fewer than this fraction of voxels survive,
                            fall back to the original data

    Returns:
        Augmented (voxel_indices, dual_vertices, intersected)
    """
    N = voxel_indices.shape[0]
    device = voxel_indices.device
    R = resolution

    # ── 1. Generate smooth displacement field on coarse grid ──
    G = control_grid_size
    disp_field = (torch.rand(1, 3, G, G, G, device=device) * 2 - 1) * magnitude

    # ── 2. Sample displacement at each voxel position ──
    norm_coords = (voxel_indices.float() / (R - 1)) * 2 - 1  # (N, 3) in [-1, 1]
    sample_grid = norm_coords.view(1, 1, 1, N, 3)

    sampled = F.grid_sample(
        disp_field, sample_grid,
        mode='bilinear', padding_mode='border', align_corners=True,
    )
    sampled_disp = sampled.squeeze(0).squeeze(1).squeeze(1).t()  # (N, 3)

    # ── 3. Forward-warp voxel coordinates ──
    new_float_coords = (voxel_indices.float() + sampled_disp).clamp(0.0, R - 1.0)
    new_voxel_indices = new_float_coords.round().int()

    # Adjust dual_vertices by fractional displacement within new voxel
    frac_offset = new_float_coords - new_voxel_indices.float()
    new_dual_vertices = (dual_vertices + frac_offset).clamp(0.0, 1.0)

    # ── 4. Deduplicate colliding voxels ──
    res2 = R * R
    keys = (
        new_voxel_indices[:, 0].long() * res2
        + new_voxel_indices[:, 1].long() * R
        + new_voxel_indices[:, 2].long()
    )
    order = torch.argsort(keys)
    sorted_keys = keys[order]
    first_occ_mask = torch.ones(N, dtype=torch.bool, device=device)
    first_occ_mask[1:] = sorted_keys[1:] != sorted_keys[:-1]
    unique_idx = order[first_occ_mask]

    if unique_idx.shape[0] < min_survival_ratio * N:
        return voxel_indices, dual_vertices, intersected

    deduped_vi = new_voxel_indices[unique_idx]
    deduped_dv = new_dual_vertices[unique_idx]
    deduped_inter = intersected[unique_idx]

    # ── 5. Gap-fill via Gaussian smoothing on dense volume ──
    # Forward warping can leave single-voxel gaps when adjacent voxels
    # shift apart. We smooth the binary volume with a small Gaussian and
    # re-threshold to fill these gaps without thickening the shape.
    vol = torch.zeros(1, 1, R, R, R, dtype=torch.float32, device=device)
    vi_long = deduped_vi.long()
    vol[0, 0, vi_long[:, 0], vi_long[:, 1], vi_long[:, 2]] = 1.0

    # Separable 3D Gaussian blur (sigma=1.0, kernel_size=5)
    k = _gaussian_kernel_1d(5, sigma=1.0, device=device)
    vol = F.conv3d(vol, k.view(1, 1, -1, 1, 1), padding=(2, 0, 0))
    vol = F.conv3d(vol, k.view(1, 1, 1, -1, 1), padding=(0, 2, 0))
    vol = F.conv3d(vol, k.view(1, 1, 1, 1, -1), padding=(0, 0, 2))

    # Fill only gaps: new voxels where smoothed value exceeds threshold
    # but original deduped volume was empty
    filled_mask = (vol[0, 0] > 0.25) & (vol[0, 0] < 0.99)
    filled_coords = filled_mask.nonzero(as_tuple=False).int()

    if filled_coords.shape[0] > 0:
        filled_dv = torch.full((filled_coords.shape[0], 3), 0.5,
                               dtype=deduped_dv.dtype, device=device)
        filled_inter = torch.zeros(filled_coords.shape[0], 3,
                                   dtype=deduped_inter.dtype, device=device)
        deduped_vi = torch.cat([deduped_vi, filled_coords], dim=0)
        deduped_dv = torch.cat([deduped_dv, filled_dv], dim=0)
        deduped_inter = torch.cat([deduped_inter, filled_inter], dim=0)

    return deduped_vi, deduped_dv, deduped_inter


def random_cubic_cutout(
    voxel_indices: torch.Tensor,
    dual_vertices: torch.Tensor,
    intersected: torch.Tensor,
    resolution: int,
    num_cutouts: int = 3,
    cutout_size_range: Tuple[float, float] = (0.1, 0.3),
    min_surviving_voxels: int = 100,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Randomly mask out cubic regions of the occupancy grid.

    Forces the encoder to not rely on any single local feature and is
    particularly well-suited for sparse-convolutional architectures since it
    directly modifies the sparse active set.

    Args:
        voxel_indices: (N, 3) int tensor of voxel coordinates
        dual_vertices: (N, 3) float tensor of local vertex positions
        intersected:   (N, 3) bool tensor of edge intersection flags
        resolution:    grid resolution
        num_cutouts:   number of cubic cutout regions to apply
        cutout_size_range: (min_frac, max_frac) of resolution for cube side length
        min_surviving_voxels: skip augmentation if fewer voxels would survive

    Returns:
        Augmented (voxel_indices, dual_vertices, intersected)
    """
    N = voxel_indices.shape[0]
    device = voxel_indices.device

    coords_f = voxel_indices.float()
    keep_mask = torch.ones(N, dtype=torch.bool, device=device)

    for _ in range(num_cutouts):
        # Sample random cube center and size
        size_frac = (
            torch.rand(1).item() * (cutout_size_range[1] - cutout_size_range[0])
            + cutout_size_range[0]
        )
        half_size = size_frac * resolution / 2.0

        center = torch.rand(3, device=device) * resolution

        # Axis-aligned bounding box check
        in_cutout = (
            (coords_f[:, 0] >= center[0] - half_size)
            & (coords_f[:, 0] <= center[0] + half_size)
            & (coords_f[:, 1] >= center[1] - half_size)
            & (coords_f[:, 1] <= center[1] + half_size)
            & (coords_f[:, 2] >= center[2] - half_size)
            & (coords_f[:, 2] <= center[2] + half_size)
        )
        keep_mask = keep_mask & ~in_cutout

    surviving = keep_mask.sum().item()
    if surviving < min_surviving_voxels:
        return voxel_indices, dual_vertices, intersected

    return (
        voxel_indices[keep_mask],
        dual_vertices[keep_mask],
        intersected[keep_mask],
    )


def apply_augmentations(
    voxel_indices: torch.Tensor,
    dual_vertices: torch.Tensor,
    intersected: torch.Tensor,
    resolution: int,
    elastic_config: Optional[dict] = None,
    cutout_config: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Apply elastic deformation and/or random cutout augmentations.

    Args:
        voxel_indices: (N, 3) int tensor
        dual_vertices: (N, 3) float tensor
        intersected:   (N, 3) bool tensor
        resolution:    grid resolution
        elastic_config: kwargs for elastic_deformation (or None to skip)
        cutout_config:  kwargs for random_cubic_cutout (or None to skip)

    Returns:
        Augmented (voxel_indices, dual_vertices, intersected)
    """
    if elastic_config is not None:
        voxel_indices, dual_vertices, intersected = elastic_deformation(
            voxel_indices, dual_vertices, intersected, resolution, **elastic_config
        )

    if cutout_config is not None:
        voxel_indices, dual_vertices, intersected = random_cubic_cutout(
            voxel_indices, dual_vertices, intersected, resolution, **cutout_config
        )

    return voxel_indices, dual_vertices, intersected
