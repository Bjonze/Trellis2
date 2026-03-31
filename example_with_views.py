import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # Can save GPU memory
os.environ['ATTN_BACKEND'] = 'sdpa'  # Use PyTorch native SDPA (no flash_attn needed)
import cv2
import imageio
import numpy as np
from PIL import Image
import torch
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.utils import render_utils
from trellis2.renderers import EnvMap
import o_voxel

INPUT_FILE_DIR = "batch1"
NUM_RES = [1024]  # Resolutions for orthographic views (powers of 2 recommended)
PIXELART = False          # Set to True to also produce pixel art versions
PIXELART_SIZE = 512       # Pixel art grid resolution (e.g. 32 = 32x32 pixels)
PIXELART_COLORS = 16     # Number of colors in the palette
EXPORT_NORMALS = True     # Save per-view normal maps for in-game lighting
NORMAL_REFERENCE_VIEW_INDEX = 0  # Rebase all normal maps to this camera basis (0..7)
# Normal export mode:
#   'camera'    -> keep normals exactly in each view camera space (default)
#   'reference' -> rotate normals into NORMAL_REFERENCE_VIEW_INDEX camera basis
NORMAL_EXPORT_SPACE = 'camera'
OUTPUT_DIR = f"/home/bmsha/TRELLIS.2/assets/rat_imgs/output/{INPUT_FILE_DIR}"


def to_pixel_art(rgba: np.ndarray, pixel_size: int = 32, n_colors: int = 16) -> np.ndarray:
    """
    Convert an RGBA image to pixel art.

    Algorithm (inspired by gametorch/image_to_pixel_art_wasm):
      1. Quantize opaque pixel colors to n_colors via k-means in Lab space
      2. Downscale to pixel_size x pixel_size using per-block color histogram
         (mode selection, not averaging — preserves hard edges)
      3. Return the small RGBA image (nearest-neighbor upscale left to caller)

    Args:
        rgba:       (H, W, 4) uint8 RGBA image
        pixel_size: output grid resolution
        n_colors:   palette size for k-means quantization

    Returns:
        (pixel_size, pixel_size, 4) uint8 RGBA pixel art
    """
    from sklearn.cluster import KMeans
    from skimage.color import rgb2lab, lab2rgb

    h, w = rgba.shape[:2]
    rgb = rgba[:, :, :3].astype(np.float64) / 255.0
    alpha = rgba[:, :, 3]

    # --- Step 1: k-means color quantization in Lab space ---
    opaque_mask = alpha > 0
    if opaque_mask.sum() == 0:
        return np.zeros((pixel_size, pixel_size, 4), dtype=np.uint8)

    lab_img = rgb2lab(rgb)  # (H, W, 3)
    opaque_lab = lab_img[opaque_mask]

    n_colors = min(n_colors, len(opaque_lab))
    km = KMeans(n_clusters=n_colors, n_init=4, random_state=0).fit(opaque_lab)
    labels_full = np.full((h, w), -1, dtype=np.int32)
    labels_full[opaque_mask] = km.labels_

    # Build quantized RGB palette
    palette_lab = km.cluster_centers_
    palette_rgb = np.clip(lab2rgb(palette_lab.reshape(1, -1, 3)).reshape(-1, 3), 0, 1)
    palette_rgb_u8 = (palette_rgb * 255).astype(np.uint8)

    # Quantized full image (used for histogram downscale)
    quantized = np.zeros((h, w, 3), dtype=np.uint8)
    for ci in range(n_colors):
        quantized[labels_full == ci] = palette_rgb_u8[ci]

    # --- Step 2: histogram-based downscale ---
    out = np.zeros((pixel_size, pixel_size, 4), dtype=np.uint8)
    block_h = h / pixel_size
    block_w = w / pixel_size

    for py in range(pixel_size):
        y0 = int(py * block_h)
        y1 = int((py + 1) * block_h)
        for px in range(pixel_size):
            x0 = int(px * block_w)
            x1 = int((px + 1) * block_w)

            block_alpha = alpha[y0:y1, x0:x1]
            opaque_count = np.count_nonzero(block_alpha > 0)

            if opaque_count < (y1 - y0) * (x1 - x0) * 0.25:
                # Mostly transparent → transparent pixel
                continue

            # Histogram over quantized label indices in this block
            block_labels = labels_full[y0:y1, x0:x1]
            block_labels_opaque = block_labels[block_alpha > 0]
            if len(block_labels_opaque) == 0:
                continue
            counts = np.bincount(block_labels_opaque, minlength=n_colors)
            winner = int(np.argmax(counts))
            out[py, px, :3] = palette_rgb_u8[winner]
            out[py, px, 3] = 255

    return out


def decode_normal_rgb_u8_to_signed(normal_u8: np.ndarray) -> np.ndarray:
    normal = normal_u8.astype(np.float32) / 255.0
    normal = -(normal * 2.0 - 1.0)
    norm = np.linalg.norm(normal, axis=2, keepdims=True)
    normal = normal / np.clip(norm, 1e-8, None)
    return normal


def encode_signed_normal_to_rgb_u8(normal: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(normal, axis=2, keepdims=True)
    normal = normal / np.clip(norm, 1e-8, None)
    normal01 = -normal * 0.5 + 0.5
    return np.clip(normal01 * 255.0, 0, 255).astype(np.uint8)


def rebase_normal_map(normal_u8: np.ndarray, rotation_view_to_ref: np.ndarray) -> np.ndarray:
    normal_view = decode_normal_rgb_u8_to_signed(normal_u8)
    normal_ref = np.einsum('ij,hwj->hwi', rotation_view_to_ref.astype(np.float32), normal_view)
    return encode_signed_normal_to_rgb_u8(normal_ref)

class _RotatedEnvMap:
    """Wraps an EnvMap and pre-rotates all world-space vectors by R before envmap
    sampling, so the environment appears to follow the camera yaw.

    The rotation R = R_z(θ) maps the front-facing normal at yaw θ back to the
    reference direction (yaw 0), making lighting identical relative to the camera
    in every view.  The underlying cubemap is shared — no per-view rebuild cost.
    """
    def __init__(self, base: EnvMap, R: torch.Tensor):
        self._base = base
        self._R = R  # [3, 3]

    @property
    def _backend(self):
        return self._base._backend

    def shade(self, gb_pos, gb_normal, kd, ks, view_pos, specular=True):
        R = self._R
        return self._base._backend.shade(
            gb_pos    @ R.T,
            gb_normal @ R.T,
            kd, ks,
            view_pos  @ R.T,
            specular,
        )

    def sample(self, directions: torch.Tensor) -> torch.Tensor:
        return self._base.sample(directions @ self._R.T)


# 1. Setup Environment Map
envmap = EnvMap(torch.tensor(
    cv2.cvtColor(cv2.imread('assets/hdri/forest.exr', cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB),
    dtype=torch.float32, device='cuda'
))

# 2. Load Pipeline
pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B", dinov3_checkpoint="timm")
pipeline.cuda()

# 3. Load Image & Run
os.makedirs(OUTPUT_DIR, exist_ok=True)

for im in os.listdir(f"assets/rat_imgs/input/{INPUT_FILE_DIR}"):
    if os.path.exists(f"{OUTPUT_DIR}/{os.path.splitext(im)[0]}"):
        print(f"Skipping {im} since output already exists.")
        continue
    if not im.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue

    # Release GPU tensors from the previous iteration before starting a new pipeline run.
    # The old mesh (and camera tensors) would otherwise stay alive throughout pipeline.run(),
    # doubling peak VRAM usage and causing OOM on larger batches.
    for _var in ('mesh', 'video', 'result', 'extr', 'intr'):
        globals().pop(_var, None)
    torch.cuda.empty_cache()

    INPUT_FILE_NAME = os.path.splitext(im)[0]
    print(f"Processing {INPUT_FILE_NAME}...")
    image = Image.open(f"assets/rat_imgs/input/{INPUT_FILE_DIR}/{im}")
    mesh = pipeline.run(image)[0]
    mesh.simplify(16777216)  # nvdiffrast limit

    # 4. Render Video
    video = render_utils.make_pbr_vis_frames(render_utils.render_video(mesh, envmap=envmap))
    imageio.mimsave(f"{OUTPUT_DIR}/{INPUT_FILE_NAME}.mp4", video, fps=15)

    # 5. Render 8 orthographic isometric views at 45-degree increments
    # Large distance + tiny FOV = effectively orthographic (<0.01% distortion)
    yaws = [i * 45 * np.pi / 180 for i in range(8)]       # 0°, 45°, 90°, ... 315°
    pitchs = [30 * np.pi / 180] * 8                        # 45° elevation (isometric)
    ortho_r = 50
    # Worst-case projected half-extent of the unit cube [-0.5,0.5]³ onto the camera
    # up-axis occurs at 45° yaw (diagonal views): 0.5*(sin(pitch)*√2 + cos(pitch)).
    # Using this ensures no clipping at any yaw while keeping FOV consistent.
    _p = pitchs[0]
    ortho_half = 0.5 * (np.sin(_p) * np.sqrt(2) + np.cos(_p))
    ortho_fov = np.degrees(2 * np.arctan(ortho_half / ortho_r))
    distances = [ortho_r] * 8
    fovs = [ortho_fov] * 8

    extr, intr = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitchs, distances, fovs)

    rot_view_to_ref = None
    if NORMAL_EXPORT_SPACE == 'reference':
        rot_world_to_cam = [ex[:3, :3].detach().cpu().numpy() for ex in extr]
        if not (0 <= NORMAL_REFERENCE_VIEW_INDEX < len(rot_world_to_cam)):
            raise ValueError(
                f"NORMAL_REFERENCE_VIEW_INDEX={NORMAL_REFERENCE_VIEW_INDEX} out of range for {len(rot_world_to_cam)} views"
            )
        ref_rot_world_to_cam = rot_world_to_cam[NORMAL_REFERENCE_VIEW_INDEX]
        rot_view_to_ref = [ref_rot_world_to_cam @ rot.T for rot in rot_world_to_cam]
    elif NORMAL_EXPORT_SPACE != 'camera':
        raise ValueError(f"Unsupported NORMAL_EXPORT_SPACE: {NORMAL_EXPORT_SPACE}")

    # Uniform envmap: every direction emits the same radiance, so the diffuse
    # integral is identical for all surface normals — no directional shadows.
    # Tune UNIFORM_LIGHT_INTENSITY if renders appear too bright or too dark.
    UNIFORM_LIGHT_INTENSITY = 1.0
    flat_envmap = EnvMap(torch.full((4, 8, 3), UNIFORM_LIGHT_INTENSITY, dtype=torch.float32, device='cuda'))

    for res in NUM_RES:
        renderer = render_utils.get_renderer(mesh, resolution=res, near=1, far=200)
        result = {}
        for j, (yaw_angle, ex, ix) in enumerate(zip(yaws, extr, intr)):
            frame = renderer.render(mesh, ex, ix, envmap=flat_envmap)
            for k, v in frame.items():
                if k not in result:
                    result[k] = []
                if v.dim() == 2:
                    v = v[None].repeat(3, 1, 1)
                result[k].append(np.clip(v.detach().cpu().numpy().transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8))

        normals = result.get('normal', None)
        if EXPORT_NORMALS and normals is None:
            raise KeyError("Renderer output does not contain 'normal'; cannot export normal maps.")

        for i, (rgb, mask) in enumerate(zip(result['shaded'], result['mask'])):
            angle = i * 45
            img_save_path = f"{OUTPUT_DIR}/{INPUT_FILE_NAME}/{res}x{res}/{INPUT_FILE_NAME}_view_{angle:03d}.png"
            os.makedirs(os.path.dirname(img_save_path), exist_ok=True)
            rgba = np.concatenate([rgb, mask[:, :, :1]], axis=2)
            Image.fromarray(rgba, 'RGBA').save(img_save_path)
            print(f"Saved view at {angle}° yaw with resolution {res}")

            if EXPORT_NORMALS:
                normal = normals[i]
                if NORMAL_EXPORT_SPACE == 'reference':
                    normal = rebase_normal_map(normal, rot_view_to_ref[i])
                normal_rgba = np.concatenate([normal, mask[:, :, :1]], axis=2)
                normal_save_path = (
                    f"{OUTPUT_DIR}/{INPUT_FILE_NAME}/{res}x{res}_normal/"
                    f"{INPUT_FILE_NAME}_view_{angle:03d}_normal.png"
                )
                os.makedirs(os.path.dirname(normal_save_path), exist_ok=True)
                Image.fromarray(normal_rgba, 'RGBA').save(normal_save_path)

            if res == NUM_RES[-1]:  # Only do pixel art for the highest resolution (best quality source)
                if PIXELART:
                    pa = to_pixel_art(rgba, pixel_size=PIXELART_SIZE, n_colors=PIXELART_COLORS)
                    pa_dir = f"{OUTPUT_DIR}/{INPUT_FILE_NAME}/{res}x{res}_pixelart_{PIXELART_SIZE}"
                    os.makedirs(pa_dir, exist_ok=True)
                    # Save at native pixel_size (tiny, crisp)
                    Image.fromarray(pa, 'RGBA').save(
                        f"{pa_dir}/{INPUT_FILE_NAME}_view_{angle:03d}.png")
                    # Also save upscaled to original res with nearest-neighbor (blocky look)
                    Image.fromarray(pa, 'RGBA').resize(
                        (res, res), Image.NEAREST
                    ).save(f"{pa_dir}/{INPUT_FILE_NAME}_view_{angle:03d}_upscaled.png")
                    print(f"  + pixel art ({PIXELART_SIZE}x{PIXELART_SIZE}, {PIXELART_COLORS} colors)")

    print("All views rendered and saved.")

#6. Export to GLB
glb = o_voxel.postprocess.to_glb(
    vertices            =   mesh.vertices,
    faces               =   mesh.faces,
    attr_volume         =   mesh.attrs,
    coords              =   mesh.coords,
    attr_layout         =   mesh.layout,
    voxel_size          =   mesh.voxel_size,
    aabb                =   [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
    decimation_target   =   1000000,
    texture_size        =   4096,
    remesh              =   True,
    remesh_band         =   1,
    remesh_project      =   0,
    verbose             =   True
)
glb.export(f"{OUTPUT_DIR}/{INPUT_FILE_NAME}.glb")
