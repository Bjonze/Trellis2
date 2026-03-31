import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # Can save GPU memory
os.environ['ATTN_BACKEND'] = 'sdpa'  # Use PyTorch native SDPA (no flash_attn needed)
import cv2
import imageio
from PIL import Image
import torch
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.utils import render_utils
from trellis2.renderers import EnvMap
import o_voxel

# 1. Setup Environment Map
envmap = EnvMap(torch.tensor(
    cv2.cvtColor(cv2.imread('assets/hdri/forest.exr', cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB),
    dtype=torch.float32, device='cuda'
))

# 2. Load Pipeline
# Use dinov3_checkpoint="timm" to load DINOv3 weights via timm (no HF access needed),
# or pass a local .pth path: dinov3_checkpoint="/path/to/checkpoint.pth"
pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B", dinov3_checkpoint="timm")
pipeline.cuda()

# 3. Load Image & Run
INPUT_FILE_NAME = "vulcano_2"

image = Image.open(f"assets/rat_imgs/input/{INPUT_FILE_NAME}.png")
mesh = pipeline.run(image)[0]
mesh.simplify(16777216) # nvdiffrast limit

# 4. Render Video
video = render_utils.make_pbr_vis_frames(render_utils.render_video(mesh, envmap=envmap))
imageio.mimsave(f"/home/bmsha/TRELLIS.2/assets/rat_imgs/output/{INPUT_FILE_NAME}.mp4", video, fps=15)

# 5. Export to GLB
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
glb.export(f"/home/bmsha/TRELLIS.2/assets/rat_imgs/output/{INPUT_FILE_NAME}.glb")