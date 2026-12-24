"""DECA (DiffusionRig's copy, downloaded into third_party/ by install.sh), set up for InstaFace."""
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
DECA_CODE = REPO_ROOT / "third_party" / "diffusion-rig"


def _import():
    if not (DECA_CODE / "decalib").exists():
        raise FileNotFoundError(f"DECA code not found in {DECA_CODE}; run: python scripts/download_models.py")
    if str(DECA_CODE) not in sys.path:
        sys.path.insert(0, str(DECA_CODE))
    import face_alignment
    if not hasattr(face_alignment.LandmarksType, "_2D"):  # renamed in face_alignment 1.5
        face_alignment.LandmarksType._2D = face_alignment.LandmarksType.TWO_D


def load_deca(deca_dir, device="cuda"):
    """DECA with the FLAME texture space; all files from `deca_dir`."""
    _import()
    from decalib.deca import DECA
    from decalib.utils.config import cfg as base_cfg

    d = Path(deca_dir)
    cfg = base_cfg.clone()
    cfg.deca_dir = str(d)
    cfg.pretrained_modelpath = str(d / "deca_model.tar")
    cfg.rasterizer_type = "pytorch3d"
    m = cfg.model
    m.topology_path = str(d / "head_template.obj")
    m.dense_template_path = str(d / "texture_data_256.npy")
    m.fixed_displacement_path = str(d / "fixed_displacement_256.npy")
    m.flame_model_path = str(d / "generic_model.pkl")
    m.flame_lmk_embedding_path = str(d / "landmark_embedding.npy")
    m.face_mask_path = str(d / "uv_face_mask.png")
    m.face_eye_mask_path = str(d / "uv_face_eye_mask.png")
    m.mean_tex_path = str(d / "mean_texture.jpg")
    m.tex_path = str(d / "FLAME_texture.npz")
    m.tex_type = "FLAME"
    m.use_tex = True
    deca = DECA(config=cfg, device=device)
    torch.backends.cudnn.benchmark = False  # decalib turns it on; it wastes GPU memory
    return deca


def test_data(size=256):
    """DECA's face cropper (FAN landmarks)."""
    _import()
    from decalib.datasets.datasets import TestData
    data = TestData([], iscrop=True, size=size)
    torch.backends.cudnn.benchmark = False
    return data
