"""Rigging accuracy by DECA re-inference; the same terms form the 3D-MRD loss."""
from __future__ import annotations

import tempfile
from pathlib import Path

import torch


def flame_landmarks(deca, shape, exp, pose):
    """68 FLAME 3D landmarks (B, 68, 3) in metres."""
    _, _, lmk3d = deca.flame(shape_params=shape, expression_params=exp, pose_params=pose)
    return lmk3d


def pose_landmark_error(deca, shape, exp, pose_a, pose_b):
    """Landmark distance (mm) when only the global head rotation differs."""
    pa = torch.cat([pose_a[:, :3], pose_b[:, 3:]], dim=1)
    la = flame_landmarks(deca, shape, exp, pa)
    lb = flame_landmarks(deca, shape, exp, pose_b)
    return (la - lb).norm(dim=-1).mean(dim=-1) * 1000.0


def expression_landmark_error(deca, shape, exp_a, jaw_a, exp_b, jaw_b):
    """Landmark distance (mm) when only expression + jaw differ (head rotation 0)."""
    zero = torch.zeros_like(jaw_a)
    la = flame_landmarks(deca, shape, exp_a, torch.cat([zero, jaw_a], dim=1))
    lb = flame_landmarks(deca, shape, exp_b, torch.cat([zero, jaw_b], dim=1))
    return (la - lb).norm(dim=-1).mean(dim=-1) * 1000.0


def light_render_error(deca, normals, mask, light_a, light_b):
    """Mean squared shading difference on fixed normals (B,3,H,W), face pixels only."""
    sa = deca.render.add_SHlight(normals, light_a)
    sb = deca.render.add_SHlight(normals, light_b)
    d = ((sa - sb) ** 2).mean(dim=1, keepdim=True) * mask
    return d.sum(dim=(1, 2, 3)) / mask.sum(dim=(1, 2, 3)).clamp(min=1.0)


def face_normals(deca, code):
    """Normals and face mask of the DECA face for `code` (at DECA's 224 px)."""
    from decalib.utils import util  # importable once DECA is loaded (instaface.deca)
    verts, _, _ = deca.flame(shape_params=code["shape"], expression_params=code["exp"], pose_params=code["pose"])
    trans = util.batch_orth_proj(verts, code["cam"])
    trans[:, :, 1:] = -trans[:, :, 1:]
    ops = deca.render(verts, trans, deca.flametex(code["tex"]), code["light"])
    return ops["normal_images"], ops["alpha_images"]


@torch.no_grad()
def reinfer(editor, image) -> dict:
    """C_raw = E_DECA(image) for a PIL image (uses DECA's own face crop)."""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "reinfer.png"
        image.save(p)
        item = editor._load_item(p)
    return editor.deca.encode(item["image"].unsqueeze(0).to(editor.device))


@torch.no_grad()
def rigging_errors(editor, image, code_eval: dict) -> dict:
    """All three rigging errors of a generated image against the intended codes."""
    deca = editor.deca
    raw = reinfer(editor, image)
    shape = code_eval["shape"]
    normals, mask = face_normals(deca, code_eval)
    return {
        "pose_mm": pose_landmark_error(deca, shape, code_eval["exp"], raw["pose"], code_eval["pose"]).item(),
        "exp_mm": expression_landmark_error(deca, shape, raw["exp"], raw["pose"][:, 3:],
                                            code_eval["exp"], code_eval["pose"][:, 3:]).item(),
        "light": light_render_error(deca, normals, mask, raw["light"], code_eval["light"]).item(),
    }
