"""Stage 1 data: DECA maps (albedo, normal, render) and ArcFace embeddings for a folder of aligned faces.

    python scripts/prepare_data.py --data_dir ffhq_aligned_256/ --output_dir data/ffhq_instaface
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from insightface.app import FaceAnalysis
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from instaface.deca import load_deca, test_data  # noqa: E402

PRE = REPO_ROOT / "pretrained"


def face_app(size):
    app = FaceAnalysis(name="antelopev2", root=str(PRE / "antelopev2"), providers=["CPUExecutionProvider"],
                       allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=0, det_size=(size, size))
    return app


def resize_for_detection(img, max_side=1280, min_side=1024, base=64):
    w, h = img.size
    r = min_side / min(h, w)
    w, h = round(r * w), round(r * h)
    r = max_side / max(h, w)
    img = img.resize([round(r * w), round(r * h)], Image.BILINEAR)
    return img.resize([(round(r * w) // base) * base, (round(r * h) // base) * base], Image.BILINEAR)


def face_embedding(img, app, size=512):
    """ArcFace embedding of the largest face; retries with smaller detection sizes."""
    arr = cv2.cvtColor(np.array(resize_for_detection(img)), cv2.COLOR_RGB2BGR)
    while size > 0:
        faces = app.get(arr)
        if faces:
            return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])).embedding
        size -= 32
        app = face_app(size)
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--use_meanshape", action="store_true")
    a = p.parse_args()

    out = Path(a.output_dir)
    dirs = {k: out / k for k in ("images", "albedos", "normals", "renders", "face_embs")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    app = face_app(512)
    deca = load_deca(PRE / "deca")
    data = test_data(size=a.image_size)
    data.imagepath_list = sorted(str(f) for f in Path(a.data_dir).iterdir()
                                 if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    loader = DataLoader(data, batch_size=a.batch_size)

    mean_shape = None
    if a.use_meanshape:
        with torch.no_grad():
            shapes = [deca.encode(d["image"].cuda()[None])["shape"] for d in data]
        mean_shape = torch.cat(shapes).mean(0, keepdim=True)
        with open(out / "mean_shape.pkl", "wb") as f:
            pickle.dump(mean_shape, f)

    for b, batch in enumerate(tqdm(loader)):
        with torch.no_grad():
            code = deca.encode(batch["image"].cuda())
            if mean_shape is not None:
                code["shape"] = mean_shape.repeat(batch["image"].shape[0], 1)
            tform = torch.inverse(batch["tform"]).transpose(1, 2).cuda()
            original = batch["original_image"].cuda()
            op, _ = deca.decode(code, render_orig=True, original_image=original, tform=tform)
        for j in range(original.shape[0]):
            k = f"{b * a.batch_size + j:06d}"
            save_image(op["albedo_images"][j].cpu(), dirs["albedos"] / f"albedo_{k}.png")
            save_image(op["normal_images"][j].cpu(), dirs["normals"] / f"normal_{k}.png")
            save_image(op["rendered_images"][j].cpu(), dirs["renders"] / f"rendered_{k}.png")
            img = Image.fromarray((original[j].cpu().numpy() * 255).astype("uint8").transpose(1, 2, 0))
            img.save(dirs["images"] / f"image_{k}.png")
            emb = face_embedding(img, app)
            if emb is None:
                print(f"no face found in image {k}")
            np.save(dirs["face_embs"] / f"face_emb_{k}.npy", emb)


if __name__ == "__main__":
    main()
