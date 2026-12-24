"""Download every model file into pretrained/ (run by install.sh; safe to run again).

    python scripts/download_models.py
"""
import argparse
import getpass
import hashlib
import io
import os
import pickle
import shutil
import subprocess
import sys
import types
import urllib.request
import warnings
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRE = ROOT / "pretrained"

WEIGHTS_REPO = os.environ.get("INSTAFACE_WEIGHTS_REPO", "arnobk511/instaface")
DECA_GITHUB = "https://github.com/yfeng95/DECA/raw/master/data/"
DECA_PUBLIC = ["head_template.obj", "landmark_embedding.npy", "fixed_displacement_256.npy", "uv_face_eye_mask.png",
               "mean_texture.jpg", "texture_data_256.npy", "uv_face_mask.png"]
DECA_CODE_COMMIT = "92324f7582ef316b07870e9d9dcbcdd01cc4d77c"  # adobe-research/diffusion-rig (DECA with InstaFace's changes)
DECA_CODE_URL = f"https://github.com/adobe-research/diffusion-rig/archive/{DECA_CODE_COMMIT}.zip"
THIRD = ROOT / "third_party" / "diffusion-rig"
DECA_MODEL_GDRIVE_ID = "1rp8kdyLPvErw2dTmqtjISRVvQLj6Yzje"
ANTELOPE_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip"
FLAME_URL = "https://download.is.tue.mpg.de/download.php?domain=flame&sfile={}&resume=1"
FAN_URLS = ["https://www.adrianbulat.com/downloads/python-fan/2DFAN4-11f355bf06.pth.tar",
            "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth"]

SHA256 = {  # expected checksums of the downloaded files (FLAME files are checked by their own site)
    "adjustment_modules/checkpoint_exp_epoch1_batch2958.pth": "6301cbccc88205e9424770e6f5fdba74c342d272a6dd92c092b538e69b74c402",
    "adjustment_modules/checkpoint_light_epoch1_batch3828.pth": "71bd97b9ddc0e677c9112455ea639df1364422e6c12b91f62591e2152a6d159e",
    "adjustment_modules/checkpoint_pose_epoch1_batch1647.pth": "52c133ce2705452ca47c40784a6f1a6a946a0078da23c0c6a877de3543e7e311",
    "antelopev2/models/antelopev2/glintr100.onnx": "4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf",
    "antelopev2/models/antelopev2/scrfd_10g_bnkps.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    "deca/deca_model.tar": "e714ed293054cba5eea9c96bd3b6b57880074cd84b3fd00d606cbaf0bee7c5c2",
    "deca/fixed_displacement_256.npy": "296d01113d67bdaace6f6fe741f7d855e58dc0707f0bb113758520ffa5d8cb93",
    "deca/head_template.obj": "dd5bfbce75adb99b1963f43bca7ec3557bd4a7321f8fc515f4100599e80d99f2",
    "deca/landmark_embedding.npy": "8095348eeafce5a02f6bd8765146307f9567a3f03b316d788a2e47336d667954",
    "deca/mean_texture.jpg": "34364c02dec9dfb30580d1575b375553c6cd8d5da5caa6ac5a611ce65b91f529",
    "deca/texture_data_256.npy": "8563919927a2bc2ea7343d0ceef35254105d21a1947f00e5ca39e01d6ed1f9f1",
    "deca/uv_face_mask.png": "bbf570444e3dddcdc54eaab7eeece97fe87d61cc3761e2c8b22ef495905e56fa",
    "deca/uv_face_eye_mask.png": "a5069d8ffaf020008ae92d5062c4e98600f723aac4eb869731f190e4630467b5",
    "instaface/denoising_unet.pth": "11f3f8f4120c425a22a825993a1a50d18b88f3a7bd4d109a642dabb9127581f1",
    "instaface/image_proj_model.pth": "a4408861830f87cb5e92dc17e1eb129204a3f30de18c2e022e0d5d7700041d23",
    "instaface/reference_unet.pth": "8bfb1355165ebac14d2dd0de0a15b334d4de47356c888928bc07b7a19f84ae8d",
}

FLAME_HELP = """
FLAME (the 3D face model) is free but needs your own account:
  1. Open https://flame.is.tue.mpg.de/register.php and register (confirm the e-mail).
  2. Log in once on that website and accept the licence.
  3. Enter the same e-mail and password below.
"""

HF_HELP = """
The InstaFace weights are in a private Hugging Face repository.
Paste the access token you received from the authors (it starts with hf_).
"""

OWN = ["instaface/denoising_unet.pth", "instaface/reference_unet.pth", "instaface/image_proj_model.pth",
       "adjustment_modules/checkpoint_pose_epoch1_batch1647.pth",
       "adjustment_modules/checkpoint_exp_epoch1_batch2958.pth",
       "adjustment_modules/checkpoint_light_epoch1_batch3828.pth"]
ANTELOPE = [f"antelopev2/models/antelopev2/{f}" for f in ("scrfd_10g_bnkps.onnx", "glintr100.onnx")]  # detector, ArcFace
REQUIRED = OWN + ANTELOPE + ["deca/deca_model.tar", "deca/generic_model.pkl", "deca/FLAME_texture.npz"] + \
    [f"deca/{f}" for f in DECA_PUBLIC]


class _ChStub:
    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"x": state})


class _StubUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return _ChStub if module.startswith("chumpy") else super().find_class(module, name)


def convert_flame(src, dst: Path):
    """Plain-numpy copy of the FLAME pickle (no chumpy needed). src: path or file object."""
    import numpy as np
    sys.modules.setdefault("chumpy", types.ModuleType("chumpy"))
    f = open(src, "rb") if isinstance(src, (str, Path)) else src
    model = _StubUnpickler(f, encoding="latin1").load()
    plain = {k: (np.asarray(v.__dict__["x"]) if isinstance(v, _ChStub) else v) for k, v in model.items()}
    with open(dst, "wb") as out:
        pickle.dump(plain, out, protocol=4)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def step(msg):
    print(f"\n==> {msg}", flush=True)


def get_instaface_weights():
    if all((PRE / f).exists() for f in OWN):
        return
    step(f"InstaFace weights (7.5 GB) from huggingface.co/{WEIGHTS_REPO}")
    from huggingface_hub import login, snapshot_download
    from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError
    token = os.environ.get("HF_TOKEN")
    for attempt in range(2):
        try:
            snapshot_download(WEIGHTS_REPO, local_dir=PRE, local_dir_use_symlinks=False, token=token,
                              allow_patterns=["instaface/*", "adjustment_modules/*"])
            return
        except (RepositoryNotFoundError, HfHubHTTPError) as e:
            if attempt:
                sys.exit(f"\nNo access to {WEIGHTS_REPO} with this token ({type(e).__name__}).")
            print(HF_HELP)
            token = getpass.getpass("Hugging Face token: ").strip()
            login(token=token, add_to_git_credential=False)  # remembered for next runs


def get_deca_code():
    if (THIRD / "decalib" / "deca.py").exists():
        return
    step("DECA code (DiffusionRig, pinned commit)")
    with urllib.request.urlopen(DECA_CODE_URL) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    for n in z.namelist():
        rel = n.split("/", 1)[1] if "/" in n else ""
        if (rel.startswith("decalib/") or rel == "LICENSE.md") and not n.endswith("/"):
            out = THIRD / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(n) as f, open(out, "wb") as o:
                shutil.copyfileobj(f, o)


def get_deca():
    deca = PRE / "deca"
    deca.mkdir(parents=True, exist_ok=True)
    for f in DECA_PUBLIC:
        if not (deca / f).exists():
            step(f"DECA file {f}")
            urllib.request.urlretrieve(DECA_GITHUB + f, deca / f)
    if not (deca / "deca_model.tar").exists():
        step("DECA model (434 MB)")
        subprocess.check_call([sys.executable, "-m", "gdown", DECA_MODEL_GDRIVE_ID, "-O", str(deca / "deca_model.tar")])


def get_antelopev2():
    if all((PRE / f).exists() for f in ANTELOPE):
        return
    step("InsightFace antelopev2 face detector and ArcFace (360 MB zip)")
    with urllib.request.urlopen(ANTELOPE_URL) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    out = PRE / "antelopev2" / "models" / "antelopev2"
    out.mkdir(parents=True, exist_ok=True)
    for n in z.namelist():
        if Path(n).name in {Path(a).name for a in ANTELOPE}:
            with z.open(n) as f, open(out / Path(n).name, "wb") as o:
                shutil.copyfileobj(f, o)


def get_hub_models():
    from huggingface_hub import snapshot_download
    step("VAE stabilityai/sd-vae-ft-mse and CLIP image encoder openai/clip-vit-large-patch14")
    snapshot_download("stabilityai/sd-vae-ft-mse", allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"])
    snapshot_download("openai/clip-vit-large-patch14", allow_patterns=["config.json", "model.safetensors"])


def get_face_alignment():
    step("face_alignment landmark and face detector models (190 MB)")
    import torch
    for url in FAN_URLS:
        torch.hub.load_state_dict_from_url(url, map_location="cpu", progress=False)


def _flame_zip(sfile, user, password) -> zipfile.ZipFile:
    import requests
    r = requests.post(FLAME_URL.format(sfile), data={"username": user, "password": password}, timeout=600)
    if r.status_code != 200 or not r.content.startswith(b"PK"):
        sys.exit(f"\nFLAME download of {sfile} failed: wrong e-mail/password, or the licence was not accepted "
                 f"on https://flame.is.tue.mpg.de yet.")
    return zipfile.ZipFile(io.BytesIO(r.content))


def _member(z: zipfile.ZipFile, name: str) -> str:
    hits = [n for n in z.namelist() if n.endswith(name)]
    if not hits:
        sys.exit(f"{name} not found in the FLAME zip ({z.namelist()[:5]} ...)")
    return hits[0]


def get_flame(args):
    deca = PRE / "deca"
    need_model = not (deca / "generic_model.pkl").exists()
    need_tex = not (deca / "FLAME_texture.npz").exists()
    if not (need_model or need_tex):
        return
    step("FLAME 3D face model")
    zips = {}
    if args.flame_zip:
        zips["model"] = zipfile.ZipFile(args.flame_zip)
    if args.texture_zip:
        zips["tex"] = zipfile.ZipFile(args.texture_zip)
    if (need_model and "model" not in zips) or (need_tex and "tex" not in zips):
        print(FLAME_HELP)
        user = os.environ.get("FLAME_USER") or input("FLAME e-mail: ").strip()
        password = os.environ.get("FLAME_PASSWORD") or getpass.getpass("FLAME password: ")
        if need_model and "model" not in zips:
            print("downloading FLAME2020.zip ...", flush=True)
            zips["model"] = _flame_zip("FLAME2020.zip", user, password)
        if need_tex and "tex" not in zips:
            print("downloading TextureSpace.zip ...", flush=True)
            zips["tex"] = _flame_zip("TextureSpace.zip", user, password)
    if need_model:
        with zips["model"].open(_member(zips["model"], "generic_model.pkl")) as f:
            convert_flame(io.BytesIO(f.read()), deca / "generic_model.pkl")
    if need_tex:
        with zips["tex"].open(_member(zips["tex"], "FLAME_texture.npz")) as f, open(deca / "FLAME_texture.npz", "wb") as out:
            shutil.copyfileobj(f, out)


def check():
    missing = [f for f in REQUIRED if not (PRE / f).exists()]
    if not (THIRD / "decalib" / "deca.py").exists():
        missing.append("third_party/diffusion-rig/decalib")
    if missing:
        print("\nMissing files:\n  " + "\n  ".join(f"pretrained/{m}" for m in missing))
        return False
    step("checking files")
    bad = [rel for rel, digest in SHA256.items() if sha256(PRE / rel) != digest]
    if bad:
        print("Corrupted files (delete them and run again):\n  " + "\n  ".join(bad))
        return False
    return True


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flame-zip", type=Path, help="FLAME2020.zip if already downloaded")
    ap.add_argument("--texture-zip", type=Path, help="TextureSpace.zip if already downloaded")
    args = ap.parse_args()
    PRE.mkdir(exist_ok=True)
    get_instaface_weights()
    get_antelopev2()
    get_deca_code()
    get_deca()
    get_hub_models()
    get_face_alignment()
    get_flame(args)
    ok = check()
    print("\nSetup complete." if ok else "\nSetup not complete, see above.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
