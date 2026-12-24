"""Edit one portrait from the command line.

    python scripts/edit_portrait.py --source a.png --target b.png --mode pose exp light
    python scripts/edit_portrait.py --source a.png --yaw 20 --expression surprised
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from instaface.editor import EXPRESSION_PRESETS, MODES, InstaFaceEditor  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="portrait whose identity is kept")
    p.add_argument("--target", help="portrait to copy pose / expression / light from (omit to use the parameter options)")
    p.add_argument("--mode", nargs="+", default=["exp"], choices=MODES)
    p.add_argument("--out", default=str(ROOT / "runs"), help="output root; a new dated folder is made inside")
    p.add_argument("--align", action="store_true", help="FFHQ-align both photos first (use for raw photos)")
    p.add_argument("--no-personalize", action="store_true", help="skip the 50-step fine-tune on the source (faster, loses hair/background)")
    p.add_argument("--personalize-steps", type=int, default=50)
    p.add_argument("--steps", type=int, default=20, help="DDIM steps")
    p.add_argument("--guidance", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cond-preprocess", default="paper", choices=["paper", "training"])
    p.add_argument("--no-adjustment", action="store_true", help="do not apply the adjustment modules phi_rig")
    p.add_argument("--adjust-parts", nargs="+", default=["pose", "exp"], choices=["pose", "exp", "light"])
    p.add_argument("--pretrained", default=str(ROOT / "pretrained"))
    g = p.add_argument_group("parameter edits (used when --target is not given)")
    g.add_argument("--yaw", type=float, default=0.0, help="degrees; > 0 turns the face to the image's left")
    g.add_argument("--pitch", type=float, default=0.0, help="degrees; > 0 tilts the head down")
    g.add_argument("--roll", type=float, default=0.0)
    g.add_argument("--jaw-open", type=float, default=0.0, help="degrees")
    g.add_argument("--expression", choices=sorted(EXPRESSION_PRESETS), help="expression preset")
    g.add_argument("--expression-strength", type=float, default=1.0)
    g.add_argument("--light-intensity", type=float, default=1.0)
    g.add_argument("--light-shift", type=float, nargs=2, default=(0.0, 0.0), metavar=("DX", "DY"),
                   help="move the light: DX > 0 from the image's right, DY > 0 from above (try 0.3)")
    a = p.parse_args()

    tag = Path(a.target).stem if a.target else "params"
    run = Path(a.out) / f"{dt.date.today():%Y-%m-%d}_{Path(a.source).stem}_to_{tag}"
    i = 1
    while run.exists():  # never overwrite an earlier run
        i += 1
        run = run.with_name(f"{run.name.split('__')[0]}__{i}")
    run.mkdir(parents=True)

    src, tgt = Path(a.source), (Path(a.target) if a.target else None)
    if a.align:
        from instaface.align import align_face
        tmp = Path(tempfile.mkdtemp())
        align_face(src).save(tmp / "source.png"); src = tmp / "source.png"
        if a.target:
            align_face(tgt).save(tmp / "target.png"); tgt = tmp / "target.png"

    ed = InstaFaceEditor(pretrained_dir=a.pretrained, cond_preprocess=a.cond_preprocess,
                         use_adjustment=not a.no_adjustment, adjust_parts=tuple(a.adjust_parts))
    losses = None
    if not a.no_personalize:
        losses = ed.personalize(src, steps=a.personalize_steps)
    tiles = []
    sampling = dict(num_inference_steps=a.steps, guidance_scale=a.guidance, seed=a.seed)
    jobs = a.mode if a.target else ["params"]
    for mode in jobs:
        if a.target:
            r = ed.edit(src, tgt, mode=mode, **sampling)
        else:
            r = ed.edit_params(src, yaw=a.yaw, pitch=a.pitch, roll=a.roll, jaw_open=a.jaw_open,
                               expression=a.expression, expression_strength=a.expression_strength,
                               light_intensity=a.light_intensity, light_shift=tuple(a.light_shift), **sampling)
        r.image.save(run / f"edit_{mode}.png")
        for k, v in r.conditions.items():
            v.save(run / f"cond_{mode}_{k}.png")
        tiles.append(r.image)
        print(f"saved {run / f'edit_{mode}.png'}")
    r.source.save(run / "source.png"); r.target.save(run / "target.png")
    strip = Image.new("RGB", (256 * (2 + len(tiles)), 256), "white")
    for j, im in enumerate([r.source, r.target] + tiles):
        strip.paste(im.resize((256, 256)), (256 * j, 0))
    strip.save(run / "summary.png")

    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = None
    (run / "run_info.json").write_text(json.dumps({
        "command": " ".join(sys.argv), "args": vars(a), "git_commit": commit,
        "personalize_losses": losses, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }, indent=2))
    print(f"done: {run}")


if __name__ == "__main__":
    main()
