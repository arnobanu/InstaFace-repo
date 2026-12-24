"""Rigging accuracy by DECA re-inference (pose / expression landmark error, lighting error).

    python scripts/evaluate_rigging.py --sources a.png b.png --targets c.png d.png --settings none default
"""
import argparse
import csv
import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from instaface.editor import InstaFaceEditor  # noqa: E402
from instaface.rigging import rigging_errors  # noqa: E402

METRIC = {"pose": "pose_mm", "exp": "exp_mm", "light": "light"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", nargs="+", required=True)
    p.add_argument("--targets", nargs="+", required=True)
    p.add_argument("--modes", nargs="+", default=["pose", "exp", "light"], choices=list(METRIC))
    p.add_argument("--settings", nargs="+", default=["none", "default"],
                   help="phi_rig settings: 'none', 'default' (pose+exp modules), 'full' (pose+exp+light) or a folder of phi_rig weights")
    p.add_argument("--no-personalize", action="store_true")
    p.add_argument("--out", default=str(ROOT / "runs" / "eval" / "rigging"))
    p.add_argument("--save-images", action="store_true")
    a = p.parse_args()

    out = Path(a.out) / f"{dt.datetime.now():%Y-%m-%d_%H%M%S}"
    out.mkdir(parents=True)
    settings = a.settings
    ed = InstaFaceEditor()
    phi = {st: (None if st == "none" else ed._load_adjustment(None if st in ("default", "full") else st)) for st in settings}
    parts = {st: (("pose", "exp", "light") if st == "full" else ("pose", "exp")) for st in settings}
    rows = []
    for src in sorted(a.sources):
        if not a.no_personalize:
            ed.personalize(src, verbose=False)
        for tgt in sorted(a.targets):
            for mode in a.modes:
                for adj in settings:
                    ed.use_adjustment = phi[adj] is not None
                    if phi[adj] is not None:
                        ed.adjust = phi[adj]
                        ed.adjust_parts = parts[adj]
                    r = ed.edit(src, tgt, mode=mode)
                    err = rigging_errors(ed, r.image, r.code_eval)
                    rows.append({"source": Path(src).name, "target": Path(tgt).name, "mode": mode,
                                 "phi_rig": adj, **err})
                    if a.save_images:
                        r.image.save(out / f"{Path(src).stem}__{Path(tgt).stem}__{mode}__{Path(adj).name}.png")
                    print(f"{Path(src).name:16s} {Path(tgt).name:24s} {mode:5s} phi_rig={Path(adj).name}  "
                          f"pose {err['pose_mm']:.2f} mm  exp {err['exp_mm']:.2f} mm  light {err['light']*100:.2f}e-2",
                          flush=True)
    with open(out / "per_edit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    # summary: each column uses the edits of its own mode
    lines = ["| setting | Pose (mm) | Expression (mm) | Light (x1e-2) | n per mode |", "|---|---|---|---|---|"]
    for adj in settings:
        vals = []
        for mode in ("pose", "exp", "light"):
            v = [r[METRIC[mode]] for r in rows if r["mode"] == mode and r["phi_rig"] == adj]
            vals.append((np.mean(v) * (100 if mode == "light" else 1)) if v else float("nan"))
        n = sum(1 for r in rows if r["mode"] == a.modes[0] and r["phi_rig"] == adj)
        name = "InstaFace (no phi_rig)" if adj == "none" else f"InstaFace + phi_rig [{adj}]"
        lines.append(f"| {name} | {vals[0]:.3f} | {vals[1]:.3f} | {vals[2]:.3f} | {n} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
