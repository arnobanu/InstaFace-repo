"""Stage 2: train the adjustment modules phi_rig with the 3D-MRD loss.

    python scripts/train_adjustment.py --references refs/*.jpg --targets targets/*.jpg --out runs/stage2/<name>
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from instaface.editor import InstaFaceEditor  # noqa: E402
from instaface.models.adjustment_modules import DECA_DELTA_EXP, DECA_DELTA_LIGHT, DECA_DELTA_POSE  # noqa: E402
from instaface.rigging import (expression_landmark_error, face_normals, light_render_error,  # noqa: E402
                               pose_landmark_error, reinfer)


def build_pool(ed, references, targets, modes, personalize_steps):
    keys = ("shape", "exp", "pose", "light")
    pool = {f"{w}_{k}": [] for w in ("raw", "eval") for k in keys}
    pool["normals"], pool["mask"] = [], []
    n = 0
    for ref in references:
        ed.personalize(ref, steps=personalize_steps, verbose=False)
        for tgt in targets:
            for mode in modes:
                r = ed.edit(ref, tgt, mode=mode)
                raw = reinfer(ed, r.image)
                with torch.no_grad():
                    normals, mask = face_normals(ed.deca, r.code_eval)
                for k in keys:
                    pool[f"raw_{k}"].append(raw[k].detach().cpu())
                    pool[f"eval_{k}"].append(r.code_eval[k].detach().cpu())
                pool["normals"].append(normals.half().cpu()); pool["mask"].append(mask.half().cpu())
                n += 1
        print(f"  pool: {n} samples after reference {Path(ref).name}", flush=True)
    return {k: torch.cat(v) for k, v in pool.items()}


def losses(deca, mods, b, alpha):
    pose = mods["pose"](b["raw_pose"][:, :3])
    jaw, exp = mods["exp"](b["raw_pose"][:, 3:], b["raw_exp"])
    light = mods["light"](b["raw_light"])
    l_pose = pose_landmark_error(deca, b["eval_shape"], b["eval_exp"], pose, b["eval_pose"]).mean()
    l_exp = expression_landmark_error(deca, b["eval_shape"], exp, jaw, b["eval_exp"], b["eval_pose"][:, 3:]).mean()
    l_light = alpha * light_render_error(deca, b["normals"].float(), b["mask"].float(), light, b["eval_light"]).mean()
    return {"pose": l_pose, "exp": l_exp, "light": l_light}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--references", nargs="+", required=True, help="inference-style reference portraits")
    p.add_argument("--targets", nargs="+", required=True, help="portraits that provide the evaluation conditions C_eval")
    p.add_argument("--modes", nargs="+", default=["pose", "exp", "light"])
    p.add_argument("--personalize-steps", type=int, default=50)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--alpha", type=float, default=100.0, help="weight of the lighting render loss")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pool", help="reuse a saved pool.pt instead of generating")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)  # never overwrite a run
    torch.manual_seed(a.seed)
    ed = InstaFaceEditor(use_adjustment=False)
    dev = ed.device

    if a.pool:
        pool = torch.load(a.pool, weights_only=True)
    else:
        pool = build_pool(ed, sorted(a.references), sorted(a.targets), a.modes, a.personalize_steps)
        torch.save(pool, out / "pool.pt")
    N = pool["raw_pose"].shape[0]
    perm = torch.randperm(N)
    n_val = max(1, int(N * a.val_fraction))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    take = lambda idx: {k: v[idx].to(dev) for k, v in pool.items()}
    val = take(val_idx)

    mods = {"pose": DECA_DELTA_POSE(residual=True), "exp": DECA_DELTA_EXP(residual=True),
            "light": DECA_DELTA_LIGHT(residual=True)}
    mods = {k: m.to(dev) for k, m in mods.items()}
    opts = {k: torch.optim.Adam(m.parameters(), lr=a.lr) for k, m in mods.items()}

    def evaluate():
        for m in mods.values():
            m.eval()
        with torch.no_grad():
            l = losses(ed.deca, mods, val, a.alpha)
        return {k: v.item() for k, v in l.items()}

    log = {"identity_val": evaluate(), "epochs": []}  # residual MLPs start as phi = identity
    print(f"pool {N} samples ({len(tr_idx)} train / {n_val} val); val loss with phi = identity: {log['identity_val']}")
    best = {k: float("inf") for k in mods}
    for epoch in range(a.epochs):
        for m in mods.values():
            m.train()
        order = tr_idx[torch.randperm(len(tr_idx))]
        for i in range(0, len(order), a.batch_size):
            idx = order[i:i + a.batch_size]
            if len(idx) < 2:  # BatchNorm needs at least 2 samples
                continue
            l = losses(ed.deca, mods, take(idx), a.alpha)
            for k in mods:
                opts[k].zero_grad()
            sum(l.values()).backward()  # the three losses use separate modules
            for k in mods:
                opts[k].step()
        v = evaluate()
        log["epochs"].append(v)
        for k in mods:  # keep the best epoch per module (validation loss)
            if v[k] < best[k]:
                best[k] = v[k]
                torch.save(mods[k].state_dict(), out / f"{k}.pth")
        if epoch % 25 == 0 or epoch == a.epochs - 1:
            print(f"  epoch {epoch:4d}  val pose {v['pose']:.3f} mm  exp {v['exp']:.3f} mm  light {v['light']:.4f}", flush=True)

    meta = {"residual": True, "files": {k: f"{k}.pth" for k in mods}, "alpha": a.alpha,
            "references": [Path(r).name for r in a.references], "n_targets": len(a.targets), "modes": a.modes,
            "pool_size": N, "best_val": best, "identity_val": log["identity_val"],
            "created": f"{dt.datetime.now():%Y-%m-%d %H:%M}", "command": " ".join(sys.argv)}
    (out / "adjustment.json").write_text(json.dumps(meta, indent=2))
    (out / "train_log.json").write_text(json.dumps(log))
    print(f"best val: {best}\nsaved {out}  (use: InstaFaceEditor(...).load_adjustment('{out}'))")


if __name__ == "__main__":
    main()
