"""InstaFace editing API: load models, personalize on one photo, edit pose / expression / lighting."""
from __future__ import annotations

import contextlib
import io
import json
import os
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
MODES = ("pose", "exp", "light", "all")

# expression offsets {FLAME coefficient: value}, added to the source expression
LIGHT_UP_SIGN = 1.0  # SH coefficient 2 > 0 lights from above

EXPRESSION_PRESETS = {
    "angry": {9: -10.0},
    "surprised": {4: 10.0},
    "squint": {26: -21.0},
    "smile": {0: 2.0},
}


@dataclass
class EditResult:
    image: Image.Image
    mode: str
    source: Image.Image
    target: Image.Image
    conditions: dict = field(default_factory=dict)  # albedo / normal / rendered
    code_eval: Optional[dict] = None                 # requested FLAME codes


@contextlib.contextmanager
def _quiet(enabled: bool = True):
    """Hide library warnings, load messages and progress bars."""
    if not enabled:
        yield
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            yield


def _to_pil(t: torch.Tensor) -> Image.Image:
    """(1,3,H,W) or (3,H,W) tensor in [0,1] -> PIL."""
    if t.dim() == 4:
        t = t[0]
    arr = (t.detach().float().clamp(0, 1).cpu().permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(arr)


def _as_training_png(t: torch.Tensor) -> torch.Tensor:
    """Clip, round to 8 bit and min-max scale, as in the training data."""
    q = t.clamp(0, 1).mul(255).add(0.5).clamp(0, 255).to(torch.uint8).float()
    out = torch.empty_like(q)
    for i in range(q.shape[0]):
        lo, hi = q[i].min(), q[i].max()
        out[i] = (q[i] - lo) / (hi - lo + 1e-12)
    return out


class InstaFaceEditor:
    """Loads all models once. Use personalize(), then edit() or edit_params()."""

    def __init__(
        self,
        pretrained_dir: Union[str, Path] = REPO_ROOT / "pretrained",
        vae: str = "stabilityai/sd-vae-ft-mse",
        image_encoder: str = "openai/clip-vit-large-patch14",
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
        cond_preprocess: str = "paper",
        use_adjustment: bool = True,
        adjust_parts: tuple = ("pose", "exp"),
        quiet: bool = True,
    ):
        assert cond_preprocess in ("paper", "training"), cond_preprocess
        self.pretrained_dir = Path(pretrained_dir)
        self.device = device
        self.dtype = dtype
        self.cond_preprocess = cond_preprocess
        self.use_adjustment = use_adjustment
        self.adjust_parts = tuple(adjust_parts)
        self.quiet = quiet
        os.environ.setdefault("INSTAFACE_DECA_DIR", str(self.pretrained_dir / "deca"))

        with _quiet(quiet):
            if quiet:
                from diffusers.utils import logging as dlog
                from transformers.utils import logging as tlog
                dlog.set_verbosity_error(); tlog.set_verbosity_error()
            self._load_diffusion(vae, image_encoder)
            self._load_deca()
            self.adjust = self._load_adjustment()
            self.pipe.set_progress_bar_config(disable=quiet)
        self.personalized_for = None

    def _load_diffusion(self, vae_id: str, image_encoder_id: str):
        from diffusers import AutoencoderKL, DDIMScheduler
        from insightface.app import FaceAnalysis
        from transformers import CLIPVisionModelWithProjection

        from instaface.models.diffusion.resampler import Resampler
        from instaface.models.diffusion.unet_2d_condition import UNet2DConditionModel
        from instaface.models.diffusion.unet_3d import UNet3DConditionModel
        from instaface.pipelines.pipeline_instaface import InstaFacePipeline

        ckpt = self.pretrained_dir / "instaface"
        unet_cfg = json.loads((REPO_ROOT / "configs" / "unet_config.json").read_text())

        scheduler = DDIMScheduler(
            num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
            beta_schedule="scaled_linear", steps_offset=1, clip_sample=False,
            rescale_betas_zero_snr=True, timestep_spacing="trailing", prediction_type="v_prediction",
        )
        vae = AutoencoderKL.from_pretrained(vae_id)
        # both networks are fully loaded from the InstaFace checkpoint below
        reference_unet = UNet2DConditionModel.from_config({**unet_cfg, "in_channels": 12})  # 3 maps x 4 channels
        denoising_unet = UNet3DConditionModel.from_config(
            {**unet_cfg, "_class_name": "UNet3DConditionModel", "mid_block_type": "UNetMidBlock3DCrossAttn",
             "down_block_types": ["CrossAttnDownBlock3D"] * 3 + ["DownBlock3D"],
             "up_block_types": ["UpBlock3D"] + ["CrossAttnUpBlock3D"] * 3},
            use_motion_module=False, unet_use_temporal_attention=False)
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(image_encoder_id)
        image_proj_model = Resampler(
            dim=1280, depth=4, dim_head=64, heads=20, num_queries=16,
            embedding_dim=1280, output_dim=reference_unet.config.cross_attention_dim, ff_mult=4,
        )

        for name, module in [("denoising_unet", denoising_unet),
                             ("reference_unet", reference_unet),
                             ("image_proj_model", image_proj_model)]:
            sd = torch.load(ckpt / f"{name}.pth", map_location="cpu", weights_only=True)
            module.load_state_dict(sd, strict=True)

        face_app = FaceAnalysis(name="antelopev2", root=str(self.pretrained_dir / "antelopev2"),
                                providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
        face_app.prepare(ctx_id=0, det_size=(512, 512))

        self.pipe = InstaFacePipeline(
            vae=vae, image_encoder=image_encoder, image_proj_model=image_proj_model,
            reference_unet=reference_unet, denoising_unet=denoising_unet, scheduler=scheduler,
            face_app=face_app, face_app_root=str(self.pretrained_dir / "antelopev2"),
        ).to(self.device, self.dtype)
        for m in (vae, image_encoder, image_proj_model, reference_unet, denoising_unet):
            m.eval().requires_grad_(False)
        self.face_app = face_app

    def _load_deca(self):
        from instaface.models.decalib.datasets.datasets import TestData
        from instaface.models.decalib.deca import DECA
        from instaface.models.decalib.utils.config import cfg as deca_cfg

        cfg = deca_cfg.clone()
        cfg.model.extract_tex = True
        cfg.model.use_tex = True
        cfg.model.tex_type = "FLAME"
        cfg.rasterizer_type = "pytorch3d"
        self.deca = DECA(config=cfg, device=self.device)
        self._testdata = TestData([], iscrop=True, size=256)
        torch.backends.cudnn.benchmark = False

    V1_ADJUSTMENT_FILES = {"pose": "checkpoint_pose_epoch1_batch1647.pth",
                               "exp": "checkpoint_exp_epoch1_batch2958.pth",
                               "light": "checkpoint_light_epoch1_batch3828.pth"}

    def _load_adjustment(self, path: Optional[Union[str, Path]] = None):
        """Load phi_rig weights from a folder (adjustment.json format or the v1 file names)."""
        import json
        from instaface.models.adjustment_modules import DECA_DELTA_EXP, DECA_DELTA_LIGHT, DECA_DELTA_POSE
        d = Path(path) if path is not None else self.pretrained_dir / "adjustment_modules"
        meta = json.loads((d / "adjustment.json").read_text()) if (d / "adjustment.json").exists() else {}
        residual = meta.get("residual", False)
        files = {k: meta.get("files", {}).get(k, v) for k, v in self.V1_ADJUSTMENT_FILES.items()}
        classes = {"pose": DECA_DELTA_POSE, "exp": DECA_DELTA_EXP, "light": DECA_DELTA_LIGHT}
        mods = {}
        for k, cls in classes.items():
            m = cls(residual=residual).to(self.device).eval()
            sd = torch.load(d / files[k], map_location="cpu", weights_only=True)
            m.load_state_dict({kk.replace("module.", ""): v for kk, v in sd.items()})
            mods[k] = m
        self.adjustment_dir = str(d)
        return mods

    def load_adjustment(self, path: Optional[Union[str, Path]] = None):
        """Switch to another set of phi_rig weights (default: pretrained/adjustment_modules)."""
        self.adjust = self._load_adjustment(path)

    @property
    def guidance_network(self):
        """Guidance Network G (reads the fused 3D conditions)."""
        return self.pipe.reference_unet

    @property
    def diffusion_network(self):
        """Diffusion Network M_diff."""
        return self.pipe.denoising_unet

    @property
    def identity_mixer(self):
        """Contextual Identity Mixer (Resampler over CLIP + ArcFace embeddings)."""
        return self.pipe.image_proj_model

    def reset(self):
        """Put the base InstaFace weights back (undo :meth:`personalize`)."""
        ckpt = self.pretrained_dir / "instaface"
        for name in ("denoising_unet", "image_proj_model"):
            sd = torch.load(ckpt / f"{name}.pth", map_location="cpu", weights_only=True)
            getattr(self.pipe, name).load_state_dict(sd, strict=False)
        self.personalized_for = None

    def personalize(
        self,
        source: Union[str, Path],
        steps: int = 50,
        learning_rate: float = 1e-5,
        batch_size: int = 8,
        seed: int = 12580,
        low_memory: Optional[bool] = None,
        verbose: bool = True,
    ) -> list:
        """Fine-tune the Diffusion Network and Identity Mixer on one photo (50 steps). Returns the losses."""
        import random

        import torch.nn.functional as F
        from diffusers import DDIMScheduler
        from diffusers.image_processor import VaeImageProcessor
        from transformers import CLIPImageProcessor

        from instaface.models.diffusion.instaface_model import InstaFaceModel
        from instaface.models.diffusion.mutual_self_attention import ReferenceAttentionControl

        if getattr(self, "personalized_for", None) is not None:
            self.reset()
        dev, pipe = self.device, self.pipe
        torch.manual_seed(seed); np.random.seed(seed % 2**32); random.seed(seed)

        # training example from the source photo (as in prepare_data.py)
        with torch.no_grad(), _quiet(self.quiet):
            item = self._load_item(source)
            code = self.deca.encode(item["image"].unsqueeze(0).to(dev))
            tform = torch.inverse(item["tform"].unsqueeze(0)).transpose(1, 2).to(dev)
            original_image = item["original_image"].unsqueeze(0).to(dev)
            opdict, _ = self.deca.decode(code, render_orig=True, original_image=original_image, tform=tform)
            maps = [_as_training_png(opdict[k].detach()) for k in ("albedo_images", "normal_images", "rendered_images")]
            image_256 = _to_pil(original_image)

            face_emb, no_face = pipe.process_image(image_256, pipe.app, pipe.h, pipe.w)
            if no_face:
                raise ValueError("InsightFace found no face in the source image.")
            clip_px = CLIPImageProcessor()(images=image_256, return_tensors="pt").pixel_values
            vae_px = VaeImageProcessor(vae_scale_factor=8, do_convert_rgb=True).preprocess(image_256, height=256, width=256)

            vae, enc = pipe.vae, pipe.image_encoder
            rep = lambda t: t.repeat(batch_size, *([1] * (t.dim() - 1)))
            guidance = torch.cat([vae.encode(rep(m).to(dev, vae.dtype)).latent_dist.sample() * 0.18215 for m in maps], dim=1)
            ref_latents = (vae.encode(rep(vae_px).to(dev, vae.dtype)).latent_dist.sample() * 0.18215).unsqueeze(2)
            clip_emb = enc(rep(clip_px).to(dev, enc.dtype)).image_embeds.unsqueeze(1)          # (B,1,768)
            face = torch.as_tensor(face_emb, device=dev, dtype=clip_emb.dtype)[None, None].repeat(batch_size, 1, 1)  # (B,1,512)
            prompt = torch.cat([clip_emb, face], dim=2)                                        # (B,1,1280)

        # Guidance Network frozen
        sched = DDIMScheduler(
            num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
            steps_offset=1, clip_sample=False, rescale_betas_zero_snr=True,
            timestep_spacing="trailing", prediction_type="v_prediction",
        )
        alphas = sched.alphas_cumprod.to(dev)
        writer = ReferenceAttentionControl(pipe.reference_unet, do_classifier_free_guidance=False, mode="write", fusion_blocks="full")
        reader = ReferenceAttentionControl(pipe.denoising_unet, do_classifier_free_guidance=False, mode="read", fusion_blocks="full")
        net = InstaFaceModel(pipe.reference_unet, pipe.denoising_unet, pipe.image_proj_model, writer, reader)
        pipe.reference_unet.requires_grad_(False)
        pipe.denoising_unet.requires_grad_(True).train()
        pipe.image_proj_model.requires_grad_(True).train()
        if low_memory is None:  # GPUs under 30 GB
            low_memory = torch.cuda.get_device_properties(0).total_memory < 30e9
        if low_memory:  # frozen parts on CPU / in fp16 while training
            pipe.vae.to("cpu"); pipe.image_encoder.to("cpu"); pipe.reference_unet.to(torch.float16)
            torch.cuda.empty_cache()
            pipe.denoising_unet.enable_gradient_checkpointing()
        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=learning_rate, betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8,
                                foreach=not low_memory)
        scaler = torch.amp.GradScaler("cuda")
        losses = []
        for step in range(steps):
            noise = torch.randn_like(ref_latents)
            noise += 0.05 * torch.randn((noise.shape[0], noise.shape[1], 1, 1, 1), device=dev)
            t = torch.randint(0, 1000, (batch_size,), device=dev).long()
            noisy = sched.add_noise(ref_latents, noise, t)
            target = sched.get_velocity(ref_latents, noise, t)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = net(noisy, t, prompt, {"albedo": guidance[:, :4], "normal": guidance[:, 4:8],
                                              "rendered": guidance[:, 8:]}, False)
            snr = alphas[t] / (1 - alphas[t]) + 1  # v-prediction
            w = torch.minimum(snr, torch.full_like(snr, 5.0)) / snr
            loss = (F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=[1, 2, 3, 4]) * w).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            reader.clear(); writer.clear()
            losses.append(loss.item())
            if verbose and (step % 10 == 0 or step == steps - 1):
                print(f"  personalize step {step + 1}/{steps}  loss {loss.item():.4f}", flush=True)

        del opt, scaler, net, writer, reader
        for m in (pipe.denoising_unet, pipe.image_proj_model):
            m.requires_grad_(False).eval()
        if low_memory:
            pipe.denoising_unet.disable_gradient_checkpointing()
            pipe.vae.to(dev); pipe.image_encoder.to(dev)
            sd = torch.load(self.pretrained_dir / "instaface" / "reference_unet.pth", map_location="cpu", weights_only=True)
            pipe.reference_unet.to(self.dtype).load_state_dict(sd, strict=False)
        torch.cuda.empty_cache()
        self.personalized_for = str(source)
        return losses

    def _load_item(self, path: Union[str, Path]) -> dict:
        self._testdata.imagepath_list = [str(path)]
        item = self._testdata[0]
        # face_alignment turns cudnn.benchmark on, which wastes GPU memory
        torch.backends.cudnn.benchmark = False
        return item

    @torch.no_grad()
    def make_conditions(self, source: Union[str, Path], target: Optional[Union[str, Path]] = None,
                        mode: Optional[str] = None, modify: Optional[Callable[[dict], None]] = None) -> dict:
        """Run DECA, set the FLAME codes (copied from target and/or modify(code)) and render the maps."""
        if target is not None:
            assert mode in MODES, f"mode must be one of {MODES}"
        with _quiet(self.quiet):
            return self._make_conditions(source, target, mode, modify)

    def _make_conditions(self, source, target, mode, modify=None):
        dev = self.device
        src = self._load_item(source)
        tgt = self._load_item(target) if target is not None else None

        code1 = self.deca.encode(src["image"].unsqueeze(0).to(dev))
        ffhq_center = self.deca.decode(code1, return_ffhq_center=True)
        tform = torch.inverse(src["tform"].unsqueeze(0)).transpose(1, 2).to(dev)
        original_image = src["original_image"].unsqueeze(0).to(dev)
        code1["tform"] = tform

        # C_eval
        code = {k: v.clone() for k, v in code1.items()}
        if tgt is not None:
            code2 = self.deca.encode(tgt["image"].unsqueeze(0).to(dev))
            if mode in ("pose", "all"):
                code["pose"][:, :3] = code2["pose"][:, :3]
            if mode in ("light", "all"):
                code["light"] = code2["light"]
            if mode in ("exp", "all"):
                code["exp"] = code2["exp"]
                code["pose"][:, 3:] = code2["pose"][:, 3:]
        if modify is not None:
            modify(code)
        code_eval = {k: v.clone() for k, v in code.items()}
        # phi_rig
        if self.use_adjustment:
            code = self.apply_rig_adjustment(code)

        opdict, _ = self.deca.decode(
            code, render_orig=True, original_image=original_image, tform=code["tform"],
            align_ffhq=True, ffhq_center=ffhq_center,
        )
        maps = {k: opdict[f"{k}_images"].detach() for k in ("albedo", "normal")}
        maps["rendered"] = opdict["rendered_images"].detach()
        if self.cond_preprocess == "training":
            maps = {k: _as_training_png(v) for k, v in maps.items()}

        return {
            **maps,
            "pil_image": src["pil_image"].convert("RGB"),
            "target_pil": tgt["pil_image"].convert("RGB") if tgt is not None else None,
            "source_256": original_image,
            "mode": mode if tgt is not None else "params",
            "code_eval": code_eval,
            "code_render": code,
        }

    @torch.no_grad()
    def apply_rig_adjustment(self, code: dict) -> dict:
        """phi_rig: map pose, jaw+expression and/or lighting through the adjustment MLPs."""
        a, parts = self.adjust, self.adjust_parts
        code = {k: v.clone() for k, v in code.items()}
        if "pose" in parts:
            code["pose"][:, :3] = a["pose"](code["pose"][:, :3])
        if "exp" in parts:
            code["pose"][:, 3:], code["exp"] = a["exp"](code["pose"][:, 3:], code["exp"])
        if "light" in parts:
            code["light"] = a["light"](code["light"])
        return code

    @torch.no_grad()
    def edit(
        self,
        source: Union[str, Path],
        target: Optional[Union[str, Path]] = None,
        mode: str = "exp",
        num_inference_steps: int = 20,
        guidance_scale: float = 2.0,
        seed: int = 42,
        size: int = 256,
        modify: Optional[Callable[[dict], None]] = None,
    ) -> EditResult:
        """Edit source: copy `mode` from target, or change the codes with modify(code)."""
        batch = self.make_conditions(source, target, mode if target is not None else None, modify)
        generator = torch.Generator("cpu").manual_seed(seed)
        with _quiet(self.quiet):
            out = self.pipe(
                {k: (v.to(self.dtype) if torch.is_tensor(v) else v) for k, v in batch.items()},
                size, size, num_inference_steps, guidance_scale, generator=generator,
            ).images
        img = _to_pil(out[0, :, 0])
        conds = {k: _to_pil(batch[k]) for k in ("albedo", "normal", "rendered")}
        tgt_img = batch["target_pil"].resize((size, size)) if batch["target_pil"] is not None else conds["rendered"]
        return EditResult(image=img, mode=batch["mode"], source=_to_pil(batch["source_256"]),
                          target=tgt_img, conditions=conds, code_eval=batch["code_eval"])

    def edit_params(
        self,
        source: Union[str, Path],
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        jaw_open: float = 0.0,
        expression: Optional[Union[str, dict]] = None,
        expression_strength: float = 1.0,
        light_intensity: float = 1.0,
        light_shift: tuple = (0.0, 0.0),
        **edit_kwargs,
    ) -> EditResult:
        """Edit by FLAME parameters, no target photo needed.
        yaw/pitch/roll/jaw_open in degrees (yaw > 0: face turns to image left, pitch > 0: down),
        expression: preset name or {index: value}, light_shift=(dx, dy): dx > 0 from image right, dy > 0 from above.
        """
        modify = self.param_modifier(yaw=yaw, pitch=pitch, roll=roll, jaw_open=jaw_open, expression=expression,
                                     expression_strength=expression_strength, light_intensity=light_intensity,
                                     light_shift=light_shift)
        return self.edit(source, None, modify=modify, **edit_kwargs)

    @staticmethod
    def param_modifier(yaw=0.0, pitch=0.0, roll=0.0, jaw_open=0.0, expression=None, expression_strength=1.0,
                       light_intensity=1.0, light_shift=(0.0, 0.0)) -> Callable[[dict], None]:
        """Return a function that applies the :meth:`edit_params` changes to a DECA code dict."""
        if isinstance(expression, str):
            expression = EXPRESSION_PRESETS[expression]

        def modify(code):
            from pytorch3d.transforms import axis_angle_to_matrix, euler_angles_to_matrix, matrix_to_axis_angle
            if yaw or pitch or roll:
                ang = torch.deg2rad(torch.tensor([[pitch, yaw, roll]], device=code["pose"].device))
                R = euler_angles_to_matrix(ang, "XYZ") @ axis_angle_to_matrix(code["pose"][:, :3])
                code["pose"][:, :3] = matrix_to_axis_angle(R)
            if jaw_open:
                code["pose"][:, 3] = code["pose"][:, 3] + float(np.deg2rad(jaw_open))
            if expression:
                for idx, val in expression.items():
                    code["exp"][:, int(idx)] = code["exp"][:, int(idx)] + expression_strength * float(val)
            if light_intensity != 1.0:
                code["light"] = code["light"] * light_intensity
            dx, dy = light_shift
            if dx or dy:
                # SH basis [1, Nx, Ny, Nz, ...]
                dc = code["light"][:, 0:1, :]
                code["light"][:, 1:2, :] = code["light"][:, 1:2, :] + dx * dc
                code["light"][:, 2:3, :] = code["light"][:, 2:3, :] + LIGHT_UP_SIGN * dy * dc

        return modify

