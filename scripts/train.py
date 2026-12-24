"""Stage 1: train the Guidance Network, Diffusion Network and Contextual Identity Mixer.

    accelerate launch --num_processes 2 scripts/train.py --config configs/train.yaml
"""
import argparse
import logging
import math
import os
import os.path as osp
import random
import sys
import warnings
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
import diffusers
import mlflow
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs
from diffusers import AutoencoderKL, DDIMScheduler
from diffusers.optimization import get_scheduler
from diffusers.utils import check_min_version
from diffusers.utils.import_utils import is_xformers_available
from omegaconf import OmegaConf
from PIL import Image
from tqdm.auto import tqdm
from transformers import CLIPVisionModelWithProjection

from instaface.models.diffusion.resampler import Resampler
from instaface.models.diffusion.mutual_self_attention import ReferenceAttentionControl
from instaface.models.diffusion.unet_2d_condition import UNet2DConditionModel
from instaface.models.diffusion.unet_3d import UNet3DConditionModel
from instaface.pipelines.pipeline_instaface import InstaFacePipeline
from instaface.models.diffusion.instaface_model import InstaFaceModel
from instaface.dataset import load_data

from instaface.models.decalib.deca import DECA
from instaface.models.decalib.utils.config import cfg as deca_cfg
from instaface.models.decalib.datasets import datasets as deca_dataset
import pickle
import shutil
import itertools
from torchvision.utils import save_image

warnings.filterwarnings("ignore")

check_min_version("0.10.0.dev0")

logger = get_logger(__name__, log_level="INFO")


def seed_everything(seed):
    import random

    import numpy as np

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed % (2**32))
    random.seed(seed)

def delete_additional_ckpt(base_path, num_keep):
    dirs = []
    for d in sorted(os.listdir(base_path)):
        if d.startswith("checkpoint-"):
            dirs.append(d)
    num_tot = len(dirs)
    if num_tot <= num_keep:
        return
    del_dirs = sorted(dirs, key=lambda x: int(x.split("-")[-1]))[: num_tot - num_keep]
    for d in del_dirs:
        path_to_dir = osp.join(base_path, d)
        if osp.exists(path_to_dir):
            shutil.rmtree(path_to_dir)


def save_run_info(cfg, save_dir):
    """Save config, command line, git commit and conda env next to the run."""
    import json
    import subprocess
    OmegaConf.save(cfg, os.path.join(save_dir, "config.yaml"))
    info = {"command": " ".join(sys.argv), "seed": cfg.seed, "data_dir": cfg.data.data_dir}
    try:
        info["git_commit"] = subprocess.check_output(["git", "-C", REPO_ROOT, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        info["git_commit"] = None
    with open(os.path.join(save_dir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    try:
        env = subprocess.check_output(["conda", "env", "export"], text=True)
        with open(os.path.join(save_dir, "conda_env.yml"), "w") as f:
            f.write(env)
    except Exception:
        pass


def compute_snr(noise_scheduler, timesteps):
    """Computes SNR as per"""
    alphas_cumprod = noise_scheduler.alphas_cumprod
    sqrt_alphas_cumprod = alphas_cumprod**0.5
    sqrt_one_minus_alphas_cumprod = (1.0 - alphas_cumprod) ** 0.5

    # from TiankaiHang/Min-SNR-Diffusion-Training
    sqrt_alphas_cumprod = sqrt_alphas_cumprod.to(device=timesteps.device)[
        timesteps
    ].float()
    while len(sqrt_alphas_cumprod.shape) < len(timesteps.shape):
        sqrt_alphas_cumprod = sqrt_alphas_cumprod[..., None]
    alpha = sqrt_alphas_cumprod.expand(timesteps.shape)

    sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod.to(
        device=timesteps.device
    )[timesteps].float()
    while len(sqrt_one_minus_alphas_cumprod.shape) < len(timesteps.shape):
        sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod[..., None]
    sigma = sqrt_one_minus_alphas_cumprod.expand(timesteps.shape)

    snr = (alpha / sigma) ** 2
    return snr




def create_inter_data(dataset, modes, meanshape_path=""):

    # Build DECA
    deca_cfg.model.use_tex = True
    deca_cfg.model.tex_type = "FLAME"
    deca_cfg.rasterizer_type = "pytorch3d"
    deca = DECA(config=deca_cfg)

    meanshape = None
    if os.path.exists(meanshape_path):
        print("use meanshape: ", meanshape_path)
        with open(meanshape_path, "rb") as f:
            meanshape = pickle.load(f)
    else:
        print("not use meanshape")

    img2 = dataset[-1]["image"].unsqueeze(0).to("cuda")
    with torch.no_grad():
        code2 = deca.encode(img2)
    image2 = dataset[-1]["original_image"].unsqueeze(0).to("cuda")

    for i in range(len(dataset) - 1):

        img1 = dataset[i]["image"].unsqueeze(0).to("cuda")

        with torch.no_grad():
            code1 = deca.encode(img1)

        # To align the face when the pose is changing
        ffhq_center = None
        with torch.no_grad():
            ffhq_center = deca.decode(code1, return_ffhq_center=True)

        tform = dataset[i]["tform"].unsqueeze(0)
        tform = torch.inverse(tform).transpose(1, 2).to("cuda")
        original_image = dataset[i]["original_image"].unsqueeze(0).to("cuda")

        code1["tform"] = tform
        if meanshape is not None:
            code1["shape"] = meanshape

        for mode in modes:

            code = {}
            for k in code1:
                code[k] = code1[k].clone()

            origin_rendered = None

            if mode == "pose":
                code["pose"][:, :3] = code2["pose"][:, :3]
            elif mode == "light":
                code["light"] = code2["light"]
            elif mode == "exp":
                code["exp"] = code2["exp"]
                code["pose"][:, 3:] = code2["pose"][:, 3:]
            elif mode == "latent":
                pass

            with torch.no_grad():
                opdict, _ = deca.decode(
                    code,
                    render_orig=True,
                    original_image=original_image,
                    tform=code["tform"],
                    align_ffhq=True,
                    ffhq_center=ffhq_center,
                )

            origin_rendered = opdict["rendered_images"].detach()

            batch = {}
            batch["image"] = original_image * 2 - 1
            batch["image2"] = image2 * 2 - 1
            batch["rendered"] = opdict["rendered_images"].detach()
            batch["normal"] = opdict["normal_images"].detach()
            batch["albedo"] = opdict["albedo_images"].detach()
            batch["mode"] = mode
            batch["origin_rendered"] = origin_rendered
            batch["pil_image"] = dataset[0]["pil_image"]
            batch['mode'] = mode
            yield batch


def log_validation(
    vae,
    image_enc,
    net,
    scheduler,
    accelerator,
    width,
    height,
    global_step,
    config = None,
):
    logger.info("Running validation... ")

    ori_net = accelerator.unwrap_model(net)
    reference_unet = ori_net.reference_unet
    denoising_unet = ori_net.denoising_unet
    image_proj_model = ori_net.image_proj_model

    generator = torch.manual_seed(42)
    vae = vae.to(dtype=torch.float32)
    image_enc = image_enc.to(dtype=torch.float32)

    pipe = InstaFacePipeline(
        vae=vae,
        image_encoder=image_enc,
        image_proj_model=image_proj_model,
        reference_unet=reference_unet,
        denoising_unet=denoising_unet,
        scheduler=scheduler,
        face_app_root=config.face_app_root,
    )
    pipe = pipe.to(accelerator.device)

    imagepath_list = [config.val.source_image, config.val.target_image]


    if not os.path.exists(imagepath_list[0]) or not os.path.exists(imagepath_list[1]):
        print("source file or target file doesn't exists.")
        return


    dataset = deca_dataset.TestData(imagepath_list, iscrop=True, size=256)

    modes = ["pose", "exp", "light"]

    meanshape = config.val.get("meanshape", "")

    data = create_inter_data(dataset, modes, meanshape)


    k=0
    sample_dicts = []
    for batch in data:
        image = pipe(
            batch,
            width,
            height,
            20,
            3.5,
            generator=generator,
            config=config,
            global_step=global_step
        ).images


        image = image[0, :, 0].permute(1, 2, 0).cpu().numpy()  # (3, 512, 512)
        res_image_pil = Image.fromarray((image * 255).astype(np.uint8))

        val_dir = os.path.join(config.output_dir, config.exp_name, "validation")
        os.makedirs(val_dir, exist_ok=True)
        out_file = Path(val_dir) / f"{global_step:06d}-{modes[k]}.jpg"
        res_image_pil.save(out_file)
        sample_dicts.append(
            {"name": modes[k],
             "img": res_image_pil}
        )
        k+=1

    vae = vae.to(dtype=torch.float16)
    image_enc = image_enc.to(dtype=torch.float16)

    del pipe
    torch.cuda.empty_cache()

    return sample_dicts


def main(cfg):
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.solver.gradient_accumulation_steps,
        mixed_precision=cfg.solver.mixed_precision,
        log_with="mlflow",
        project_dir=os.path.join(cfg.output_dir, "mlruns"),
        kwargs_handlers=[kwargs],
    )

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    if cfg.seed is not None:
        seed_everything(cfg.seed)

    exp_name = cfg.exp_name
    save_dir = f"{cfg.output_dir}/{exp_name}"
    if accelerator.is_main_process:
        if os.path.exists(save_dir) and not cfg.resume_from_checkpoint and not cfg.ckpt_dir:
            raise FileExistsError(f"{save_dir} exists: every run needs a new output_dir/exp_name")
        os.makedirs(save_dir, exist_ok=True)
        save_run_info(cfg, save_dir)

    if cfg.weight_dtype == "fp16":
        weight_dtype = torch.float16
    elif cfg.weight_dtype == "fp32":
        weight_dtype = torch.float32
    else:
        raise ValueError(
            f"Do not support weight dtype: {cfg.weight_dtype} during training"
        )

    sched_kwargs = OmegaConf.to_container(cfg.noise_scheduler_kwargs)
    if cfg.enable_zero_snr:
        sched_kwargs.update(
            rescale_betas_zero_snr=True,
            timestep_spacing="trailing",
            prediction_type="v_prediction",
        )
    val_noise_scheduler = DDIMScheduler(**sched_kwargs)
    sched_kwargs.update({"beta_schedule": "scaled_linear"})
    train_noise_scheduler = DDIMScheduler(**sched_kwargs)
    vae = AutoencoderKL.from_pretrained(cfg.vae_model_path).to(
        "cuda", dtype=weight_dtype
    )

    reference_unet = UNet2DConditionModel.from_pretrained(
        cfg.base_model_path,
        subfolder="unet",
        in_channels=12,
        low_cpu_mem_usage=False,
        ignore_mismatched_sizes=True
    ).to(device="cuda")
    
    denoising_unet = UNet3DConditionModel.from_pretrained_2d(
        cfg.base_model_path,
        "",
        subfolder="unet",
        unet_additional_kwargs={
            "use_motion_module": False,
            "unet_use_temporal_attention": False,
        },
    ).to(device="cuda")

    image_enc = CLIPVisionModelWithProjection.from_pretrained(
        cfg.image_encoder_path,
    ).to(dtype=weight_dtype, device="cuda")

    image_proj_model = Resampler(
            dim=1280,
            depth=4,
            dim_head=64,
            heads=20,
            num_queries=16,
            embedding_dim=1280,
            output_dim=reference_unet.config.cross_attention_dim,
            ff_mult=4,
        ).to(device="cuda")
    

    # Freeze
    vae.requires_grad_(False)
    image_proj_model.requires_grad_(True)
    image_enc.requires_grad_(False)

    denoising_unet.requires_grad_(True)
    # up_blocks.3 of the Guidance Network is unused, keep it frozen
    for name, param in reference_unet.named_parameters():
        if "up_blocks.3" in name:
            param.requires_grad_(False)
        else:
            param.requires_grad_(True)


    reference_control_writer = ReferenceAttentionControl(
        reference_unet,
        do_classifier_free_guidance=False,
        mode="write",
        fusion_blocks="full",
    )
    reference_control_reader = ReferenceAttentionControl(
        denoising_unet,
        do_classifier_free_guidance=False,
        mode="read",
        fusion_blocks="full",
    )

    net = InstaFaceModel(
        reference_unet,
        denoising_unet,
        image_proj_model,
        reference_control_writer,
        reference_control_reader,
    )

    if cfg.solver.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            reference_unet.enable_xformers_memory_efficient_attention()
            denoising_unet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError(
                "xformers is not available. Make sure it is installed correctly"
            )

    if cfg.solver.gradient_checkpointing:
        reference_unet.enable_gradient_checkpointing()
        denoising_unet.enable_gradient_checkpointing()

    if cfg.solver.scale_lr:
        learning_rate = (
            cfg.solver.learning_rate
            * cfg.solver.gradient_accumulation_steps
            * cfg.data.train_bs
            * accelerator.num_processes
        )
    else:
        learning_rate = cfg.solver.learning_rate

    # Initialize the optimizer
    if cfg.solver.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "Please install bitsandbytes to use 8-bit Adam. You can do so by running `pip install bitsandbytes`"
            )

        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    trainable_params = list(filter(lambda p: p.requires_grad, net.parameters()))
    optimizer = optimizer_cls(
        trainable_params,
        lr=learning_rate,
        betas=(cfg.solver.adam_beta1, cfg.solver.adam_beta2),
        weight_decay=cfg.solver.adam_weight_decay,
        eps=cfg.solver.adam_epsilon,
    )

    # Scheduler
    lr_scheduler = get_scheduler(
        cfg.solver.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=cfg.solver.lr_warmup_steps
        * cfg.solver.gradient_accumulation_steps,
        num_training_steps=cfg.solver.max_train_steps
        * cfg.solver.gradient_accumulation_steps,
    )

    cfg.vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
    cfg.vae_do_convert_rgb = True
    train_dataloader = load_data(
                    data_dir=cfg.data.data_dir,
                    batch_size=cfg.data.train_bs,
                    config=cfg,
                    num_workers=cfg.num_workers,)
    

    # Prepare everything with our `accelerator`.
    (
        net,
        optimizer,
        train_dataloader,
        lr_scheduler,
    ) = accelerator.prepare(
        net,
        optimizer,
        train_dataloader,
        lr_scheduler,
    )

    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / cfg.solver.gradient_accumulation_steps
    )
    num_train_epochs = math.ceil(
        cfg.solver.max_train_steps / num_update_steps_per_epoch
    )

    if accelerator.is_main_process:
        run_time = datetime.now().strftime("%Y%m%d-%H%M")
        accelerator.init_trackers(
            cfg.exp_name,
            init_kwargs={"mlflow": {"run_name": run_time}},
        )
        mlflow.log_dict(OmegaConf.to_container(cfg), "config.yaml")

    total_batch_size = (
        cfg.data.train_bs
        * accelerator.num_processes
        * cfg.solver.gradient_accumulation_steps
    )

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataloader.dataset)}")
    logger.info(f"  Num Epochs = {num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {cfg.data.train_bs}")
    logger.info(
        f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}"
    )
    logger.info(
        f"  Gradient Accumulation steps = {cfg.solver.gradient_accumulation_steps}"
    )
    logger.info(f"  Total optimization steps = {cfg.solver.max_train_steps}")
    global_step = 0
    first_epoch = 0

    # resume
    ckpt_dir = cfg.ckpt_dir
    if os.path.exists(ckpt_dir):
        
        try:
            denoising_unet.load_state_dict(
                torch.load(
                    osp.join(ckpt_dir, f"denoising_unet.pth"),
                    map_location="cpu",
                ),
                strict=False,
            )
            reference_unet.load_state_dict(
                torch.load(
                    osp.join(ckpt_dir, f"reference_unet.pth"),
                    map_location="cpu",
                ),
                strict=False,
            )

            image_proj_model.load_state_dict(
                torch.load(
                    osp.join(ckpt_dir, f"image_proj_model.pth"),
                    map_location="cpu",
                ),
                strict=False,
            )

            accelerator.print(f"Resuming from checkpoint {ckpt_dir}")


        except FileNotFoundError:
            print("The saved model is unwrapped!")
            accelerator.load_state(ckpt_dir)
            accelerator.print(f"Resuming from checkpoint {ckpt_dir}")

            global_step = int(ckpt_dir.split("-")[1])

            first_epoch = global_step // num_update_steps_per_epoch
            resume_step = global_step % num_update_steps_per_epoch

    progress_bar = tqdm(
        range(global_step, cfg.solver.max_train_steps),
        disable=not accelerator.is_local_main_process,
    )
    progress_bar.set_description("Steps")

    for epoch in range(first_epoch, num_train_epochs):
        train_loss = 0.0
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(net):
                # 3D Fusion Controller
                albedo_values = batch['albedo_images'].to(weight_dtype)
                normal_values = batch['normal_images'].to(weight_dtype)
                rendered_values = batch['rendered_images'].to(weight_dtype)
                with torch.no_grad():
                    albedo_latents = vae.encode(albedo_values).latent_dist.sample()
                    albedo_latents = albedo_latents * 0.18215

                    normal_latents = vae.encode(normal_values).latent_dist.sample()
                    normal_latents = normal_latents * 0.18215

                    rendered_latents = vae.encode(rendered_values).latent_dist.sample()
                    rendered_latents = rendered_latents * 0.18215

                multi_guidance_group = {}
                multi_guidance_group['albedo'] = albedo_latents
                multi_guidance_group['normal'] = normal_latents
                multi_guidance_group['rendered'] = rendered_latents

                uncond_fwd = random.random() < cfg.uncond_ratio
                clip_image_list = []
                face_emb_list = []
                ref_image_list = []
                for batch_idx, (ref_img, face_emb, clip_img) in enumerate(
                    zip(
                        batch["vae_images"],
                        batch["face_embeds"],
                        batch["clip_images"]
                    )
                ):
                    if uncond_fwd:
                        clip_image_list.append(torch.zeros_like(clip_img))
                        face_emb_list.append(torch.zeros_like(face_emb))
                    else:
                        clip_image_list.append(clip_img)
                        face_emb_list.append(face_emb)
                    
                    ref_image_list.append(ref_img)

                with torch.no_grad():
                    ref_img = torch.stack(ref_image_list, dim=0).to(
                        dtype=vae.dtype, device=vae.device
                    )
                    ref_image_latents = vae.encode(
                        ref_img
                    ).latent_dist.sample()  # (bs, d, 64, 64)
                    ref_image_latents = ref_image_latents * 0.18215

                    face_emb = torch.stack(face_emb_list, dim=0)
                    clip_img = torch.stack(clip_image_list, dim=0).to(
                        dtype=image_enc.dtype, device=image_enc.device
                    )
                    clip_image_embeds = image_enc(
                        clip_img.to("cuda", dtype=weight_dtype)
                    ).image_embeds
                    clip_image_prompt_embeds = clip_image_embeds.unsqueeze(1)  # (bs, 1, d)
                    face_image_prompt_embeds = face_emb.unsqueeze(1)
                    image_prompt_embeds = torch.cat([clip_image_prompt_embeds,
                                                     face_image_prompt_embeds], dim=2)

                    
                ref_image_latents = ref_image_latents.unsqueeze(2)

                noise = torch.randn_like(ref_image_latents)
                if cfg.noise_offset > 0.0:
                    noise += cfg.noise_offset * torch.randn(
                        (noise.shape[0], noise.shape[1], 1, 1, 1),
                        device=noise.device,
                    )

                bsz = ref_image_latents.shape[0]
                # Sample a random timestep for each video
                timesteps = torch.randint(
                    0,
                    train_noise_scheduler.num_train_timesteps,
                    (bsz,),
                    device=ref_image_latents.device,
                )
                timesteps = timesteps.long()
                # add noise
                noisy_latents = train_noise_scheduler.add_noise(
                    ref_image_latents, noise, timesteps
                )

                # Get the target for loss depending on the prediction type
                if train_noise_scheduler.prediction_type == "epsilon":
                    target = noise
                elif train_noise_scheduler.prediction_type == "v_prediction":
                    target = train_noise_scheduler.get_velocity(
                        ref_image_latents, noise, timesteps
                    )
                else:
                    raise ValueError(
                        f"Unknown prediction type {train_noise_scheduler.prediction_type}"
                    )

                model_pred = net(
                    noisy_latents,
                    timesteps,
                    image_prompt_embeds,
                    multi_guidance_group,
                    uncond_fwd
                )

                if cfg.snr_gamma == 0:
                    loss = F.mse_loss(
                        model_pred.float(), target.float(), reduction="mean"
                    )
                else:
                    snr = compute_snr(train_noise_scheduler, timesteps)
                    if train_noise_scheduler.config.prediction_type == "v_prediction":
                        # v-prediction: weight uses snr + 1
                        snr = snr + 1
                    mse_loss_weights = (
                        torch.stack(
                            [snr, cfg.snr_gamma * torch.ones_like(timesteps)], dim=1
                        ).min(dim=1)[0]
                        / snr
                    )
                    loss = F.mse_loss(
                        model_pred.float(), target.float(), reduction="none"
                    )
                    loss = (
                        loss.mean(dim=list(range(1, len(loss.shape))))
                        * mse_loss_weights
                    )
                    loss = loss.mean()

                avg_loss = accelerator.gather(loss.repeat(cfg.data.train_bs)).mean()
                train_loss += avg_loss.item() / cfg.solver.gradient_accumulation_steps

                # Backpropagate
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        trainable_params,
                        cfg.solver.max_grad_norm,
                    )
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                reference_control_reader.clear()
                reference_control_writer.clear()
                progress_bar.update(1)
                global_step += 1
                accelerator.log({"train_loss": train_loss}, step=global_step)
                train_loss = 0.0
                if global_step % cfg.checkpointing_steps == 0:
                    if accelerator.is_main_process:
                        save_path = os.path.join(save_dir, f"checkpoint-{global_step}")
                        delete_additional_ckpt(save_dir, cfg.get("checkpoints_total_limit", 3))
                        accelerator.save_state(save_path)
                        # plain state dicts, as loaded by InstaFaceEditor
                        unwrapped = accelerator.unwrap_model(net)
                        for part in ("denoising_unet", "reference_unet", "image_proj_model"):
                            torch.save(getattr(unwrapped, part).state_dict(), os.path.join(save_path, f"{part}.pth"))


                if (global_step == 1) or global_step % cfg.val.validation_steps == 0:
                    if accelerator.is_main_process:
                        generator = torch.Generator(device=accelerator.device)
                        generator.manual_seed(cfg.seed)

                        sample_dicts = log_validation(
                                vae=vae,
                                image_enc=image_enc,
                                net=net,
                                scheduler=val_noise_scheduler,
                                accelerator=accelerator,
                                width=cfg.data.width,
                                height=cfg.data.height,
                                global_step=global_step,
                                config=cfg,
                            )

                        for sample_id, sample_dict in enumerate(sample_dicts):
                            sample_name = sample_dict["name"]
                            img = sample_dict["img"]
                            with TemporaryDirectory() as temp_dir:
                                out_file = Path(
                                    f"{temp_dir}/{global_step:06d}-{sample_name}.png"
                                )
                                img.save(out_file)
                                mlflow.log_artifact(out_file)

            logs = {
                "step_loss": loss.detach().item(),
                "lr": lr_scheduler.get_last_lr()[0],
            }
            progress_bar.set_postfix(**logs)

            if global_step >= cfg.solver.max_train_steps:
                break

    accelerator.wait_for_everyone()
    accelerator.end_training()


def save_checkpoint(model, save_dir, prefix, ckpt_num, total_limit=None):
    save_path = osp.join(save_dir, f"{prefix}-{ckpt_num}.pth")

    if total_limit is not None:
        checkpoints = os.listdir(save_dir)
        checkpoints = [d for d in checkpoints if d.startswith(prefix)]
        checkpoints = sorted(
            checkpoints, key=lambda x: int(x.split("-")[1].split(".")[0])
        )

        if len(checkpoints) >= total_limit:
            num_to_remove = len(checkpoints) - total_limit + 1
            removing_checkpoints = checkpoints[0:num_to_remove]
            logger.info(
                f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
            )
            logger.info(f"removing checkpoints: {', '.join(removing_checkpoints)}")

            for removing_checkpoint in removing_checkpoints:
                removing_checkpoint = os.path.join(save_dir, removing_checkpoint)
                os.remove(removing_checkpoint)

    state_dict = model.state_dict()
    torch.save(state_dict, save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="./configs/training/stage1.yaml")
    args = parser.parse_args()

    if args.config[-5:] == ".yaml":
        config = OmegaConf.load(args.config)
    else:
        raise ValueError("Do not support this format config file")
    # relative paths are relative to the repo root; other values are Hugging Face ids
    for key in ("base_model_path", "image_encoder_path", "face_app_root", "output_dir"):
        v = config.get(key)
        if v and not os.path.isabs(v) and (key == "output_dir" or os.path.exists(os.path.join(REPO_ROOT, v))):
            config[key] = os.path.join(REPO_ROOT, v)
    for key in ("source_image", "target_image"):
        if not os.path.isabs(config.val[key]):
            config.val[key] = os.path.join(REPO_ROOT, config.val[key])
    if not os.path.isabs(config.data.data_dir):
        config.data.data_dir = os.path.join(REPO_ROOT, config.data.data_dir)
    main(config)
