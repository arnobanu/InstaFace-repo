# InstaFace

Edit the **head pose**, **facial expression** or **lighting** of a portrait while keeping the person's identity, hair, clothes and background. One photo of the person is enough.

| head pose | expression | lighting |
|---|---|---|
| ![turning head](examples/results/teaser.gif) | ![smile](examples/results/smile.gif) | ![moving light](examples/results/light.gif) |

*Every frame is generated from a single photo of each person.*

![isolated edits](examples/results/isolated_edits.jpg)

*Pose, expression and lighting changed one at a time, for eleven people ([`notebooks/gallery.ipynb`](notebooks/gallery.ipynb)).*

| source | target | pose | expression | light |
|---|---|---|---|---|
| ![](examples/source_3.png) | ![](examples/target_side_light.png) | ![](examples/results/s3_pose.png) | ![](examples/results/s3_exp.png) | ![](examples/results/s3_light.png) |

*Edits copied from another person's photo.*

**Notebooks:** [`demo_single_edit.ipynb`](notebooks/demo_single_edit.ipynb) (one portrait edit) and [`gallery.ipynb`](notebooks/gallery.ipynb) (eleven people, isolated edits, animations). The saved outputs show the expected results.

## Quick start

Needs Linux, an NVIDIA GPU with 24 GB or more, [conda](https://github.com/conda-forge/miniforge#install) and about 20 GB of disk.

1. Create a free FLAME account at <https://flame.is.tue.mpg.de/register.php>, confirm the e-mail, log in once and accept the licence.
2. Install (creates the environment and downloads all model files; asks once for the FLAME e-mail and password):
   ```bash
   bash install.sh
   ```
3. Run the demo notebook:
   ```bash
   bash run_demo.sh
   ```
   or, without a notebook, `bash run_demo.sh cli` writes example edits to `runs/demo/`.

Paper: *InstaFace: Identity-Preserving Facial Editing with Single Image Inference*, FG 2026 ([IEEE Xplore](https://ieeexplore.ieee.org/document/11556929), [arXiv:2502.20577](https://arxiv.org/abs/2502.20577)). Project page: <https://arnobanu.github.io/InstaFace/>

---

## How it works

1. **3D face fit.** [DECA](https://github.com/yfeng95/DECA) fits the FLAME 3D face model to the source and to the target portrait. It gives shape, expression, head pose, jaw pose, lighting (spherical harmonics) and camera parameters.
2. **Attribute swap.** The source's pose, expression (with jaw) or lighting parameters are replaced by the target's.
3. **Rendering.** The edited 3D face is rendered as three images: albedo, surface normals and a shaded render.
4. **Diffusion.** A reference UNet reads the three renders (each encoded by the SD VAE, 3 × 4 = 12 latent channels). A denoising UNet generates the portrait. Both UNets start from Stable Diffusion 1.5 (image-variation weights). Identity enters through cross-attention: the source's CLIP image embedding (768-d) and its InsightFace ArcFace embedding (512-d) are concatenated and mapped by a Resampler to 16 tokens.
5. **Personalization.** Before editing, the denoising UNet and the Resampler are fine-tuned for 50 steps on the single source photo, using its own unedited renders. This keeps hair, clothes and background. It takes about 10 s.
6. **Adjustment modules.** The edited FLAME parameters pass through $\phi_{\text{rig}}$ (trained with the 3D-MRD loss) before rendering, which makes the generated face follow the requested pose more closely (pose error −18 % on held-out people, `scripts/evaluate_rigging.py`). The pose and expression modules are used by default.

Paper names and the code:

| paper | code |
|---|---|
| 3D Fusion Controller (VAE-encode albedo, normal, render, concat) | `InstaFacePipeline` / `InstaFaceModel.forward` (`guidance_fea`, 12 channels) |
| Guidance Network $\mathcal{G}$ | `reference_unet` (`models/diffusion/unet_2d_condition.py`) |
| Diffusion Network $\mathcal{M}_{\text{diff}}$ | `denoising_unet` (`models/diffusion/unet_3d.py`, run with 1 frame) |
| feature injection before self-attention | `models/diffusion/mutual_self_attention.py` (reference features are appended as extra keys/values) |
| Contextual Identity Mixer (CLIP + face recognition) | `image_proj_model` = `Resampler` (depth 4, 20 heads, 16 queries) |
| adjustment modules $\phi_{\text{rig}}$, 3D-MRD loss | `models/adjustment_modules.py`, `InstaFaceEditor.apply_rig_adjustment`, `scripts/train_adjustment.py` |
| DECA re-inference evaluation (Table 2) | `instaface/rigging.py`, `scripts/evaluate_rigging.py` |
| single-image inference fine-tuning | `InstaFaceEditor.personalize()` |

Sampling uses DDIM with 20 steps, v-prediction with zero-terminal-SNR, and classifier-free guidance at scale $s = 2$:
$$\hat v = v_\varnothing + s\,(v_c - v_\varnothing).$$

## Model files

`install.sh` puts everything in `pretrained/` and checks every downloaded file against its expected checksum. Run `python scripts/download_models.py` again at any time to fetch missing files.

| folder | source |
|---|---|
| `instaface/`, `adjustment_modules/` | InstaFace weights, [huggingface.co/arnobk511/instaface](https://huggingface.co/arnobk511/instaface) (6.8 GB) |
| `third_party/diffusion-rig/decalib` | DECA code from [DiffusionRig](https://github.com/adobe-research/diffusion-rig) (pinned commit) |
| `antelopev2/` | InsightFace release |
| `openai/clip-vit-large-patch14` | Hugging Face (CLIP image encoder) |
| `deca/deca_model.tar` and DECA data files | DECA project |
| `deca/generic_model.pkl`, `deca/FLAME_texture.npz` | FLAME 2020 and FLAME texture space (your FLAME account) |
| `stabilityai/sd-vae-ft-mse` | Hugging Face (VAE) |

Already have the FLAME zips? `python scripts/download_models.py --flame-zip FLAME2020.zip --texture-zip TextureSpace.zip`.

## Usage

**Python**

```python
from instaface.editor import InstaFaceEditor

editor = InstaFaceEditor()                          # ~20 s, loads all models
editor.personalize("examples/source_1.png")          # ~10 s, optional but recommended
result = editor.edit("examples/source_1.png", "examples/target_smile.png", mode="exp")
result.image.save("edit.png")                         # also: result.conditions["rendered"|"albedo"|"normal"]
```

`mode` is one of `"pose"`, `"exp"`, `"light"` or `"all"`.

**Edit by parameters (no target photo)**, as in the paper's teaser and appendix figures:

```python
editor.edit_params(src, yaw=20)                                         # turn head (degrees)
editor.edit_params(src, expression="surprised")                         # presets: angry, surprised, squint, smile
editor.edit_params(src, expression="smile", expression_strength=1.5)    # smooth sweeps
editor.edit_params(src, light_intensity=1.4, light_shift=(0.3, 0.0))    # brighter, light from the image's right
editor.edit_params(src, expression={9: -10, 0: -2})                     # any of the 50 FLAME expression coefficients
```

![parameter edits](examples/results/param_edits.jpg)

*After one personalization, each of these edits takes about 1 s. Expression presets are added to the person's own expression, so start from a neutral face for strong emotions.*

**Command line**

```bash
python scripts/edit_portrait.py --source examples/source_2.png --target examples/target_smile.png \
       --mode pose exp light --out runs/demo
# raw photos: add --align ; base model only: add --no-personalize
python scripts/edit_portrait.py --source examples/source_2.png --yaw 20 --expression surprised   # no target
```

Each call writes a new dated folder containing the edits, the rendered condition maps, `summary.png` and `run_info.json`.

**Input photos.** The model was trained on FFHQ-aligned 256 × 256 face crops. For your own photos use `--align` or `instaface.align.align_face(...)`.

**Resources** (measured on the RTX PRO 6000; fp32 as in the paper):

| step | peak GPU memory | time |
|---|---|---|
| load models | 10 GB | ~20 s |
| edit (base model) | 19 GB | ~1 s (first call ~15 s) |
| personalize, 50 steps, batch 8 | 26 GB (20 GB on GPUs under 30 GB) | ~10 s |
| edit after personalize | 10 GB | ~1 s |

On GPUs under 30 GB, `personalize` uses gradient checkpointing and keeps the frozen parts on the CPU or in fp16 while it trains (same result, less memory).

**Options**
- `InstaFaceEditor(cond_preprocess="training")` feeds the renders exactly as in the training data (clipped, 8-bit, min-max scaled). The default `"paper"` feeds the raw renders, as the paper's test script did. Both give near-identical results.
- `InstaFaceEditor(use_adjustment=False)` (CLI: `--no-adjustment`) switches the adjustment modules off; `adjust_parts=("pose", "exp", "light")` (CLI: `--adjust-parts pose exp light`) also uses the lighting module.

## Training

```bash
# 1. Build the training folders (images/, albedos/, normals/, renders/, face_embs/, ...) from aligned FFHQ:
python scripts/prepare_data.py --data_dir /path/to/ffhq_aligned_256 --output_dir data/ffhq_instaface
# 2. Train (paper: 2 GPUs x batch 6, lr 1e-5, fp16):
accelerate launch --num_processes 2 scripts/train.py --config configs/train.yaml
```

`configs/train.yaml` holds the hyper-parameters of the released model. Every checkpoint also exports the three `.pth` files the editor loads.

```bash
# 3. Stage 2, adjustment modules with the 3D-MRD loss (personalize on references, generate, re-infer, fit phi_rig):
python scripts/train_adjustment.py --references refs/*.jpg --targets targets/*.jpg --out runs/stage2/YYYY-MM-DD_phi_rig
# 4. Rigging accuracy by DECA re-inference (Table 2 metric):
python scripts/evaluate_rigging.py --sources refs/*.jpg --targets targets/*.jpg --settings none default
```

## Repository layout

```
install.sh / run_demo.sh         one-step setup / start the demo
instaface/editor.py              high-level API (load, personalize, edit, edit_params)
instaface/rigging.py             DECA re-inference metrics, 3D-MRD loss terms
instaface/showcase.py            grids, parameter sweeps, GIF animations
instaface/pipelines/             diffusion sampling pipeline
instaface/models/diffusion/      Guidance / Diffusion Networks, identity mixer (adapted from AnimateAnyone and Champ)
instaface/deca.py                DECA setup (DECA code is downloaded into third_party/)
instaface/align.py               FFHQ alignment (face_alignment landmarks, no dlib)
scripts/edit_portrait.py         edit from the command line
scripts/download_models.py       download and check all model files
scripts/prepare_data.py          Stage 1 data (DECA maps, ArcFace embeddings)
scripts/train.py                 Stage 1 training
scripts/train_adjustment.py      Stage 2: adjustment modules, 3D-MRD loss
scripts/evaluate_rigging.py      rigging accuracy by DECA re-inference
notebooks/demo_single_edit.ipynb one portrait edit
notebooks/gallery.ipynb          eleven people, isolated edits, animations
examples/                        example portraits (research use only) and result images
```

## Licence

Code: [CC BY-NC 4.0](LICENSE), non-commercial use only. `instaface/models/diffusion/` is adapted from [AnimateAnyone](https://github.com/MooreThreads/Moore-AnimateAnyone), [Champ](https://github.com/fudan-generative-vision/champ) and [diffusers](https://github.com/huggingface/diffusers) (notices in `LICENSE`).
Downloaded components keep their own licences: DECA via [DiffusionRig](https://github.com/adobe-research/diffusion-rig) (non-commercial research), [FLAME](https://flame.is.tue.mpg.de) (registration required), [InsightFace antelopev2](https://github.com/deepinsight/insightface) (non-commercial research), [CLIP](https://huggingface.co/openai/clip-vit-large-patch14) and [sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse). The example portraits come from public face datasets and are for research demos only.

## Citation

```bibtex
@inproceedings{khan2026instaface,
  title     = {InstaFace: Identity-Preserving Facial Editing with Single Image Inference},
  author    = {Khan, MD Wahiduzzaman and Jia, Mingshan and Zhang, Xiaolin and Yu, En and Shan, Caifeng and Musial-Gabrys, Kaska},
  booktitle = {Proceedings of the IEEE International Conference on Automatic Face and Gesture Recognition (FG)},
  year      = {2026},
  doi       = {10.1109/FG67764.2026.11556929}
}
```
