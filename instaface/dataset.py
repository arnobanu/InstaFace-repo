"""Stage 1 training data written by scripts/prepare_data.py."""
import os
import random

import numpy as np
import torch
from diffusers.image_processor import VaeImageProcessor
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.io import read_image
from transformers import CLIPImageProcessor


def _seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def load_data(*, data_dir, batch_size, config, num_workers=16):
    if not data_dir:
        raise ValueError("unspecified data directory")
    return DataLoader(
        ImageDataset(data_dir, config), batch_size=batch_size, shuffle=True, collate_fn=collate_fn,
        num_workers=num_workers, drop_last=True, worker_init_fn=_seed_worker,
        generator=torch.Generator().manual_seed(int(config.get("seed", 0))),
    )


def _map(path):
    """DECA map stored as 8-bit PNG, min-max scaled to [0, 1]."""
    x = read_image(path)
    return (x - x.min()) / (x.max() - x.min())


class ImageDataset(Dataset):
    def __init__(self, path, config):
        super().__init__()
        self.path = path
        self.length = len(sorted(os.listdir(os.path.join(path, "images"))))
        self.clip_image_processor = CLIPImageProcessor()
        self.ref_image_processor = VaeImageProcessor(vae_scale_factor=config.vae_scale_factor,
                                                     do_convert_rgb=config.vae_do_convert_rgb)
        self.config = config

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        k = f"{index:06d}"
        p = lambda folder, name: os.path.join(self.path, folder, name)
        image = Image.open(p("images", f"image_{k}.png"))
        return {
            "clip_image": self.clip_image_processor(images=image, return_tensors="pt").pixel_values,
            "vae_image": self.ref_image_processor.preprocess(image, height=self.config.data.height,
                                                             width=self.config.data.width),
            "face_emb": torch.tensor(np.load(p("face_embs", f"face_emb_{k}.npy"), allow_pickle=True)),
            "albedo": _map(p("albedos", f"albedo_{k}.png")),
            "normal": _map(p("normals", f"normal_{k}.png")),
            "rendered": _map(p("renders", f"rendered_{k}.png")),
        }


def collate_fn(data):
    stack = lambda key: torch.stack([d[key] for d in data])
    return {
        "clip_images": torch.cat([d["clip_image"] for d in data]),
        "vae_images": torch.cat([d["vae_image"] for d in data]),
        "face_embeds": stack("face_emb"),
        "albedo_images": stack("albedo"),
        "normal_images": stack("normal"),
        "rendered_images": stack("rendered"),
    }
