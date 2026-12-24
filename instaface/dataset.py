from PIL import Image
from torch.utils.data import DataLoader, Dataset
from io import BytesIO

import lmdb
import pickle
from torchvision import transforms
from transformers import CLIPImageProcessor
from diffusers.image_processor import VaeImageProcessor
import torch.nn.functional as F
import torch
import numpy as np
import os
from torchvision.io import read_image
from torch.utils.data.sampler import Sampler, BatchSampler
from numpy.linalg import norm

def _seed_worker(worker_id):
    import random
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def load_data(
    *,
    data_dir,
    batch_size,
    config,
    num_workers=16,
):
    if not data_dir:
        raise ValueError("unspecified data directory")

    dataset = ImageDataset(
        path=data_dir,
        config=config
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        drop_last=True,
        worker_init_fn=_seed_worker,
        generator=torch.Generator().manual_seed(int(config.get("seed", 0))),
    )

    return loader


class ImageDataset(Dataset):
    def __init__(
        self,
        path,
        config,
    ):
        super().__init__()

        self.zfill = 6
        self.path = path

        image_path = os.path.join(path, 'images')
        images_path = sorted(os.listdir(image_path))

        self.length = len(images_path)


        transform = [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]

        self.transform = transforms.Compose(transform)

        self.idxs = [*range(self.length)]

        self.clip_image_processor = CLIPImageProcessor()

        self.ref_image_processor = VaeImageProcessor(
            vae_scale_factor=config.vae_scale_factor, do_convert_rgb=config.vae_do_convert_rgb
        )

        self.config = config

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, index):

        index = self.idxs[index]
        index = str(index).zfill(self.zfill)
        
        image_name = f"image_{index}.png"
        image_path = os.path.join(self.path, "images", image_name)


        tensor_image_file = read_image(image_path)
        raw_pil_image_file = Image.open(image_path)
        normlaized_image_file = self.transform(raw_pil_image_file.convert("RGB"))
        clip_image = self.clip_image_processor(images=raw_pil_image_file, return_tensors="pt").pixel_values
        vae_image = self.ref_image_processor.preprocess(
            raw_pil_image_file, height=self.config.data.height, width=self.config.data.width
        )  # (bs, c, width, height)
        

        albdeo_name = f"albedo_{index}.png"
        albedo_path = os.path.join(self.path, "albedos", albdeo_name)
        albedo_file = read_image(albedo_path)
        albedo = (albedo_file - albedo_file.min()) / (albedo_file.max() - albedo_file.min()) 

        normal_name = f"normal_{index}.png"
        normal_path = os.path.join(self.path, "normals", normal_name)
        normal_file = read_image(normal_path)
        normal = (normal_file - normal_file.min()) / (normal_file.max() - normal_file.min()) 

        render_name = f"rendered_{index}.png"
        render_path = os.path.join(self.path, "renders", render_name)
        render_file = read_image(render_path)
        rendered = (render_file - render_file.min()) / (render_file.max() - render_file.min()) 





        depth_name = f"depth_{index}.png"
        depth_path = os.path.join(self.path, "depths", depth_name)
        depth_file = read_image(depth_path)
        depth = (depth_file - depth_file.min()) / (depth_file.max() - depth_file.min()) 


        landmarks2d_name = f"landmarks2d_{index}.png"
        landmarks2d_path = os.path.join(self.path, "landmarks_2d", landmarks2d_name)
        landmarks2d_file = read_image(landmarks2d_path)
        landmarks2d = (landmarks2d_file - landmarks2d_file.min()) / (landmarks2d_file.max() - landmarks2d_file.min()) 


        landmarks3d_name = f"landmarks3d_{index}.png"
        landmarks3d_path = os.path.join(self.path, "landmarks_3d", landmarks3d_name)
        landmarks3d_file = read_image(landmarks3d_path)
        landmarks3d = (landmarks3d_file - landmarks3d_file.min()) / (landmarks3d_file.max() - landmarks3d_file.min()) 


        shape_name = f"shape_{index}.png"
        shape_path = os.path.join(self.path, "shape_images", shape_name)
        shape_file = read_image(shape_path)
        shape = (shape_file - shape_file.min()) / (shape_file.max() - shape_file.min()) 


        shape_detail_name = f"shape_detail_{index}.png"
        shape_detail_path = os.path.join(self.path, "shape_detail_images", shape_detail_name)
        shape_detail_file = read_image(shape_detail_path)
        shape_detail = (shape_detail_file - shape_detail_file.min()) / (shape_detail_file.max() - shape_detail_file.min()) 

        

        face_emb_name = f"face_emb_{index}.npy"
        face_emb_path = os.path.join(self.path, "face_embs", face_emb_name)
        face_emb_file = np.load(face_emb_path, allow_pickle=True)
        if isinstance(face_emb_file, torch.Tensor):
            face_emb_file = face_emb_file.clone().detach()
        else:
            face_emb_file = torch.tensor(face_emb_file)


        return {
            "raw_image": raw_pil_image_file,
            "normlaized_image_file": normlaized_image_file,
            "unnormalized_tensor_image_file": tensor_image_file,
            "clip_image": clip_image,
            "vae_image": vae_image,
            "face_emb": face_emb_file,
            "normal": normal,
            "albedo": albedo,
            "rendered": rendered,
            "depth": depth,
            "landmarks2d": landmarks2d,
            "landmarks3d": landmarks3d,
            "shape": shape,
            "shape_detail": shape_detail
            
        }


def collate_fn(data):
    raw_images = [example["raw_image"] for example in data]
    normlaized_image_files = torch.stack([example["normlaized_image_file"] for example in data])
    unnormalized_tensor_image_files = torch.stack([example["unnormalized_tensor_image_file"] for example in data])
    clip_images = torch.cat([example["clip_image"] for example in data], dim=0)
    vae_images = torch.cat([example["vae_image"] for example in data], dim=0)
    face_embeds = torch.stack([example["face_emb"] for example in data], dim=0)
    albedo_images = torch.stack([example["albedo"] for example in data])
    normal_images = torch.stack([example["normal"] for example in data])
    rendered_images = torch.stack([example["rendered"] for example in data])
    depth_images = torch.stack([example["depth"] for example in data])
    landmarks2d_images = torch.stack([example["landmarks2d"] for example in data])
    landmarks3d_images = torch.stack([example["landmarks3d"] for example in data])
    shape_images = torch.stack([example["shape"] for example in data])
    shape_detail_images = torch.stack([example["shape_detail"] for example in data])

    return {
        "raw_images": raw_images,
        "normlaized_image_files": normlaized_image_files,
        "images": normlaized_image_files,
        "unnormlaized_tensor_image_files": unnormalized_tensor_image_files,
        "clip_images": clip_images,
        "vae_images": vae_images,
        "face_embeds": face_embeds,
        "albedo_images": albedo_images,
        "normal_images": normal_images,
        "rendered_images": rendered_images,
        "depth_images": depth_images,
        "landmarks2d_images": landmarks2d_images,
        "landmarks3d_images": landmarks3d_images,
        "shape_images": shape_images,
        "shape_detail_images": shape_detail_images,
    }
    