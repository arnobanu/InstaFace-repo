import os, sys
from tqdm import tqdm
import torch as th

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
ANTELOPE_ROOT = os.path.join(REPO_ROOT, "pretrained", "antelopev2")
from instaface.models.decalib.deca import DECA
from instaface.models.decalib.datasets import datasets
from instaface.models.decalib.utils.config import cfg as deca_cfg

import pickle
from torch.utils.data import DataLoader
import lmdb
from PIL import Image
from io import BytesIO
import pickle
import argparse
from instaface.utils import (
    add_dict_to_argparser,
)
import torch
import logging
import time
from insightface.app import FaceAnalysis
import numpy as np
import cv2
from torchvision.utils import save_image

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[
                        logging.StreamHandler()
                    ])


def resize_img(input_image, max_side=1280, min_side=1024, size=None, 
               pad_to_max_side=False, mode=Image.BILINEAR, base_pixel_number=64):

    w, h = input_image.size
    if size is not None:
        w_resize_new, h_resize_new = size
    else:
        ratio = min_side / min(h, w)
        w, h = round(ratio*w), round(ratio*h)
        ratio = max_side / max(h, w)
        input_image = input_image.resize([round(ratio*w), round(ratio*h)], mode)
        w_resize_new = (round(ratio * w) // base_pixel_number) * base_pixel_number
        h_resize_new = (round(ratio * h) // base_pixel_number) * base_pixel_number
    input_image = input_image.resize([w_resize_new, h_resize_new], mode)

    if pad_to_max_side:
        res = np.ones([max_side, max_side, 3], dtype=np.uint8) * 255
        offset_x = (max_side - w_resize_new) // 2
        offset_y = (max_side - h_resize_new) // 2
        res[offset_y:offset_y+h_resize_new, offset_x:offset_x+w_resize_new] = np.array(input_image)
        input_image = Image.fromarray(res)
    return input_image


def process_image(image, app, h, w):

    face_image = resize_img(image)
    continue_flag = False

    while True:
        face_info = app.get(cv2.cvtColor(np.array(face_image), cv2.COLOR_RGB2BGR))

        if face_info != []:
            face_info = sorted(face_info, key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1] # only use the maximum face
            face_emb = face_info['embedding']
            break
        elif h>0 and w>0:
            # no face found: retry with a smaller detection size (multiple of 32)
            h -= 32
            w -= 32
            app = FaceAnalysis(name='antelopev2', root=ANTELOPE_ROOT, providers=['CPUExecutionProvider'], allowed_modules=['detection', 'recognition'])
            app.prepare(ctx_id=0, det_size=(h, w))
        else:
            print("The model could not detect anything")
            face_emb = None
            continue_flag = True

    return face_emb, continue_flag

def main():
    args = create_argparser().parse_args()

    h = 512
    w = 512

    app = FaceAnalysis(name='antelopev2', root=ANTELOPE_ROOT, providers=['CPUExecutionProvider'], allowed_modules=['detection', 'recognition'])
    app.prepare(ctx_id=0, det_size=(h, w))

    # Build DECA
    deca_cfg.model.extract_tex = True
    deca_cfg.model.use_tex = True
    deca_cfg.model.tex_type = "FLAME"
    deca = DECA(config=deca_cfg, device="cuda")

    # Create Dataset
    dataset_root = args.data_dir
    testdata = datasets.TestData(
        dataset_root, iscrop=True, size=args.image_size, sort=True
    )
    batch_size = args.batch_size
    loader = DataLoader(testdata, batch_size=batch_size)

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    if args.use_meanshape:
        shapes = []
        for td in testdata:
            img = td["image"].to("cuda").unsqueeze(0)
            code = deca.encode(img)
            shapes.append(code["shape"].detach())
        mean_shape = th.mean(th.cat(shapes, dim=0), dim=0, keepdim=True)

        with open(os.path.join(output_dir, "mean_shape.pkl"), "wb") as f:
            pickle.dump(mean_shape, f)

    os.makedirs(output_dir, exist_ok=True)
    images_path = os.path.join(output_dir, "images")
    albedo_path = os.path.join(output_dir, "albedos")
    normal_path = os.path.join(output_dir, "normals")
    rendered_path = os.path.join(output_dir, "renders")
    face_emb_path = os.path.join(output_dir, "face_embs")
    landmarks2d_path = os.path.join(output_dir, "landmarks_2d")
    landmarks3d_path = os.path.join(output_dir, "landmarks_3d")
    depths_path = os.path.join(output_dir, "depths")
    uv_texture_path = os.path.join(output_dir, "uv_texture")
    shape_images_path = os.path.join(output_dir, "shape_images")
    shape_detail_images_path = os.path.join(output_dir, "shape_detail_images")

    all_paths = [images_path, albedo_path, normal_path, rendered_path,
                face_emb_path,
                landmarks2d_path, landmarks3d_path, depths_path, uv_texture_path, shape_images_path, shape_detail_images_path]

    for path in all_paths:
        os.makedirs(path, exist_ok=True)


    total = 0
    for batch_id, data in enumerate(tqdm(loader)):

        with th.no_grad():
            inp = data["image"].to("cuda")
            codedict = deca.encode(inp)
            tform = data["tform"]
            tform = th.inverse(tform).transpose(1, 2).to("cuda")
            original_image = data["original_image"].to("cuda")

            if args.use_meanshape:
                codedict["shape"] = mean_shape.repeat(inp.shape[0], 1)

            opdict, visdict = deca.decode(
                codedict,
                render_orig=True,
                original_image=original_image,
                tform=tform,
            )

            depth_image = deca.render.render_depth(visdict['trans_verts']).repeat(1,3,1,1)
            visdict['depth_images'] = depth_image
            opdict["inputs"] = original_image

            for item_id in range(inp.shape[0]):
                i = batch_id * batch_size + item_id

                image = (
                    (original_image[item_id].detach().cpu().numpy() * 255)
                    .astype("uint8")
                    .transpose((1, 2, 0))
                )
                image = Image.fromarray(image)

                albedo_key = f"albedo_{str(i).zfill(6)}".encode("utf-8")
                albedo_image_path = os.path.join(albedo_path, str(albedo_key)[2:-1]+'.png')
                albedo_val = opdict["albedo_images"][item_id].detach().cpu()
                save_image(albedo_val, albedo_image_path)
                

                normal_key = f"normal_{str(i).zfill(6)}".encode("utf-8")
                normal_image_path = os.path.join(normal_path, str(normal_key)[2:-1]+'.png')
                normal_val = opdict["normal_images"][item_id].detach().cpu()
                save_image(normal_val, normal_image_path)

                rendered_key = f"rendered_{str(i).zfill(6)}".encode("utf-8")
                rendered_image_path = os.path.join(rendered_path, str(rendered_key)[2:-1]+'.png')
                rendered_val = opdict["rendered_images"][item_id].detach().cpu()
                save_image(rendered_val, rendered_image_path)

                uv_texture_key = f"uv_texture_{str(i).zfill(6)}".encode("utf-8")
                uv_texture_image_path = os.path.join(uv_texture_path, str(uv_texture_key)[2:-1]+'.png')
                uv_texture_val = opdict["uv_texture_gt"][item_id].detach().cpu()
                save_image(uv_texture_val, uv_texture_image_path)

                landmarks2d_key = f"landmarks2d_{str(i).zfill(6)}".encode("utf-8")
                landmarks2d_image_path = os.path.join(landmarks2d_path, str(landmarks2d_key)[2:-1]+'.png')
                landmarks2d_val = visdict["landmarks2d"][item_id].detach().cpu()
                save_image(landmarks2d_val, landmarks2d_image_path)

                landmarks3d_key = f"landmarks3d_{str(i).zfill(6)}".encode("utf-8")
                landmarks3d_image_path = os.path.join(landmarks3d_path, str(landmarks3d_key)[2:-1]+'.png')
                landmarks3d_val = visdict["landmarks3d"][item_id].detach().cpu()
                save_image(landmarks3d_val, landmarks3d_image_path)


                shape_key = f"shape_{str(i).zfill(6)}".encode("utf-8")
                shape_image_path = os.path.join(shape_images_path, str(shape_key)[2:-1]+'.png')
                shape_val = visdict["shape_images"][item_id].detach().cpu()
                save_image(shape_val, shape_image_path)

                shape_detail_key = f"shape_detail_{str(i).zfill(6)}".encode("utf-8")
                shape_detail_image_path = os.path.join(shape_detail_images_path, str(shape_detail_key)[2:-1]+'.png')
                shape_detail_val = visdict["shape_detail_images"][item_id].detach().cpu()
                save_image(shape_detail_val, shape_detail_image_path)


                depth_key = f"depth_{str(i).zfill(6)}".encode("utf-8")
                depth_image_path = os.path.join(depths_path, str(depth_key)[2:-1]+'.png')
                depth_val = visdict["depth_images"][item_id].detach().cpu()
                save_image(depth_val, depth_image_path)


                image_key = f"image_{str(i).zfill(6)}".encode("utf-8")
                main_image_path = os.path.join(images_path, str(image_key)[2:-1]+'.png')
                image.save(main_image_path, format="png", quality=100)

                # Process the image
                face_emb, continue_flag = process_image(image, app, h, w)

                if continue_flag == True:
                    print(f"Image {i} could not be processed")

                face_emb_key = f"face_emb_{str(i).zfill(6)}".encode("utf-8")
                face_path = os.path.join(face_emb_path, str(face_emb_key)[2:-1]+'.npy')
                np.save(face_path, face_emb)


            logging.info(f'Iteration {batch_id}: Operation complete')
    
    logging.info(f'folder build complete')


def create_argparser():
    defaults = dict(
        data_dir="",
        output_dir="",
        image_size=256,
        batch_size=8,
        use_meanshape=False,
    )
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
