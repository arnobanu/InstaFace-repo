import torch
import torch.nn as nn
from instaface.models.diffusion.unet_2d_condition import UNet2DConditionModel
from instaface.models.diffusion.unet_3d import UNet3DConditionModel
from instaface.models.diffusion.resampler import Resampler

class InstaFaceModel(nn.Module):
    """Guidance Network, Diffusion Network and Contextual Identity Mixer, used for training."""

    def __init__(
        self,
        reference_unet: UNet2DConditionModel,
        denoising_unet: UNet3DConditionModel,
        image_proj_model: Resampler,
        reference_control_writer,
        reference_control_reader,
    ):
        super().__init__()
        self.reference_unet = reference_unet
        self.denoising_unet = denoising_unet

        self.reference_control_writer = reference_control_writer
        self.reference_control_reader = reference_control_reader

        self.guidance_types = []
        self.guidance_input_channels = []

        self.image_proj_model = image_proj_model
        self.image_proj_model_in_features = 1280

    def _encode_prompt_image_emb(self,
                                prompt_image_emb, 
                                device, 
                                num_images_per_prompt, dtype, 
                                image_proj_model_in_features):

        bs = prompt_image_emb.shape[0]
            
        prompt_image_emb = prompt_image_emb.reshape([bs, -1, image_proj_model_in_features])
        
        prompt_image_emb = prompt_image_emb.to(device=self.image_proj_model.latents.device, 
                                                dtype=self.image_proj_model.latents.dtype)
        prompt_image_emb = self.image_proj_model(prompt_image_emb)

        bs_embed, seq_len, _ = prompt_image_emb.shape
        prompt_image_emb = prompt_image_emb.repeat(1, num_images_per_prompt, 1)
        prompt_image_emb = prompt_image_emb.view(bs_embed * num_images_per_prompt, seq_len, -1)
        
        return prompt_image_emb.to(device=device, dtype=dtype)

    def forward(
        self,
        noisy_latents,
        timesteps,
        face_image_embeds,
        multi_guidance_cond,
        uncond_fwd: bool = False,
    ):

        guidance_fea = torch.cat([multi_guidance_cond['albedo'],
                                  multi_guidance_cond['normal'],
                                  multi_guidance_cond['rendered']], dim=1)
        

        image_prompt_embeds = self._encode_prompt_image_emb(
                                                        face_image_embeds,
                                                        self.reference_unet.device,
                                                        1, 
                                                        self.reference_unet.dtype, 
                                                        self.image_proj_model_in_features)


        if not uncond_fwd:
            ref_timesteps = torch.zeros_like(timesteps)
            self.reference_unet(
                guidance_fea,
                ref_timesteps,
                encoder_hidden_states=image_prompt_embeds,
                return_dict=False,
            )
            self.reference_control_reader.update(self.reference_control_writer)

        model_pred = self.denoising_unet(
            noisy_latents,
            timesteps,
            guidance_fea=None,
            encoder_hidden_states=image_prompt_embeds,
        ).sample

        return model_pred

    # paper names
    @property
    def guidance_network(self):
        return self.reference_unet

    @property
    def diffusion_network(self):
        return self.denoising_unet

    @property
    def identity_mixer(self):
        return self.image_proj_model
