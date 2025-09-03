from . import DETRVAE
import torch
import torch.nn as nn
from omegaconf import DictConfig

class DETRVAE_PC(DETRVAE):
    """ This is the DETR module that performs object detection """
    
    def _encode_image(self, *args, **kwargs):
        image = kwargs["image"]
        qpos = kwargs["qpos"]
        features, pos = self.backbones[0](image,batch_size = qpos.shape[0])

        features,mask = features[0]   # take the last layer feature
        pos = pos[0]

        src = features
        pos = pos 
        
        return dict(
            src = src,
            pos = pos,
            mask = mask
        )
    
    def _decode_actions(self, *args, **kwargs):
        src = kwargs["image_vars"]["src"]
        pos = kwargs["image_vars"]["pos"]
        mask = kwargs["image_vars"]["mask"]

        latent_input = kwargs["encode_vars"]["latent_input"]
        proprio_input = kwargs["proprio_input"]

        hs = self.transformer(src, mask, self.query_embed.weight, pos, latent_input, proprio_input,
                                  self.additional_pos_embed.weight)[0]
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs)

        return dict(
            a_hat=a_hat,
            is_pad_hat=is_pad_hat
        )

