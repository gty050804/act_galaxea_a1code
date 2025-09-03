import torch
from . import DETRVAE
import torch.nn as nn

class DETRVAE_BBOX(DETRVAE):
        
    def _init_additional_pos_embed(self, *args, **kwargs):
        super()._init_additional_pos_embed(*args, **kwargs)
        self.bbox_pos_embed = nn.Embedding(1, self.hidden_dim)


    def _encode_image(self, *args, **kwargs):
        image = kwargs["image"] # B,C
        features = self.backbones[0](image)

        src = features.unsqueeze(1) # B,1,C
        pos = self.bbox_pos_embed.weight.unsqueeze(0).repeat(src.shape[0],1,1)

        return dict(
            src = src,
            pos = pos
        )


