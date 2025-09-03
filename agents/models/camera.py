from . import DETRVAE
import torch
import torch.nn as nn
from omegaconf import DictConfig

class DETRVAE_CAMERA(DETRVAE):
    def _encode_image(self, *args, **kwargs):
        """
        encode images
        - extract features and position embeddings from each camera
        - fold camera dimension into width dimension
        - return dict of (src and pos)
        """

        image = kwargs["image"]

        Ks = kwargs.get("Ks", None)
        c2ws = kwargs.get("c2ws", None)


        all_cam_features = []
        all_cam_pos = []


        for cam_id, cam_name in enumerate(self.camera_names):
            features, pos = self.backbones[cam_id](image[:, cam_id],Ks=Ks[:,cam_id],c2ws=c2ws[:,cam_id])
            features = features[0]  # take the last layer feature
            pos = pos[0]
            all_cam_features.append(self.input_proj(features))
            all_cam_pos.append(pos)

        src = torch.cat(all_cam_features, axis=3)  # B,C,H,W*N or B,C,T,P*N
        pos = torch.cat(all_cam_pos, axis=3)

        return dict(
            src = src,
            pos = pos
        )
    