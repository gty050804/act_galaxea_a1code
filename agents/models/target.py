from . import DETRVAE
import torch
import torch.nn as nn
from omegaconf import DictConfig
import hydra

class DETRVAE_TARGET(DETRVAE):
    def _init_proj(self, *args, **kwargs):
        super()._init_proj(*args, **kwargs)
        self.input_proj_target = nn.Linear(2*self.backbones[0].num_channels, self.transformer.d_model)
        self.init_qpos_proj = nn.Linear(self.state_dim, self.transformer.d_model)  # project qpos to embedding

    def _init_additional_pos_embed(self, *args, **kwargs):
        hidden_dim = self.hidden_dim
        self.additional_pos_embed = nn.Embedding(4, hidden_dim) # latent qpos image_init qpos_init
    
    def _backbone_init(self,*args,**kwargs):
        backbones = kwargs["backbones"]

        self._resnet = hydra.utils.instantiate(backbones.resnet)
        backbones = []
        backbones.append(hydra.utils.instantiate(backbones.main_backbone)(backbone=self._resnet))  
        backbones.append(hydra.utils.instantiate(backbones.target_backbone)(resnet=self._resnet))  
        self.backbones = nn.ModuleList(backbones)


    def forward(self, qpos, image, env_state, actions=None, is_pad=None, vq_sample=None, qpos_init=None):
        latent_input, probs, binaries, mu, logvar = self.encode(qpos, actions, is_pad, vq_sample)

        # Image observation features and position embeddings
        all_cam_features = []
        all_cam_pos = []


        for cam_id, cam_name in enumerate(self.camera_names):

            features, pos = self.backbones[cam_id](image[:, cam_id])
            if "target" in cam_name: # B,1,2*C
                features_target = self.input_proj_target(features) # B,C
                qpos_init = self.init_qpos_proj(qpos_init)  # B,C
                features_init = torch.stack([features_target, qpos_init], dim=1)  # B,2,C
            else:
                features = features[0]  # take the last layer feature
                pos = pos[0]
                all_cam_features.append(self.input_proj(features))
                all_cam_pos.append(pos)
        # proprioception features
        proprio_input = self.input_proj_robot_state(qpos)
        # fold camera dimension into width dimension
        src = torch.cat(all_cam_features, axis=3)  # B,C,H,W*N or B,C,T,P*N
        pos = torch.cat(all_cam_pos, axis=3)

        hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input,
                            self.additional_pos_embed.weight,features_target=features_init)[0]



        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs)
        return a_hat, is_pad_hat, [mu, logvar], probs, binaries


