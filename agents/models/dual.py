
import torch
import torch.nn as nn
from omegaconf import DictConfig



class DETRVAE_DUAL(DETRVAE):
    def _init_additional_pos_embed(self, *args, **kwargs):
        hidden_dim = self.hidden_dim
        self.additional_pos_embed = nn.Embedding(2, hidden_dim)  # learned position embedding for proprio and latent
        self.left_pos_embed = nn.Embedding(1, hidden_dim)  # learned position embedding for left camera
        self.right_pos_embed = nn.Embedding(1, hidden_dim)  # learned position embedding for right camera
    def _encode_image(self, *args, **kwargs):
        left = kwargs["left"]
        right = kwargs["right"]
        

        qpos = kwargs["qpos"]
        B = qpos.shape[0]

        all_features = []
        all_pos = []
        all_masks = []

        if left is not None:
            features, pos = self.backbones[0](left,batch_size = B )
            features,mask = features[0]
            pos = pos[0] + self.left_pos_embed.weight
            all_features.append(features)
            all_pos.append(pos)
            all_masks.append(mask)

        
        if right is not None:
            features, pos = self.backbones[1](right,batch_size = B)
            features,mask = features[0] # B,N,C
            pos = pos[0] + self.right_pos_embed.weight

            all_features.append(features)
            all_pos.append(pos)
            all_masks.append(mask)
        
        if len(all_features) == 0:
            raise ValueError("No camera input provided")
        src = torch.stack(all_features, dim=1).permute(0,3,1,2)
        pos = torch.stack(all_pos, dim=1).permute(0,3,1,2) # B,C,M,N
        mask = torch.stack(all_masks, dim=1).flatten(1,2) # B,M*N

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
    

class DETRVAE_DUAL_Lang(DETRVAE_DUAL):
    def _init_additional_pos_embed(self, *args, **kwargs):
        hidden_dim = self.hidden_dim
        self.additional_pos_embed = nn.Embedding(4, hidden_dim)  # learned position embedding for proprio and latent
        self.left_pos_embed = nn.Embedding(1, hidden_dim)  # learned position embedding for left camera
        self.right_pos_embed = nn.Embedding(1, hidden_dim)  # learned position embedding for right camera

    def _init_proj(self,*args, **kwargs):
        """
        init input projection for image and robot state
        - input_proj: project image features to hidden_dim
        - input_proj_robot_state: project robot state (qpos) to hidden_dim
        """
        super()._init_proj(*args, **kwargs)
        hidden_dim = self.hidden_dim
        goal_dim = kwargs["goal_dim"]
        self.goal_proj = nn.Linear(goal_dim, hidden_dim)  # project goal to embedding

    def _decode_actions(self, *args, **kwargs):
        src = kwargs["image_vars"]["src"]
        pos = kwargs["image_vars"]["pos"]
        mask = kwargs["image_vars"]["mask"]

        latent_input = kwargs["encode_vars"]["latent_input"]
        proprio_input = kwargs["proprio_input"]

        left_skill_latent = self.goal_proj(kwargs["left_latent_goal"])

        right_skill_latent = self.goal_proj(kwargs["right_latent_goal"])

        latents = torch.stack([left_skill_latent, right_skill_latent, latent_input], dim=0)

        hs = self.transformer(src, mask, self.query_embed.weight, pos, latents, proprio_input,
                                  self.additional_pos_embed.weight)[0]
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs)

        return dict(
            a_hat=a_hat,
            is_pad_hat=is_pad_hat
        )
    
    def _return_results(self, *args, **kwargs):

        a_hat = kwargs["results"]["a_hat"]
        is_pad_hat = kwargs["results"]["is_pad_hat"]
        mu, logvar = kwargs["encode_vars"]["mu"], kwargs["encode_vars"]["logvar"]
        probs, binaries = kwargs["encode_vars"]["probs"], kwargs["encode_vars"]["binaries"]
        return a_hat, is_pad_hat, [mu, logvar], probs, binaries, None, None





