from .utils import get_sinusoid_encoding_table, reparametrize

import os

import torch
from torch import nn

import torch.nn.functional as F

import numpy as np
import logging
log = logging.getLogger(__name__)

from termcolor import cprint

import hydra

class DETRVAE(nn.Module):
    """
    DETR VAE model for action prediction
    init pipeline:
    1. _init_transformer: init transformer and get hidden_dim, init query_embed
    2. _init_vae: init vae encoder, vq, latent_dim, cls_embed, encoder_action_proj, encoder_joint_proj
    3. _backbone_init: init backbones for different cameras
    4. _init_proj: init input projection for image and robot state
    5. _init_head: init action and pad heads
    6. _init_additional_pos_embed: init additional position embedding for proprio and latent

    forward pipeline:
    1. _encode: encode qpos, actions, is_pad, vq_sample to get latent_input, probs, binaries, mu, logvar
    2. _encode_image: encode image to get src and pos
    3. _encode_proprio: encode qpos to get proprio_input
    4. _decode_actions: decode actions from src, pos, latent_input, proprio_input
    5. _return_results: return a_hat, is_pad_hat, [mu, logvar], probs, binaries
    """
    def __init__(self, *args,**kwargs):
        
        super().__init__()
        self.num_queries = kwargs["num_queries"]
        self.camera_names = kwargs["camera_names"]

        self.state_dim, self.action_dim = kwargs["state_dim"], kwargs["action_dim"]

        self._init_transformer(*args,**kwargs)

        self._init_vae(*args,**kwargs)
         
        self._backbone_init(*args,**kwargs)

        self._init_proj(*args,**kwargs)

        self._init_head(*args,**kwargs)

        
        self.register_buffer('pos_table',
                             get_sinusoid_encoding_table(1 + 1 + self.num_queries, self.hidden_dim))  # [CLS], qpos, a_seq

        # decoder extra parameters

        self._init_additional_pos_embed(*args,**kwargs)

    def _init_transformer(self, *args, **kwargs):
        """
        - init transformer and get hidden_dim

        - init query_embed
        """
        self.transformer = hydra.utils.instantiate(kwargs["transformer"])
        self.hidden_dim = self.transformer.d_model  # hidden dimension of the transformer
        self.query_embed = nn.Embedding(self.num_queries, self.hidden_dim)


    def _init_head(self, *args, **kwargs):
        """
        - init action and pad heads
        """
        hidden_dim = self.hidden_dim
        self.action_head = nn.Linear(hidden_dim, self.action_dim)
        self.is_pad_head = nn.Linear(hidden_dim, 1)

    def _init_proj(self,*args, **kwargs):
        """
        init input projection for image and robot state
        - input_proj: project image features to hidden_dim
        - input_proj_robot_state: project robot state (qpos) to hidden_dim
        """
        hidden_dim = self.hidden_dim
        state_dim = kwargs["state_dim"]
        self.input_proj = nn.Conv2d(self.backbones[0].num_channels, hidden_dim, kernel_size=1)
        self.input_proj_robot_state = nn.Linear(state_dim, hidden_dim)

    def _init_vae(self,*args, **kwargs):
        """
        init vae
        """
        hidden_dim = self.hidden_dim
        action_dim = kwargs["action_dim"]
        state_dim = kwargs["state_dim"]
        self.latent_dim = 32  # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim)  # extra cls token embedding

        self.encoder_action_proj = nn.Linear(action_dim, hidden_dim)  # project action to embedding
        self.encoder_joint_proj = nn.Linear(state_dim, hidden_dim)  # project qpos to embedding

        self.encoder = hydra.utils.instantiate(kwargs["encoder"])
        self.vq, self.vq_class, self.vq_dim = kwargs["vq"], kwargs["vq_class"], kwargs["vq_dim"]

        log.info(f'Use VQ: {self.vq}, {self.vq_class}, {self.vq_dim}')

        if self.vq:
            self.latent_proj = nn.Linear(hidden_dim, self.vq_class * self.vq_dim)
            self.latent_out_proj = nn.Linear(self.vq_class * self.vq_dim, hidden_dim)
        else:
            self.latent_proj = nn.Linear(hidden_dim, self.latent_dim * 2)  # project hidden state to latent std, var
            self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim)  # project latent sample to embedding

    def _init_additional_pos_embed(self, *args,**kwargs):
        """
        init additional position embedding for proprio and latent
        - additional_pos_embed: learned position embedding for proprio and latent
        """
        hidden_dim = self.hidden_dim
        self.additional_pos_embed = nn.Embedding(2, hidden_dim)  # learned position embedding for proprio and latent

    def _backbone_init(self,*args, **kwargs):
        """
        backbone initialization
        - self.backbones: nn.ModuleList of backbones for each camera
        """
        backbones = kwargs["backbones"]
        camera_names = self.camera_names
        backbone_factory = hydra.utils.instantiate(backbones,_partial_=True)  # instantiate the backbone factory
        backbones = [backbone_factory() for _ in camera_names]
        self.backbones = nn.ModuleList(backbones)

    def _encode(self, *args,**kwargs):
        qpos = kwargs["qpos"]
        actions = kwargs.get("actions", None)
        is_pad = kwargs.get("is_pad", None)
        vq_sample = kwargs.get("vq_sample", None)
        # print('qpos:', qpos[0])
        bs, _ = qpos.shape
        if self.encoder is None:
            latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.float32).to(qpos.device)
            latent_input = self.latent_out_proj(latent_sample)
            probs = binaries = mu = logvar = None
        else:
            # cvae encoder
            is_training = actions is not None  # train or val
            ### Obtain latent z from action sequence
            if is_training:
                # project action sequence to embedding dim, and concat with a CLS token
                action_embed = self.encoder_action_proj(actions)  # (bs, seq, hidden_dim)
                qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
                qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
                cls_embed = self.cls_embed.weight  # (1, hidden_dim)
                cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1)  # (bs, 1, hidden_dim)
                encoder_input = torch.cat([cls_embed, qpos_embed, action_embed], axis=1)  # (bs, seq+1, hidden_dim)
                encoder_input = encoder_input.permute(1, 0, 2)  # (seq+1, bs, hidden_dim)
                # do not mask cls token
                cls_joint_is_pad = torch.full((bs, 2), False).to(qpos.device)  # False: not a padding
                is_pad = torch.cat([cls_joint_is_pad, is_pad], axis=1)  # (bs, seq+1)
                # obtain position embedding
                pos_embed = self.pos_table.clone().detach()
                pos_embed = pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)
                # query model
                encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)
                encoder_output = encoder_output[0]  # take cls output only
                latent_info = self.latent_proj(encoder_output)

                if self.vq:
                    logits = latent_info.reshape([*latent_info.shape[:-1], self.vq_class, self.vq_dim])
                    probs = torch.softmax(logits, dim=-1)
                    binaries = F.one_hot(torch.multinomial(probs.view(-1, self.vq_dim), 1).squeeze(-1),
                                         self.vq_dim).view(-1, self.vq_class, self.vq_dim).float()
                    binaries_flat = binaries.view(-1, self.vq_class * self.vq_dim)
                    probs_flat = probs.view(-1, self.vq_class * self.vq_dim)
                    straigt_through = binaries_flat - probs_flat.detach() + probs_flat
                    latent_input = self.latent_out_proj(straigt_through)
                    mu = logvar = None
                else:
                    probs = binaries = None
                    mu = latent_info[:, :self.latent_dim]
                    logvar = latent_info[:, self.latent_dim:]
                    latent_sample = reparametrize(mu, logvar)
                    latent_input = self.latent_out_proj(latent_sample)

            else:
                mu = logvar = binaries = probs = None
                if self.vq:
                    latent_input = self.latent_out_proj(vq_sample.view(-1, self.vq_class * self.vq_dim))
                else:
                    latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.float32).to(qpos.device)
                    latent_input = self.latent_out_proj(latent_sample)
        return dict(
            latent_input=latent_input,
            probs=probs,
            binaries=binaries,
            mu=mu,
            logvar=logvar
        )

    def _encode_image(self, *args,**kwargs):
        """
        encode images
        - extract features and position embeddings from each camera
        - fold camera dimension into width dimension
        - return dict of (src and pos)
        """

        image = kwargs["image"]


        all_cam_features = []
        all_cam_pos = []


        for cam_id, cam_name in enumerate(self.camera_names):

            features, pos = self.backbones[cam_id](image[:, cam_id])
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
    
    def _decode_actions(self, *args, **kwargs):
        """
        decode action through action head
        - image vars
        - proprio input
        - transformer
        - return dict of (a_hat and is_pad_hat)
        """
        src = kwargs["image_vars"]["src"]
        pos = kwargs["image_vars"]["pos"]

        latent_input = kwargs["encode_vars"]["latent_input"]
        proprio_input = kwargs["proprio_input"]

        hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input,
                            self.additional_pos_embed.weight)[0]
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs)

        return dict(
            a_hat=a_hat,
            is_pad_hat=is_pad_hat
        )
    
    def _return_results(self, *args, **kwargs):
        """
        return results from the model
        """

        a_hat = kwargs["results"]["a_hat"]
        is_pad_hat = kwargs["results"]["is_pad_hat"]
        mu, logvar = kwargs["encode_vars"]["mu"], kwargs["encode_vars"]["logvar"]
        probs, binaries = kwargs["encode_vars"]["probs"], kwargs["encode_vars"]["binaries"]
        return a_hat, is_pad_hat, [mu, logvar], probs, binaries
    
    def _encode_proprio(self, *args,**kwargs):
        """
        encode proprioception (robot state)
        - qpos: robot state
        - return proprio input projected to hidden_dim
        """
        qpos = kwargs["qpos"]
        proprio_input = self.input_proj_robot_state(qpos)
        return proprio_input

    def forward(self, *args, **kwargs):
        encode_vars = self._encode(*args,**kwargs)
        
        image_vars = self._encode_image(*args,**kwargs)

        proprio_input = self._encode_proprio(*args,**kwargs)

        results = self._decode_actions(image_vars=image_vars,proprio_input=proprio_input, encode_vars=encode_vars,*args,**kwargs)
        
        return self._return_results(results=results, encode_vars=encode_vars,*args,**kwargs)








