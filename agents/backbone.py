# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Backbone modules.
"""
from collections import OrderedDict

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter
from typing import Dict, List
from .utils import NestedTensor
import hydra

class FrozenBatchNorm2d(torch.nn.Module):
    """
    BatchNorm2d where the batch statistics and the affine parameters are fixed.

    Copy-paste from torchvision.misc.ops with added eps before rqsrt,
    without which any other policy_models than torchvision.policy_models.resnet[18,34,50,101]
    produce nans.
    """

    def __init__(self, n):
        super(FrozenBatchNorm2d, self).__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        num_batches_tracked_key = prefix + 'num_batches_tracked'
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        super(FrozenBatchNorm2d, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):
        # move reshapes to the beginning
        # to make it fuser-friendly
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = 1e-5
        scale = w * (rv + eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


class BackboneBase(nn.Module):

    def __init__(self, backbone: nn.Module, train_backbone: bool, num_channels: int, return_interm_layers: bool):
        super().__init__()
        # for name, parameter in backbone.named_parameters(): # only train later layers # TODO do we want this?
        #     if not train_backbone or 'layer2' not in name and 'layer3' not in name and 'layer4' not in name:
        #         parameter.requires_grad_(False)
        if return_interm_layers:
            return_layers = {"layer1": "0", "layer2": "1", "layer3": "2", "layer4": "3"}
        else:
            return_layers = {'layer4': "0"}
        self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)
        self.num_channels = num_channels

    def forward(self, tensor):
        xs = self.body(tensor)
        return xs
        # out: Dict[str, NestedTensor] = {}
        # for name, x in xs.items():
        #     m = tensor_list.mask
        #     assert m is not None
        #     mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
        #     out[name] = NestedTensor(x, mask)
        # return out


# from .modules import SpatialSoftmax
from .resnet import ResNet,get_resnet,get_resnet_mask

class Backbone(BackboneBase):
    """ResNet backbone with frozen BatchNorm."""

    def __init__(self, name: str,
                 train_backbone: bool,
                 return_interm_layers: bool,
                 dilation: bool):
        # backbone = getattr(torchvision.models, name)(
        #     replace_stride_with_dilation=[False, False, dilation],
        #     pretrained=is_main_process(),
        #     norm_layer=FrozenBatchNorm2d)  # pretrained # TODO do we want frozen batch_norm??
        backbone = get_resnet(replace_stride_with_dilation=[False, False, dilation],
                          pretrained=True,
                          norm_layer=FrozenBatchNorm2d,#nn.BatchNorm2d,
                          use_pretrained_layer=[1,2,3,4])
        num_channels = 512 if name in ('resnet18', 'resnet34') else 2048
        super().__init__(backbone, train_backbone, num_channels, return_interm_layers)


class BackboneBBOX(nn.Module):
    """ResNet backbone with frozen BatchNorm."""

    def __init__(self,in_dim, out_dim):
        super().__init__()
        self._mlp = nn.Sequential(
            nn.Linear(in_dim,128,bias=False),
            nn.LayerNorm(128),
            nn.LeakyReLU(),
            nn.Linear(128,256,bias=False),
            nn.LayerNorm(256),
            nn.LeakyReLU(),
            nn.Linear(256,out_dim)
        )
        self.num_channels = out_dim
        
    
    def forward(self,x):
        return self._mlp(x)


from .utils import get_rays
from einops import rearrange
def get_ray_embedding(Ks, c2ws, h, w):
    """
    Get rays_o and rays_d from input Ks and c2ws.
    
    input_Ks: (B, 3, 3)
    input_c2ws: (B, 4, 4)
    """
    input_Ks = Ks
    input_c2ws = c2ws
    # The original Ks are scaled by the image size.
    input_Ks[:, 0] = input_Ks[:, 0] * w
    input_Ks[:, 1] = input_Ks[:, 1] * h
    B = input_Ks.shape[0]
    rays_o, rays_d = [], []
    for b in range(B):
        rays_o_b, rays_d_b = get_rays(input_c2ws[b], h, w, input_Ks[b, 0, 0])
        rays_o.append(rays_o_b)
        rays_d.append(rays_d_b)
    rays_o = torch.stack(rays_o)
    rays_d = torch.stack(rays_d)
    ray_embedding = torch.cat([
        rays_d, torch.cross(rays_o, rays_d, dim=-1)], dim=-1)
    return rearrange(ray_embedding, 'b (h w) c -> b c h w', h=h, w=w)

class BackboneMask(BackboneBase):
    """ResNet backbone with frozen BatchNorm."""

    def __init__(self, name: str,
                 train_backbone: bool,
                 return_interm_layers: bool,
                 dilation: bool):

        backbone = get_resnet_mask(replace_stride_with_dilation=[False, False, dilation],
                                pretrained=True,
                                norm_layer=nn.BatchNorm2d,
                                use_pretrained_layer=[1, 2, 3, 4])
        num_channels = 512 #if name in ('resnet18', 'resnet34') else 2048
        super().__init__(backbone, train_backbone, num_channels, return_interm_layers)
    




class BackboneMaskRay(BackboneMask):
    """ResNet backbone with frozen BatchNorm."""

    def __init__(self, name: str,
                 train_backbone: bool,
                 return_interm_layers: bool,
                 dilation: bool):

        super().__init__(name,train_backbone,return_interm_layers,dilation)
        self.patch_embedded = nn.Conv2d(in_channels=6,
                                        out_channels=self.num_channels,
                                        kernel_size=(32,32),
                                        padding=(24,0),
                                        stride=32,
                                        bias=False)


    def forward(self,tensor,*args, **kwargs):
        b,c,h,w = tensor.shape
        xs = super().forward(tensor)
        rays = get_ray_embedding(h=h,w=w,*args,**kwargs)
        rays = self.patch_embedded(rays) # B,C,h,w
        xs['0'] = xs['0'] + rays # fusion
        return xs


class Backbone3D(nn.Module):
    """Encoder for Pointcloud
    """

    def __init__(self,input_dim=3,output_dim=512):
        super().__init__()
        from .policy3d.tokenizer import Sparse3DEncoder
        self.encoder = Sparse3DEncoder(input_dim,output_dim)
        self.num_channels = output_dim
        

    def forward(self, x,batch_size=24):
        tokens,pos, mask = self.encoder(x,batch_size=batch_size)
        return [[tokens,mask]],[pos]
    
class Backbone2DMaskSparse(nn.Module):
    """Encoder for Pointcloud
    """

    def __init__(self,input_dim=3,output_dim=512):
        super().__init__()
        from .policy3d.tokenizer2D import Sparse2DEncoder
        self.encoder = Sparse2DEncoder(input_dim,output_dim)
        self.num_channels = output_dim
        

    def forward(self, x,batch_size=24):
        tokens,pos, mask = self.encoder(x,batch_size=batch_size)
        return [[tokens,mask]],[pos]


from torch.nn.parameter import Parameter
import numpy as np
class BackboneSpatialSoftmax(nn.Module):
    def __init__(self, resnet, temperature=None):
        super().__init__()
        # TODO: 自带一个resnet

        self.resnet = resnet

        if temperature:
            self.temperature = Parameter(torch.ones(1)*temperature)
        else:
            self.temperature = 1.

    def forward(self, tensor):

        feature = self.resnet(tensor)['0'] # B,C,H,W

        b,c,height,width = feature.shape

        pos_x, pos_y = np.meshgrid(np.linspace(-1., 1., height),np.linspace(-1., 1., width))


        pos_x = torch.from_numpy(pos_x.reshape(height*width)).float().to(tensor.device)
        pos_y = torch.from_numpy(pos_y.reshape(height*width)).float().to(tensor.device)
        feature = feature.reshape(b*c,height*width) # feature.flatten(-2,-1)

        softmax_attention = F.softmax(feature/self.temperature, dim=-1)
        expected_x = torch.sum(pos_x*softmax_attention, dim=1, keepdim=True) # b*c,1
        expected_y = torch.sum(pos_y*softmax_attention, dim=1, keepdim=True)
        expected_xy = torch.cat([expected_x, expected_y], 1) # b*c,2
        feature_keypoints = expected_xy.view(b,c*2) # B,C*2

        return feature_keypoints

from omegaconf import DictConfig
class Joiner(nn.Sequential):
    def __init__(self, backbone, position_embedding, temporal=False):
        self.temporal = temporal
        if isinstance(backbone, DictConfig):
            backbone = hydra.utils.instantiate(backbone)
        else:
            backbone = backbone
        position_embedding = hydra.utils.instantiate(position_embedding)
        super().__init__(backbone, position_embedding)

        self.num_channels = backbone.num_channels

    def forward(self, tensor_list: NestedTensor, T=None,*args,**kwargs):
        xs = self[0](tensor_list,*args,**kwargs)
        out: List[NestedTensor] = []

        pos = []
        for name, x in xs.items():
            if self.temporal:
                N, C, H, W = x.shape
                bb_out = x.reshape(N // T, T, C, H * W).permute(0, 2, 1, 3)  # B,C,T,N
                out.append(bb_out)  # B,C,T,N
                # position encoding
                pos.append(self[1](x.reshape(N // T, T, C, H, W).permute(0, 2, 1, 3, 4)).to(x.dtype))  # B,C,T,N
            else:
                out.append(x)  # B,C,H,W
                # position encoding
                pos.append(self[1](x).to(x.dtype))

        return out, pos




# def build_backbone(args):
#     position_embedding = #build_position_encoding(args)
#     train_backbone = args.lr_backbone > 0
#     return_interm_layers = args.masks
#     temporal = "temporal" in args.policy_class
#     backbone = Backbone(args.backbone, train_backbone, return_interm_layers, args.dilation)

#     model = Joiner(backbone, position_embedding, temporal)
#     model.num_channels = backbone.num_channels
#     return model
