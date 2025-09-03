from .maskclip_onnx import maskclip_onnx
import torch.nn as nn
import os
import torch
from typing import List, Union
from torch import einsum
import numpy as np

import logging
log = logging.getLogger(__name__)

class MaskCLIPFeaturizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.model, self.preprocess = maskclip_onnx.clip.load(
            "ViT-B/32",
            download_root="agents/clip_modules/"
        )
        self.model.eval()
        self.patch_size = self.model.visual.patch_size
        print(f"Using CLIP model, patch_size: {self.patch_size}")

    def forward(self, img):
        b, _, input_size_h, input_size_w = img.shape
        patch_h = input_size_h // self.patch_size
        patch_w = input_size_w // self.patch_size
        features = self.model.get_patch_encodings(img).to(torch.float32)
        return features.reshape(b, patch_h, patch_w, -1).permute(0, 3, 1, 2)
    

class clip_text_encoder:
    def __init__(self, clip_model_name: str, device: Union[str, torch.device]):
        self.clip_model_name = clip_model_name
        self.device = device
        self.clip, _ = maskclip_onnx.clip.load(self.clip_model_name,device=device,download_root="dataset/clip_modules")
        self.clip.eval()

    @torch.inference_mode
    def get_text_token(self, text_list: List[str]):
        """Compute CLIP embeddings based on queries and update state"""
        tokens = maskclip_onnx.clip.tokenize(text_list).to(self.device)
        embed = self.clip.encode_text(tokens).float()
        # embed /= embed.norm(dim=-1, keepdim=True)
        return embed 
    @torch.inference_mode
    def get_text_embed_from_tokens(self, tokens: torch.Tensor):
        """Compute CLIP embeddings based on queries and update state"""
        embed = self.clip.encode_text(tokens.to(self.device)).float()
        # embed /= embed.norm(dim=-1, keepdim=True)
        return embed

#############
# clip_model = MaskCLIPFeaturizer()
# import PIL.Image as Image



# raw_input_image = raw_transform(Image.fromarray(image)) ### TODO
# whole_image_feature = clip_model(raw_input_image[None].cuda())[0]
# clip_feat_shape = whole_image_feature.shape[0]

# # Interpolate CLIP features to image size
# resized_clip_feat_map_bchw = torch.nn.functional.interpolate(whole_image_feature.unsqueeze(0).float(),
#                                                         size=(object_H, object_W),
#                                                         mode='bilinear',
#                                                         align_corners=False)
###############

class clip_segmenter:
    def __init__(self, canonical_words=['object', 'things'],
                 clip_device='cpu') -> None:
        self.device = clip_device

        self.clip_text_encoder = clip_text_encoder("ViT-L/14@336px", self.device)

        self.canonical_words = canonical_words

        # Convert 1x1 conv into a shallow MLP
        # TODO(roger): this should be done in the model definition of feat decoder
        #              otherwise, if a model definition changes, this will break
        # weight_dict = conv_feat_decoder.state_dict()

        # self.fc = torch.nn.utils.weight_norm(torch.nn.Linear(32, 256))
        # self.clip_fc = torch.nn.utils.weight_norm(torch.nn.Linear(256, 768))
        
        # self.fc.weight_g = torch.nn.Parameter(weight_dict['conv1.weight_g'][:,:,0,0])
        # self.fc.weight_v = torch.nn.Parameter(weight_dict['conv1.weight_v'][:,:,0,0])
        # self.fc.bias = torch.nn.Parameter(weight_dict['conv1.bias'])

        # self.clip_fc.weight_g = torch.nn.Parameter(weight_dict['clip_conv1.weight_g'][:,:,0,0])
        # self.clip_fc.weight_v = torch.nn.Parameter(weight_dict['clip_conv1.weight_v'][:,:,0,0])
        # self.clip_fc.bias = torch.nn.Parameter(weight_dict['clip_conv1.bias'])

        # self.fc.to(self.device)
        # self.clip_fc.to(self.device)
    
    @torch.no_grad()
    def get_text_embeddings(self, texts):
        """
        Get CLIP embeddings for a list of texts.
        """
        return self.clip_text_encoder.get_text_token(texts)
    
    # def decoder_infer(self, x, level="object"):
    #     assert level in ["object", "part"]
    #     with torch.no_grad():
    #         x = self.fc(x)
    #         x = torch.nn.functional.relu(x)

    #         x = self.clip_fc(x)

    #         return x
    
    def compute_similarity_on_downsampled(self, positive_text_query, negative_text_query=[], sample_size=2**15, level="object", threshold=0.5, feature=None):
        """
        Computer normalized similarity of gaussians using one word w.r.t. canonical words.

        This only provide a very rough localization of the object, which can be used to trim down the search space.
        """
        if isinstance(positive_text_query, str):
            positive_text_query = [positive_text_query]
        if isinstance(negative_text_query, str):
            negative_text_query = [negative_text_query]
        
        if feature is None:
            feature = self.gaussians.get_distill_features

        word_list = self.canonical_words.copy() + negative_text_query + positive_text_query
        viz_category_idx = len(word_list) - 1
        text_features_mc = self.get_text_embeddings(word_list)

        # Downsample features
        sample_idx = np.random.choice(feature.shape[0], sample_size, replace=False)
        with torch.no_grad():
            chunk = feature[sample_idx].to(self.device)
            chunk_feature_nc = self.decoder_infer(chunk, level)
            chunk_feature_nc = chunk_feature_nc / (chunk_feature_nc.norm(dim=1, keepdim=True) + 1e-6)
            similarity_nm = einsum(chunk_feature_nc.float(), text_features_mc.float(), 'n c, m c -> n m')

        similarity_nm = similarity_nm / 0.05
        normalized_sim = similarity_nm.softmax(dim=1)[:, -len(positive_text_query):].sum(dim=1)

        assert torch.isnan(normalized_sim).sum() == 0

        normalized_sim = normalized_sim.float().cpu().numpy().flatten()
        normalized_sim -= normalized_sim.min()
        normalized_sim /= normalized_sim.max()
        selected_obj_idx = normalized_sim > threshold

        return selected_obj_idx, sample_idx

    def compute_similarity_one(self, positive_text_query, eps=1e-6, chunk_size=2**14, level="object", feature=None):
        """
        Computer normalized similarity of gaussians using one word w.r.t. canonical words
        """
        if isinstance(positive_text_query, str):
            positive_text_query = [positive_text_query]

        if feature is None:
            feature = self.gaussians.get_distill_features
        word_list = self.canonical_words.copy() + positive_text_query
        viz_category_idx = len(word_list) - 1
        text_features_mc = self.get_text_embeddings(word_list)

        num_trunks = int(np.ceil(feature.shape[0] / chunk_size))
        similarity_nm = []
        for i in range(num_trunks):
            chunk = feature[i*chunk_size:(i+1)*chunk_size].to(self.device)
            chunk_feature_nc = self.decoder_infer(chunk, level)
            chunk_feature_nc = chunk_feature_nc / (chunk_feature_nc.norm(dim=1, keepdim=True) + eps)
            similarity_nm.append(einsum(chunk_feature_nc.float(), text_features_mc.float(), 'n c, m c -> n m'))
            
        similarity_nm = torch.cat(similarity_nm, dim=0)

        similarity_nm = similarity_nm / 0.05
        normalized_sim = similarity_nm.softmax(dim=1)[:, -len(positive_text_query):].sum(dim=1)

        assert torch.isnan(normalized_sim).sum() == 0

        normalized_sim = normalized_sim.float().cpu().numpy().flatten()
        normalized_sim -= normalized_sim.min()
        normalized_sim /= normalized_sim.max()

        return normalized_sim


if __name__ == "__main__":
    # Example usage
    clip_segmenter_instance = clip_text_encoder("ViT-B/32","cuda")
    embed = clip_segmenter_instance.get_text_token(["a cat"])
    print(embed.shape)  # Should print: torch.Size([2, 512])