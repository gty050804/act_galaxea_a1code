import os
import hydra
import numpy as np
import torch
class ClipImageProcessor:
    def __init__(self, clip_generator):
        self.clip_generator = clip_generator
        self._object_clip_features_cache = dict()

    @torch.inference_mode
    def __call__(self,seg, object_map):
        from environments.viser_wrapper import ViserWrapper
        ViserWrapper.imshow("seg", (seg/seg.max()*255).astype(np.uint8))
        if len(object_map) > 0:
            
            coords_mask_list = []
            feats_mask_list = []
            for segid, object_name in object_map.items():
                coords = np.stack(np.where(seg==segid),axis=-1).astype(np.int32)
                N = coords.shape[0]
                coords_mask_list.append(coords)
                if object_name not in self._object_clip_features_cache:
                    feature = self.clip_generator.get_text_token([object_name])[0]
                    self._object_clip_features_cache[object_name] = feature
                else:
                    feature = self._object_clip_features_cache[object_name]
                feats = feature.unsqueeze(0).repeat(N,1).cpu().float().numpy()
                feats_mask_list.append(feats)

            input_coords_list = [np.concatenate(coords_mask_list,axis=0)]
            input_feats_list = [np.concatenate(feats_mask_list,axis=0)]
        else:
            input_coords_list = [np.zeros((0, 2), dtype=np.int32)]  # coords
            input_feats_list = [np.zeros((0, 512), dtype=np.float32)]  # feats

        import MinkowskiEngine as ME

        coords_batch, feats_batch = ME.utils.sparse_collate(input_coords_list, input_feats_list)
        coords_batch = coords_batch.cuda()
        feats_batch = feats_batch.cuda()

        return dict(
            input_coords_list=coords_batch,
            input_feats_list=feats_batch
        )