from cutie.inference.inference_core import InferenceCore
from cutie.utils.get_default_model import get_default_model,get_default_model_cfg
from torchvision.transforms.functional import to_tensor
import numpy as np
import torch
from hydra import initialize, compose
from omegaconf import DictConfig

class CutieWrapper:
    def __init__(self,**cfgs):
        # initialize(version_base='1.3.2', config_path="cutie", job_name="eval_config")
        # cfg = compose(config_name="eval_config")

        cfgs = DictConfig(cfgs)

        cutie = get_default_model_cfg(cfgs)

        self.processor = InferenceCore(cutie, cfg=cutie.cfg)

        self.processor.max_internal_size = 480

        self._objects = []
    
    def reset(self):
        if len(self._objects) > 0:
            self.processor.delete_objects(self._objects)
        self._objects = []
        self.processor.clear_memory()
    
    def delete_objects(self,objects):
        if not isinstance(objects,list): objects = [objects]
        self.processor.delete_objects(objects)
    
    @torch.inference_mode()
    @torch.cuda.amp.autocast()
    def track_new_objects(self,frame,mask):
        image = to_tensor(frame).cuda().float()
        objects = np.unique(np.asarray(mask)) + len(self._objects)

        mask = mask.astype(np.int_)
        mask[mask==1] = 1 + len(self._objects)

        objects = objects[objects != 0].tolist()

        self._objects += objects

        mask = torch.from_numpy(np.array(mask)).cuda()

        output_prob = self.processor.step(image, mask, objects=objects)

        mask_new = self.processor.output_prob_to_mask(output_prob)

        return mask_new

    
    @torch.inference_mode()
    @torch.cuda.amp.autocast()
    def track(self,frame):

        image = to_tensor(frame).cuda().float()

        output_prob = self.processor.step(image)

        mask_new = self.processor.output_prob_to_mask(output_prob)
        
        return mask_new