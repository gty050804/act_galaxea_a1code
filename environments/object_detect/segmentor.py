import os
from mobile_sam import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor

import numpy as np
from .online_cutie_wrapper import CutieWrapper

import cv2
import torch
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate

class Detector:
    def __init__(self,**cfgs):
        cfgs = DictConfig(cfgs)
        # self._detector = load_model(cfgs.dino_model, cfgs.dino_weights)
        sam_checkpoint = cfgs.sam_weights
        model_type = "vit_t"

        device = "cuda" if torch.cuda.is_available() else "cpu"

        sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        sam.to(device=device)
        sam.eval()
        self._segmentor = SamPredictor(sam)
        self._tracker = instantiate(cfgs.tracker) #CutieWrapper()
        self._init = False
        # self._classes = cfgs.targets

        
    
    def reset(self):
        self._tracker.reset()
        self._init = False
        
    
    def track(self,im,targets=None, vis=False):
        if not self._init:

            h, w, _ = im.shape

            self._segmentor.set_image(im,"RGB")
            masks = {}
            for key, xyxy in targets.items():
                bbx = xyxy
                
                mask, _,_ = self._segmentor.predict(None,None,
                                box=bbx,multimask_output=False)
                masks[key] = mask[0]

                if vis:
                    canvas = im[:,:,::-1].copy()
                
                    cv2.rectangle(canvas,(int(bbx[0]),int(bbx[1])),(int(bbx[2]),int(bbx[3])),(0,255,0),2)
                    cv2.putText(canvas,key,(int(bbx[0]),int(bbx[1])),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
                    # visualize the mask
                    mask = np.zeros((h,w),np.uint8)
                    mask[masks[key]] = 255
                    mask = cv2.resize(mask,(w,h))
                    mask = cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR)
                    # mask = cv2.addWeighted(canvas,0.5,mask,0.5,0)
                    canvas = cv2.addWeighted(canvas,0.5,mask,0.5,0)
                    cv2.imshow("out",canvas)
                    cv2.waitKey(0)
            mask_full = np.zeros((h,w),np.int_)
            objectid = 0
            object_names = []

            # 不同物体赋值不同，如1,2,3,4...
            for key, mask in masks.items():
                objectid += 1
                object_names.append(key)
                mask_full[mask] = objectid
            
            mask_new = self._tracker.track_new_objects(im,mask_full)

            mask_new = mask_new.cpu().numpy()
            self._init = True

        else:
            mask_new = self._tracker.track(im)

            mask_new = mask_new.cpu().numpy()
        
        return mask_new
    
