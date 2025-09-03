import os
BOX_TRESHOLD = 0.3
TEXT_TRESHOLD = 0.25
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from groundingdino.util.inference import load_model, load_image, predict, annotate
from mobile_sam import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
import torchvision.transforms as T
from PIL import Image

import numpy as np
from .online_cutie_wrapper import CutieWrapper

import cv2
import torch
from torchvision.ops import box_convert
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate

class Detector:
    def __init__(self,**cfgs):
        cfgs = DictConfig(cfgs)
        self._detector = load_model(cfgs.dino_model, cfgs.dino_weights)
        sam_checkpoint = cfgs.sam_weights
        model_type = "vit_t"

        device = "cuda" if torch.cuda.is_available() else "cpu"

        sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        sam.to(device=device)
        sam.eval()
        self._segmentor = SamPredictor(sam)
        self._tracker = instantiate(cfgs.tracker) #CutieWrapper()
        self._init = False
        self._transform = T.Compose(
            [
                T.Resize([800]),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

        self._classes = cfgs.targets

        
    
    def reset(self):
        self._tracker.reset()
        self._init = False
        # print(classes)
        # if classes is None:
        #     classes = ["chemistry tube rack","white chemistry test tube"]

        self._prompt = ' . '.join(self._classes) + " ."
        print("classes: ", self._prompt)
        
    
    def track(self,im,vis=False):
        if not self._init:
            image = Image.fromarray(im)
            image = self._transform(image)

            boxes, logits, phrases = predict(
                model=self._detector,
                image=image,
                caption=self._prompt,
                box_threshold=BOX_TRESHOLD,
                text_threshold=TEXT_TRESHOLD
            )

            targets = {}

            for phrase in self._classes:
                phrase_mask = np.asarray(phrases) == phrase
                ids = np.where(phrase_mask)[0]
                if len(ids) > 0:
                    id = np.argmax(logits.cpu().numpy()[phrase_mask]) # 根据logits的值选择最可能的id
                    targets[phrase] = ids[id]

            h, w, _ = im.shape
            boxes = boxes * torch.Tensor([w, h, w, h])
            xyxy = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy()

            self._segmentor.set_image(im,"RGB")
            masks = {}
            for key, id in targets.items():
                bbx = xyxy[id]
                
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
    
if __name__ == "__main__":

    import rospy

    import argparse

    # parser = argparse.ArgumentParser()

    # parser.add_argument("--targets", type=str, default="chemistry tube rack")

    # args = parser.parse_args()

    rospy.init_node("object_detector")

    from franka_scripts.camera import Camera

    cam = Camera()

    rate = rospy.Rate(30)

    detector = Detector()
    

    while not rospy.is_shutdown():
        flag, data = cam.read()
        if not flag:
            rate.sleep()
            continue
        rgb,depth,K = data

        

        cv2.imshow("out",rgb)
        key = cv2.waitKey(1)

        if key == ord('q'):
            break
        elif key == ord('s'):
            detector.reset(classes=input("detect:").split(','))

            detector.track(rgb,vis=True)

        rate.sleep()

        