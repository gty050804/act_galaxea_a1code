import os
import numpy as np

class Detector:
    def __init__(self,**cfgs):

        self._classes = cfgs["targets"] # dict

    def reset(self):
        pass


    def track(self,seg):
        
        h,w = seg.shape[:2]

        mask_new = np.zeros((h,w))

        for key, value in self._classes.items():    
            mask_new[seg == key] = value
        
        return mask_new
    


        