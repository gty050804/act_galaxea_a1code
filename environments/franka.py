
import numpy as np
import cv2
from omegaconf import DictConfig
from .base import BasicEnv
from .franka_scripts.real_env_franka import RealEnv
from .franka_scripts.sim_env_franka import SimEnv
from hydra.utils import instantiate
from .viser_wrapper import ViserWrapper

class FrankaReal(BasicEnv):
    def __init__(self,
                 detector,
                 mode,
                 init_qpos,
                 *args,**kwargs):
        super().__init__(*args,**kwargs)

        self._detector = instantiate(detector)
        self._mode = mode
        self._init_qpos = init_qpos

        self._E = np.eye(4)
        self._K = np.eye(3)

        self.latent_goal = None 
        self.right_latent_goal = None
        self.left_latent_goal = None
        self.clip_generator = None
        
    
    def _env_init(self, *args, **kwargs):
        return RealEnv(self._mode,self._init_qpos), None
    
    def _env_reset(self, env:RealEnv, *args, **kwargs):

        obs = env.reset()
        self._detector.reset()
        return env, None , obs
    
    
    def _debug_vis(self, obs):

        ViserWrapper.imshow("out",obs["image"]["cam_high_rgb"][:,:,::-1])

    def _get_obs(self, env,obs,infos):
        obs_new = dict()

        rgb = cv2.resize(obs["rgb"], (640,360))

        seg = self._detector.track(rgb,vis=True)
        
        obs_new["image"] = dict(
            cam_high_rgb=rgb,
            cam_high_seg=seg,
            cam_high_depth=obs["depth"],
            cam_high_rgb_ori = obs["rgb"],
        )

        obs_new["qpos"]= obs["qpos"]
        obs_new["Ks"] = self._K
        obs_new["c2ws"] = self._E
        
        if self.latent_goal is not None:
            obs_new["latent_goal"] = self.latent_goal
        elif self.left_latent_goal is not None and self.right_latent_goal is not None:
            obs_new['left_latent_goal'] = self.left_latent_goal
            obs_new['right_latent_goal'] = self.right_latent_goal
        else:
            obs_new["latent_goal"] = None

        obs_new["left_target_maps"] = self.left_targets
        obs_new["right_target_maps"] = self.right_targets

        return obs_new


class FrankaSim(BasicEnv):
    def __init__(self,
                 detector,
                 config_path,
                 *args,**kwargs):
        super().__init__(*args,**kwargs)
        self._config_path = config_path
        self._detector = instantiate(detector)
        self.latent_goal = None
        self.right_latent_goal = None
        self.left_latent_goal = None
        self.clip_generator = None
    
    def _env_init(self, *args, **kwargs):
        return None, None
    
    def _env_reset(self, env, *args, **kwargs):
        env = SimEnv(self._config_path)
        obs = env.reset()
        return env, None , obs
    
    
    def _debug_vis(self, obs):

        ViserWrapper.imshow("out",obs["image"]["cam_high_rgb"][:,:,::-1])
        
    def _get_obs(self, env,obs,infos):
        obs_new = dict()

        seg = self._detector.track(obs["cam_high_seg"])

        obs_new["image"] = dict(
            cam_high_rgb=obs["cam_high_rgb"],
            cam_high_seg=seg,
            cam_high_depth=obs["cam_high_depth"],
            cam_high_rgb_ori = obs["cam_high_rgb"],
        )

        obs_new["qpos"]= obs["qpos"]
        obs_new["Ks"] = obs["cam_high_K"]
        obs_new["c2ws"] = obs["cam_high_c2w"]

        obs_new["qpos"]= obs["qpos"]
        
        if self.latent_goal is not None:
            obs_new["latent_goal"] = self.latent_goal
        elif self.left_latent_goal is not None and self.right_latent_goal is not None:
            # print(self.left_latent_goal,self.right_latent_goal)
            obs_new['left_latent_goal'] = self.left_latent_goal
            obs_new['right_latent_goal'] = self.right_latent_goal
        else:
            obs_new["latent_goal"] = None
        
        obs_new["left_target_maps"] = self.left_targets
        obs_new["right_target_maps"] = self.right_targets
            
        obs_new["Ks"] = obs["cam_high_K"]
        obs_new["c2ws"] = obs["cam_high_c2w"]

        return obs_new

        


