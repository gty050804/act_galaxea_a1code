import torch
from franka_sim.env import PickAndPlaceEnv
from mani_skill.envs import register_env
import numpy as np
import signal

import logging
log = logging.getLogger(__name__)

def fastinv(E):
    E_new = np.eye(4)
    E_new[:3, :3] = E[:3, :3].T
    E_new[:3, 3] = -E[:3, :3].T @ E[:3, 3]
    return E_new

@register_env("SinglePickAndPlaceEnv")
class SinglePickAndPlaceEnv(PickAndPlaceEnv):
    def post_processing(self, obs):
        device = obs["agent"]["qpos"].device
        gripper_limits = self.agent.gripper_limits.to(device) # 1,2,2
        obs_dict = dict()
        obs_dict["qpos"] = obs["agent"]["qpos"][:,self.agent.qpos_joint_indices]

        obs_dict["qpos"][:,7] = torch.clip((obs_dict["qpos"][:,7] -  gripper_limits[:,0,0])/(gripper_limits[:,0,1]-gripper_limits[:,0,0]),0,1)
        obs_dict["qpos"][:,15] = torch.clip((obs_dict["qpos"][:,15] -  gripper_limits[:,1,0])/(gripper_limits[:,1,1]-gripper_limits[:,1,0]),0,1)


        # obs_dict = super().post_processing(obs)
        obs_dict["qpos"] = obs_dict["qpos"].cpu().squeeze(0).numpy()

        if "sensor_data" in obs.keys():
            camera_names = ["cam_high"]
            depth_camera_names = ["cam_high"]
            for cam in camera_names:
                obs_dict[cam+"_rgb"] = obs["sensor_data"][cam]["rgb"]
            
            for cam in depth_camera_names:
                obs_dict[cam+"_depth"] = obs["sensor_data"][cam]["depth"].squeeze(-1)
            K = obs["sensor_param"]["cam_high"]["intrinsic_cv"]
            w2c = obs["sensor_param"]["cam_high"]["extrinsic_cv"]

            obs_dict["cam_high_seg"] = obs["sensor_data"]["cam_high"]["segmentation"].squeeze(-1)


            for cam in camera_names:
                obs_dict[cam+"_rgb"] = obs_dict[cam+"_rgb"].cpu().squeeze(0).squeeze(-1).numpy()
            
            for cam in depth_camera_names:
                obs_dict[cam+"_depth"] = obs_dict[cam+"_depth"].cpu().squeeze(0).squeeze(-1).numpy()

            obs_dict["cam_high_seg"] = obs_dict["cam_high_seg"].cpu().squeeze(0).squeeze(-1).numpy()

            obs_dict["cam_high_K"] = K.cpu().squeeze(0).numpy()
            obs_dict["cam_high_c2w"] = fastinv(w2c.cpu().squeeze(0).numpy())
     
        return obs_dict

class SimEnv:
    def __init__(self, config_path = None):

        import importlib

        if config_path is None:
            cfg = importlib.import_module(f"configs.config_fix_franka_brick").config
        else:
            cfg = importlib.import_module(config_path).config
        
        cfg["env_args"]["num_envs"] = 1

        import gymnasium as gym

        self._pad_mode = cfg.get("pad_mode","full")

        log.info(f"Using pad mode: {self._pad_mode}")

        self._env = gym.make("SinglePickAndPlaceEnv", 
                **cfg["env_args"],
                )
        
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)

        self._end = False
    
    def signal_handler(self, signum, frame):
        self._end = True

    def step(self,action):

        action = torch.from_numpy(action[[0,1,2,3,4,5,6,8,9,10,11,12,13,14,7,15]])[None]


        obs,reward,done,_, info = self._env.step(action)

        if "left" in self._pad_mode:
            obs["qpos"][8:] = 0
        elif "right" in  self._pad_mode:
            obs["qpos"][:8] = 0


        self.old_action = action.clone()
        self._env.render()
        return obs, self._end
    
    def reset(self):
        self._end = False
        obs, _ = self._env.reset(seed=1000)

        if "left" in self._pad_mode:
            obs["qpos"][8:] = 0
        elif "right" in  self._pad_mode:
            obs["qpos"][:8] = 0
        
        return obs
    def close(self):
        self._env.close()