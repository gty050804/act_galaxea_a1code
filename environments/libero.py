
import numpy as np
import mujoco

from libero.libero import benchmark
from robosuite.utils.camera_utils import get_real_depth_map,get_camera_segmentation, get_camera_intrinsic_matrix
from libero.libero.envs import OffScreenRenderEnv
import xml.etree.ElementTree as ET
import cv2
from omegaconf import DictConfig
from .base import BasicEnv



class LiberoSim(BasicEnv):
    def __init__(self,
                 task_suite,
                 low_dim,
                 *args,**kwargs):
        super().__init__(*args,**kwargs)

        self._task_suite = benchmark.get_benchmark_dict()[task_suite]()

        if task_suite == "libero_90":
            num_tasks = 90
        else:
            num_tasks = 10

        self._num_tasks = num_tasks 

        self._low_dim = low_dim
        
        self._low_dim_map = {
            "eef_quat":"robot0_eef_quat",
            "eef_pos":"robot0_eef_pos",
            "gripper_states":"robot0_gripper_qpos",
            "joint_states":"robot0_joint_pos"
        }
        self._camera_map = {
            "agentview_image": 'agentview_rgb',
            "robot0_eye_in_hand_image": 'eye_in_hand_rgb',
        }

        # self.success_rate = 0
    
    def _env_reset(self, context, seed=None, *args, **kwargs):

        task_bddl_file = self._task_suite.get_task_bddl_file_path(2)#context // self.num_episode)

        init_states = self._task_suite.get_task_init_states(2)#context // self.num_episode)

        env_args = {
                "bddl_file_name": task_bddl_file,
                "camera_heights": 128,
                "camera_widths": 128
            }

        env = OffScreenRenderEnv(**env_args)
        def process_xml(xml):
            root = ET.fromstring(xml)

            visual_element = ET.Element('visual')
            quality_element = ET.SubElement(visual_element, 'quality', {'offsamples': '0'})

            root.insert(0, visual_element)

            return ET.tostring(root)
            
        env.env.set_xml_processor(process_xml) # prevent the edge of the segmentation, see https://mujoco.readthedocs.io/en/stable/XMLreference.html#visual-quality
        
        K = get_camera_intrinsic_matrix(env.sim,"agentview",480,640)

        names =  [mujoco.mj_id2name(env.env.sim.model._model, mujoco.mjtObj.mjOBJ_GEOM, i) 
                for i in range(env.env.sim.model.ngeom)]
        
        infos = dict(
            K = K,
            names = names,
        )
    
        if seed is not None:
            env.seed(seed)
        env.reset()
        env.sim.model.site_size[:, :] = 1.0e-8  # prevent site effect on the segmentations

        obs = env.set_init_state(init_state=init_states[context % self.num_episode])
        
        dummy = np.zeros(7)
        dummy[-1] = -1.0  # set the last action to -1 to open the gripper

        for _ in range(5):
            obs, _, _, _ = env.step(dummy)
        
        return env, infos, obs
    
    
    def _debug_vis(self, obs):

        # depth = obs["robot0_eye_in_hand_depth"][:,:,0]
        # cv2.imshow("out", cv2.applyColorMap((depth/depth.max()*255).astype(np.uint8),cv2.COLORMAP_JET))

        cv2.imshow("agentview_rgb", cv2.resize(obs["image"]["agentview_rgb"][::-1,:,::-1], (640, 480)))
        cv2.waitKey(1)
    
    def _get_obs(self, env,obs,infos):
        obs_new = dict()
        obs_new["image"] = dict()
        for key,new_im in obs.items():
            if key in self._camera_map.keys():

                obs_new["image"][self._camera_map[key]] = new_im

            # if "depth" in key:
            #     new_im = get_real_depth_map(env.env.sim,new_im)[::-1]
            #     if "eye_in_hand" in key:
            #         new_im[obs[key]<0.005] = 0.
            #         new_im[obs[key]>0.106] = 0.
            

        # essential infos
        obs_new["names"] = infos["names"]
        obs_new["K"] = infos["K"]

        # obs["targets"] = self._cfgs["target"]

        obs_new["qpos"]= np.concatenate([obs[self._low_dim_map[low_dim]] for low_dim in self._low_dim])

        return obs_new


