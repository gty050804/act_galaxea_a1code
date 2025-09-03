import torch
import numpy as np
import time
import signal

try:
    import rospy
except:
    pass

class RealEnv:
    def __init__(self, mode, init_qpos):
        
        rospy.init_node("Franka_control")

        from .joint_impedance_control import Franka3
        from .camera import Camera
        
        self.env = Franka3(init_node=False)

        self._mode = mode

        if self._mode == "left":
            self._left = True
            self._right = False
        elif self._mode == "right":
            self._left = False
            self._right = True
        elif self._mode == "dual":
            self._left = True
            self._right = True
        else:
            raise NotImplementedError(f"Mode {self._mode} is not implemented. Choose from 'left', 'right', or 'dual'.")

        self._camera = Camera()

        _reset_joint_positions = dict(
            origin=[
                0, np.pi / 8, 0,  -np.pi * 5 / 8, 0, np.pi * 3 / 4, np.pi / 4,
                0, np.pi / 8, 0,  -np.pi * 5 / 8, 0, np.pi * 3 / 4, np.pi / 4,
            ],
             right_cabinet = [          0, np.pi / 8, 0,  -np.pi * 5 / 8, 0, np.pi * 3 / 4, np.pi / 4,
                             0.96670472 , 0.34978048 ,-1.35378408, -1.94621112 , 1.22348568 , 1.98294683 , 0.04542122],
        )

        self._left_open = True
        self._right_open = True


        self._reset_joint_positions = _reset_joint_positions[init_qpos]

        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)

        self._end = False
    
    def signal_handler(self, signum, frame):
        self._end = True

    def step(self,action):

        self.env.step(action,self._left, self._right)

        left_gripper_width = (action[7] + 1) / 2 # 0 - 1
        right_gripper_width = (action[15] + 1) / 2

        to_close_left = False
        to_close_right = False
        to_open_left = False
        to_open_right = False

        
        if self._left and self._left_open and left_gripper_width < 0.2:
            to_close_left = self._left
            self._left_open = False
        if self._left and not self._left_open and left_gripper_width > 0.8:
            to_open_left = self._left
            self._left_open = True
        if self._right and self._right_open and right_gripper_width < 0.2:
            to_close_right = self._right
            self._right_open = False
        if self._right and not self._right_open and right_gripper_width > 0.8:
            to_open_right = self._right
            self._right_open = True
        
        if to_close_left or to_close_right:
            self.env.grasp(to_close_left, to_close_right)
        if to_open_left or to_open_right:
            self.env.open(to_open_left, to_open_right)


        
        return self._get_obs(), self._end
    
    def _get_obs(self):
        
        
        while True:
            flag, data = self._camera.read()
            if flag:
                break
            time.sleep(0.01)
        rgb, depth, K = data
        qpos = self.env.qpos

        return dict(
            rgb=rgb,
            depth=depth,
            K=K,
            qpos=qpos
        )
    
    def reset(self):
        self.env.open(self._left, self._right)
        self.env.reset(self._reset_joint_positions,False,self._left, self._right)
        self._end = False
        rospy.loginfo("reset done")
        return self._get_obs()
    
    def close(self):
        pass