"""Example script for using joint impedance control."""
import time
import numpy as np


import rospy
from sensor_msgs.msg import JointState
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from .interface.srv import solvePTP

from scipy.spatial.transform import Rotation
# import imc_interface_py as imc
from std_msgs.msg import Float64MultiArray

import logging
log = logging.getLogger(__name__)

class Franka3:
    def __init__(self,init_node = True):

        if init_node:
            rospy.init_node("Franka_control")

        self.first = True
        self.last_q = None
        rospy.Subscriber("/franka/joint_states",JointState,self._callback)
        rospy.Subscriber("/franka/gripper_states",JointState,self._callback_gripper)

        self.pub = rospy.Publisher("/franka/servoToJoint",JointState)

    
    def _callback(self,msg:JointState):
        self.last_q = np.asarray(msg.position)
    
    def _callback_gripper(self,msg:JointState):
        
        self.last_gripper = np.asarray(msg.position)

    def reset(self,target=None,lift=True, left=False,right=False):


        reset_joint_positions = target.tolist() if isinstance(target, np.ndarray) else target

        rospy.wait_for_service('/franka/solvePTP')


        if lift:
            from environments.franka_scripts.franka_pytorch import FrankaPytorch
            franka_ik = FrankaPytorch("chassis_link")

            gripper2base_left, gripper2base_right = franka_ik.fk(qpos_left=self.qpos[:7],qpos_right=self.qpos[8:15])

            lift_pose = gripper2base_left.copy()
            lift_pose[2, 3] += 0.1

            lift_pose_right = gripper2base_right.copy()
            lift_pose_right[2, 3] += 0.1

            lift_qpos, lift_qpos_right = franka_ik.solve_ik(lift_pose,lift_pose_right,
                                                    cur_qpos_left=self.qpos[:7],
                                                    cur_qpos_right=self.qpos[8:15])


            try:
                solveptp = rospy.ServiceProxy('/franka/solvePTP', solvePTP)
                action = np.zeros(22)
                action[:1] = left
                action[1:8] = lift_qpos
                action[11:12] = right
                action[12:19] = lift_qpos_right
                response = solveptp(action.tolist())
                while response.success:
                    time.sleep(0.01)
                    break
            except rospy.ServiceException as e:
                rospy.logerr(f"lift failed: {e}")

        solveptp = rospy.ServiceProxy('/franka/solvePTP', solvePTP)
        action = np.zeros(22,dtype=np.float32)
        action[:1] = left
        action[1:8] = reset_joint_positions[:7]
        action[11:12] = right
        action[12:19] = reset_joint_positions[7:]
        response = solveptp(action.tolist())

        rospy.loginfo("ptp success")

        return response.success

        
        # self.open()


    def close(self):
        self._robot_interface.close()
    def step(self, raw_action,left,right):

        action = np.zeros(22,dtype=np.float32)
        action[:1] = left
        action[1:8] = raw_action[:7]
        action[11:12] = right
        action[12:19] = raw_action[8:15]
        action = np.asarray(action)
        msg = JointState()
        msg.position = action
        self.pub.publish(msg)
    
    def grasp(self,left,right):
        rospy.loginfo("grasp send")
        rospy.wait_for_service('/franka/grasp')

        solveptp = rospy.ServiceProxy('/franka/grasp', solvePTP)
        action = np.zeros(22,dtype=np.float32)
        action[0] = left
        action[8] = 0.1
        action[9] = 10
        action[11] = right
        action[19] = 0.1
        action[20] = 10
        response = solveptp(action.tolist())

        rospy.loginfo("grasp successful")
        return response.success

        
    
    def open(self,left,right):
        rospy.loginfo("open send")
        rospy.wait_for_service('/franka/release')

        solveptp = rospy.ServiceProxy('/franka/release', solvePTP)
        action = np.zeros(22,dtype=np.float32)
        action[0] = left
        action[8] = 0.1
        action[11] = right
        action[19] = 0.1
        response = solveptp(action.tolist())

        rospy.loginfo("open success")
        return response.success

        
        


    @property
    def qpos(self):
        while self.last_q is None or self.last_gripper is None:
            time.sleep(0.01)
        last_qpos = self.last_q.copy()
        last_gripper = self.last_gripper.copy()
        last_q = np.concatenate([last_qpos[:7], last_gripper[:1],last_qpos[7:],last_gripper[1:]])

        return last_q
    




if __name__ == "__main__":
    # robot = Franka()
    # print(robot.qpos)
    # # robot.reset()

    # reset_joint_positions = [
    #     0.09162008114028396 ,
    #     -0.19826458111314524,
    #     -0.01990020486871322+0.2,
    #     -2.4732269941140346+0.2,
    #     -0.01307073642274261,
    #     2.30396583422025,
    #     0.8480939705504309,
    # ]

    right_qpos_topdown = [
        1.20867161,
        1.1605661, 
        -0.89537794,
        -1.08406247, 
        0.12111715,
        1.54733143,
        1.42966363
    ]
    

    robot2 = Franka("charmander_right.yml")

    robot2.reset(right_qpos_topdown)
    print(robot2.qpos)  # [ 1.2080866   1.1613991  -0.89520808 -1.08472022  0.12151615  1.54764458
                        # 1.42950705]
    reset_joint_positions = [
        0.09162008114028396 ,
        -0.19826458111314524,
        -0.01990020486871322+0.2,
        -2.4732269941140346+0.2,
        -0.01307073642274261,
        2.30396583422025,
        0.8480939705504309,
    ]


    # print(last_q, robot_interface.last_q_d)

    #robot.step(reset_joint_positions)
    # last_q = np.array(robot.qpos)
    # joint_traj = joint_interpolation_traj(start_q=last_q, end_q=reset_joint_positions)
    # for joint in joint_traj:
    #     robot.step(joint)

    # robot.close()
    robot2.close()
