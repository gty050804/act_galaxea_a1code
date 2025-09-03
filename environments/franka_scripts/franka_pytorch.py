import pytorch_kinematics as pk
import torch

class FrankaPytorch:
    def __init__(self,base_link):

        with open("assets/robot/ridgeback_dual_panda_soft/ridgeback_dual_panda2_nomobile.urdf") as f:
            urdf_str = f.read()

        self.device = "cuda:0"

        
        self.left_chain = pk.build_serial_chain_from_urdf(urdf_str,"left_hand_hand_tcp",base_link).to(device=self.device,dtype=torch.float32)
        self.right_chain = pk.build_serial_chain_from_urdf(urdf_str,"right_hand_hand_tcp",base_link).to(device=self.device,dtype=torch.float32)

        lim = torch.tensor(self.left_chain.get_joint_limits(), device=self.device)
        self.pik_left = pk.PseudoInverseIK(
            self.left_chain,
            joint_limits=lim.T,
            early_stopping_any_converged=True,
            max_iterations=1000,
            num_retries=1,
            debug=False
        )

        lim = torch.tensor(self.right_chain.get_joint_limits(), device=self.device)

        self.pik_right = pk.PseudoInverseIK(
            self.right_chain,
            joint_limits=lim.T,
            early_stopping_any_converged=True,
            max_iterations=200,
            num_retries=1,
            debug=False
        )
    
    def fk(self,qpos_left=None,qpos_right=None):
        results = [None,None]
        if qpos_left is not None:
            pose = self.left_chain.forward_kinematics(torch.from_numpy(qpos_left)[None].to(self.device).float()).get_matrix()[0].cpu().numpy()
            results[0] = pose
        if qpos_right is not None:
            pose = self.right_chain.forward_kinematics(torch.from_numpy(qpos_right)[None].to(self.device).float()).get_matrix()[0].cpu().numpy()
            results[1] = pose
        
        return results[0], results[1]

    def solve_ik(self,end_pose_left=None,end_pose_right=None,cur_qpos_left=None,cur_qpos_right=None):
        
        results = [None,None]

        if end_pose_left is not None:
            end_pose_left = torch.from_numpy(end_pose_left)[None].to(self.device).float()
            tf_left = pk.Transform3d(
                        pos=end_pose_left[:,:3,3],
                        rot=end_pose_left[:,:3,:3],
                        device=self.device,
                    )
            self.pik_left.initial_config = torch.from_numpy(cur_qpos_left)[None].float().to(self.device)  # shape (num_retries, active_ancestor_dof)

            result_left = self.pik_left.solve(
                tf_left
            ) 

            results[0] = result_left.solutions[:, 0, :].squeeze(0).cpu().numpy()
        
        if end_pose_right is not None:
            end_pose_right = torch.from_numpy(end_pose_right)[None].to(self.device).float()
            tf_right  =pk.Transform3d(
                        pos=end_pose_right[:,:3,3],
                        rot=end_pose_right[:,:3,:3],
                        device=self.device,
                    )

            self.pik_right.initial_config = torch.from_numpy(cur_qpos_right)[None].float().to(self.device)  # shape (num_retries, active_ancestor_dof)
        
        

            result_right = self.pik_right.solve(
                tf_right
            )
            results[1] = result_right.solutions[:, 0, :].squeeze(0).cpu().numpy()

            
        
        return results[0], results[1]

