import torch.nn as nn
from torch.nn import functional as F
import torchvision.transforms as transforms
from .bnp_model import BNPModel
import torch
import numpy as np
import hydra
from omegaconf import DictConfig
from einops import rearrange
import logging
log = logging.getLogger(__name__)

def get_image(images,camera_names):
    curr_images = []
    for cam_name in camera_names:
        curr_image = rearrange(images[cam_name], 'h w c -> c h w')
        curr_images.append(curr_image)
    
    curr_image = np.stack(curr_images, axis=0)
    curr_image = torch.from_numpy(curr_image / 255.0).float().cuda().unsqueeze(0)

    return curr_image

class BasePolicy(nn.Module):
    def __init__(self, **cfgs):
        super().__init__()

        self.model = None
        self.optimizer = None  
        self.cfgs = DictConfig(cfgs)
        self._all_time_actions = None
    
    def configure_optimizers(self):
        return self.optimizer
    
    def set_stats(self, stats):
        self._stats = stats

    @torch.inference_mode
    def reset(self):
        max_timesteps = self.cfgs.max_timesteps
        self._query_frequency = self.cfgs.num_queries
        if self.cfgs.temporal_agg:
            self._all_time_actions = torch.zeros([max_timesteps, max_timesteps + self.cfgs.num_queries, self.cfgs.action_dim]).cuda()
            self._query_frequency = 1
        self._all_actions = None

    
    @torch.inference_mode
    def _postprocess(self, raw_action):
        raw_action = raw_action.squeeze(0).cpu().numpy()
        post_process = lambda a: a * self._stats['action_std'] + self._stats['action_mean']
        return post_process(raw_action)

    @torch.inference_mode
    def _preprocess(self,datas):
        pre_process = lambda s_qpos: (s_qpos - self._stats['qpos_mean']) / self._stats['qpos_std']
        qpos = torch.from_numpy(pre_process(datas["qpos"])).float().cuda().unsqueeze(0)
        image = get_image(datas["image"],self.cfgs.camera_names)

        return dict(
            qpos = qpos,
            image=image
        )
    
    @torch.inference_mode
    def predict(self,datas):

        
        t = datas['t']
        datas = self._preprocess(datas)

        if t % self._query_frequency == 0:
            self._all_actions = self(**datas)

        if self.cfgs.temporal_agg:
            self._all_time_actions[[t], t:t + self.cfgs.num_queries] = self._all_actions
            actions_for_curr_step = self._all_time_actions[:, t]
            actions_populated = torch.all(actions_for_curr_step != 0, axis=1)
            actions_for_curr_step = actions_for_curr_step[actions_populated]
            k = 0.01
            exp_weights = np.exp(-k * np.arange(len(actions_for_curr_step)))
            exp_weights = exp_weights / exp_weights.sum()
            exp_weights = torch.from_numpy(exp_weights).cuda().unsqueeze(dim=1)
            raw_action = (actions_for_curr_step * exp_weights).sum(dim=0, keepdim=True)
        else:
            raw_action =self._all_actions[:, t % self._query_frequency]

        action = self._postprocess(raw_action)
        
        return action

    
    def serialize(self, ckpt=True):
        if ckpt:
            return {
                'model_state_dict': self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict()
            }
        else:
            return self.model.state_dict()

    def deserialize(self, model_dict, ckpt=True):
        if ckpt:
            self.optimizer.load_state_dict(model_dict["optimizer_state_dict"])
            return self.model.load_state_dict(model_dict["model_state_dict"])
        else:
            return self.model.load_state_dict(model_dict)
        

class ACTPolicy(BasePolicy):
    def __init__(self,**cfgs):
        super().__init__(**cfgs)

        cfgs = DictConfig(cfgs)
        self.model = hydra.utils.instantiate(cfgs.policy)
        self.model.cuda()

        param_dicts = [
            {"params": [p for n, p in self.model.named_parameters() if "backbone" not in n and p.requires_grad]},
            {
                "params": [p for n, p in self.model.named_parameters() if "backbone" in n and p.requires_grad],
                "lr": cfgs.lr_backbone,
            },
        ]
        self.optimizer = torch.optim.AdamW(param_dicts, lr=cfgs.lr,
                                    weight_decay=cfgs.weight_decay)
        
        self.kl_weight = cfgs['kl_weight']
        self.vq = cfgs['vq']
        print(f'KL Weight {self.kl_weight}')

    def forward(self, qpos, image, action=None, is_pad=None, vq_sample=None,*args,**kwargs):
        env_state = None

        if image.shape[2] == 3:  # RGB image B,N,C,H,W
            normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                            std=[0.229, 0.224, 0.225])
            image = normalize(image)
        actions = action

        if actions is not None:  # training time
            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]

            
            a_hat, is_pad_hat, (mu, logvar), probs, binaries = self.model(qpos=qpos, 
                                                                            image=image, 
                                                                            env_state=None, 
                                                                            actions=actions, 
                                                                            is_pad=is_pad,
                                                                          vq_sample=vq_sample,*args,**kwargs)
            
            return self.compute_loss(a_hat, is_pad_hat, mu, logvar, probs, binaries, actions, is_pad)
            
        else:  # inference time
            a_hat, _, (_, _), _, _ = self.model(qpos=qpos, image=image, env_state=None, vq_sample=vq_sample,*args,**kwargs)  # no action, sample from prior
            return a_hat
        
    def compute_loss(self,a_hat, is_pad_hat, mu, logvar, probs, binaries, actions, is_pad):
        loss_dict = dict()
        if self.vq or self.model.encoder is None:
            total_kld = [torch.tensor(0.0)]
        else:
            total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
        if self.vq:
            loss_dict['vq_discrepancy'] = F.l1_loss(probs, binaries, reduction='mean')
        all_l1 = F.l1_loss(actions, a_hat, reduction='none')
        l1 = (all_l1 * ~is_pad.unsqueeze(-1)).mean()
        loss_dict['l1'] = l1
        loss_dict['kl'] = total_kld[0]
        loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight
        return loss_dict

    
    @torch.no_grad()
    def vq_encode(self, qpos, actions, is_pad):
        actions = actions[:, :self.model.num_queries]
        is_pad = is_pad[:, :self.model.num_queries]

        _, _, binaries, _, _ = self.model.encode(qpos, actions, is_pad)

        return binaries
    

class ACT2DMaskPolicy(ACTPolicy):
    def __init__(self,**cfgs):
        super().__init__(**cfgs)
        from dataset.mask_preprocessing import PREPROCESSING_FUNCTION_REGISTRY
        log.info(f"Use mask preprocessing {self.cfgs.mask_preprocessing}")
        self._mask_processing = PREPROCESSING_FUNCTION_REGISTRY[self.cfgs.mask_preprocessing]
        self._mask_mapping = self.cfgs.mask_mapping

    @torch.inference_mode
    def _preprocess(self,datas):
        pre_process = lambda s_qpos: (s_qpos - self._stats['qpos_mean']) / self._stats['qpos_std']
        qpos = torch.from_numpy(pre_process(datas["qpos"])).float().cuda().unsqueeze(0)
        
        if 56 not in np.unique(datas["image"][self.cfgs.camera_names[0]]).tolist():
            mask_new = np.zeros_like(datas["image"][self.cfgs.camera_names[0]])
            for key,value in self._mask_mapping.items():
                mask_new[datas["image"][self.cfgs.camera_names[0]]== key] = value
        else:
            mask_new = datas["image"][self.cfgs.camera_names[0]]
        image = self._mask_processing(mask_new)

        try:
            import cv2
            cv2.imshow("out_mask",image.astype(np.uint8))
            cv2.waitKey(1)
        except:
            image #log.warning("cv2 head not available, cannot show mask image")

        im = rearrange(image, 'h w c -> c h w')
        curr_images = [im]
        curr_image = np.stack(curr_images, axis=0)
        curr_image = torch.from_numpy(curr_image / 255.0).float().cuda().unsqueeze(0)



        image = curr_image

        return dict(
            qpos=qpos,
            image=image,
            Ks=torch.from_numpy(datas["Ks"]).cuda().float().unsqueeze(0).unsqueeze(0),
            c2ws=torch.from_numpy(datas["c2ws"]).cuda().float().unsqueeze(0).unsqueeze(0)
        )

class Multask_ACT2DMaskPolicy(ACTPolicy):
    def __init__(self,**cfgs):
        super().__init__(**cfgs)
        from dataset.mask_preprocessing import PREPROCESSING_FUNCTION_REGISTRY
        log.info(f"Use mask preprocessing {self.cfgs.mask_preprocessing}")
        self._mask_processing = PREPROCESSING_FUNCTION_REGISTRY[self.cfgs.mask_preprocessing]
        self._mask_mapping = self.cfgs.mask_mapping
        
        self.use_DPMM = cfgs.get('use_DPMM', False)
        self.recon_weight = cfgs['recon_weight'] if 'recon_weight' in cfgs.keys() else 1.0
        self.recon_stat_weight = self.recon_weight * 0.5
        self.vae_weight = cfgs['vae_weight'] if 'vae_weight' in cfgs.keys() else 1.0



        
    def forward(self, qpos, image, action=None, is_pad=None, vq_sample=None,*args,**kwargs):
        env_state = None
        update_dpmm = kwargs.get('update_dpmm', False)
        
        if image.shape[2] == 3:  # RGB image B,N,C,H,W
            normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                            std=[0.229, 0.224, 0.225])
            image = normalize(image)
        actions = action

            
        if actions is not None:  # training time
            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]

            
            a_hat, is_pad_hat, (mu, logvar), probs, binaries, reconst, latent_z = self.model(qpos=qpos, image=image, env_state=env_state, actions=actions, is_pad=is_pad,
                                                                          vq_sample=vq_sample,*args,**kwargs)
            
            return self.compute_loss(a_hat, is_pad_hat, mu, logvar, probs, binaries, reconst, latent_z, actions, is_pad)
        else:  # inference time
            a_hat, _, (_, _), _, _, _, _ = self.model(qpos=qpos, image=image, env_state=env_state,
                                                vq_sample=vq_sample,*args,**kwargs)  # no action, sample from prior
            return a_hat
    
    def compute_loss(self,a_hat, is_pad_hat, mu, logvar, probs, binaries, reconst, latent_z, actions, is_pad):
        loss_dict = dict()
        if self.vq or self.model.encoder is None:
            total_kld = [torch.tensor(0.0)]
        else:
            total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar, None, latent_z=latent_z)
        if self.vq:
            loss_dict['vq_discrepancy'] = F.l1_loss(probs, binaries, reduction='mean')

        all_l1 = F.l1_loss(actions, a_hat, reduction='none')
        l1 = (all_l1 * ~is_pad.unsqueeze(-1)).mean()
        loss_dict['l1'] = l1
        loss_dict['kl'] = total_kld[0]

        loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight

        return loss_dict
    

    @torch.inference_mode
    def _preprocess(self,datas):
        pre_process = lambda s_qpos: (s_qpos - self._stats['qpos_mean']) / self._stats['qpos_std']
        qpos = torch.from_numpy(pre_process(datas["qpos"])).float().cuda().unsqueeze(0)
        
        if 56 not in np.unique(datas["image"][self.cfgs.camera_names[0]]).tolist():
            mask_new = np.zeros_like(datas["image"][self.cfgs.camera_names[0]])
            for key,value in self._mask_mapping.items():
                mask_new[datas["image"][self.cfgs.camera_names[0]]== key] = value
        else:
            mask_new = datas["image"][self.cfgs.camera_names[0]]
        image = self._mask_processing(mask_new)

        try:
            import cv2
            #cv2.imshow("out_mask",image.astype(np.uint8))
            image.astype(np.uint8)
            #cv2.imwrite("vis_mask.png",image.astype(np.uint8))
            #cv2.waitKey(1)
        except:
            log.warning("cv2 head not available, cannot show mask image")

        im = rearrange(image, 'h w c -> c h w')
        curr_images = [im]
        curr_image = np.stack(curr_images, axis=0)
        curr_image = torch.from_numpy(curr_image / 255.0).float().cuda().unsqueeze(0)

        image = curr_image

        return dict(
            qpos=qpos,
            image=image, 
            latent_goal=datas.get("latent_goal", None).float().cuda().unsqueeze(0),  # for multitask policy
        )
    

class ACT2DMaskTargetPolicy(ACT2DMaskPolicy):
    def __init__(self,**cfgs):
        super().__init__(**cfgs)

    @torch.inference_mode
    def reset(self,init_qpos,init_image, *args, **kwargs):
        max_timesteps = self.cfgs.max_timesteps

        pre_process = lambda s_qpos: (s_qpos - self._stats['qpos_mean']) / self._stats['qpos_std']
        self._qpos_init = torch.from_numpy(pre_process(init_qpos)).float().cuda().unsqueeze(0)

        if 56 not in np.unique(init_image).tolist():
            mask_new = np.zeros_like(init_image)
            for key,value in self._mask_mapping.items():
                mask_new[init_image== key] = value
        else:
            mask_new = init_image
        self._init_image = rearrange(self._mask_processing(mask_new),'h w c -> c h w')

        self._query_frequency = self.cfgs.num_queries
        if self.cfgs.temporal_agg:
            self._all_time_actions = torch.zeros([max_timesteps, max_timesteps + self.cfgs.num_queries, self.cfgs.action_dim]).cuda()
            self._query_frequency = 1
        self._all_actions = None
    @torch.inference_mode
    def _preprocess(self,datas):
        pre_process = lambda s_qpos: (s_qpos - self._stats['qpos_mean']) / self._stats['qpos_std']
        qpos = torch.from_numpy(pre_process(datas["qpos"])).float().cuda().unsqueeze(0)
        
        
        if 56 not in np.unique(datas["image"][self.cfgs.camera_names[0]]).tolist():
            mask_new = np.zeros_like(datas["image"][self.cfgs.camera_names[0]])
            for key,value in self._mask_mapping.items():
                mask_new[datas["image"][self.cfgs.camera_names[0]]== key] = value
        else:
            mask_new = datas["image"][self.cfgs.camera_names[0]]
        image = self._mask_processing(mask_new)

        # import cv2
        # cv2.imshow("out_mask",image.astype(np.uint8))
        # cv2.waitKey(1)

        im = rearrange(image, 'h w c -> c h w')
        curr_images = [im,self._init_image]
        curr_image = np.stack(curr_images, axis=0)
        curr_image = torch.from_numpy(curr_image / 255.0).float().cuda().unsqueeze(0)

        image = curr_image

        return dict(
            qpos=qpos,
            image=image,
            qpos_init=self._qpos_init
        )


    
class ACT2DMaskSparsePolicy(ACT2DMaskPolicy):
    def __init__(self,**cfgs):
        super().__init__(**cfgs)

    @torch.inference_mode
    def _preprocess(self,datas):
        pre_process = lambda s_qpos: (s_qpos - self._stats['qpos_mean']) / self._stats['qpos_std']
        qpos = torch.from_numpy(pre_process(datas["qpos"])).float().cuda().unsqueeze(0)
        
        if 56 not in np.unique(datas["image"][self.cfgs.camera_names[0]]).tolist():
            mask_new = np.zeros_like(datas["image"][self.cfgs.camera_names[0]])
            for key,value in self._mask_mapping.items():
                mask_new[datas["image"][self.cfgs.camera_names[0]]== key] = value
        else:
            mask_new = datas["image"][self.cfgs.camera_names[0]]
        
        input_coords_list,input_feats_list = self._mask_processing(mask_new)

        import MinkowskiEngine as ME

        coords_batch, feats_batch = ME.utils.sparse_collate(input_coords_list, input_feats_list)
        coords_batch = coords_batch.cuda()
        feats_batch = feats_batch.cuda()

        

        return dict(
            qpos=qpos,
            input_feats_list=feats_batch,
            input_coords_list=coords_batch
        )
    def forward(self, qpos, input_coords_list, input_feats_list,  action=None, is_pad=None, vq_sample=None,*args,**kwargs):
        env_state = None

        actions = action

        import MinkowskiEngine as ME
        image = ME.SparseTensor(input_feats_list,input_coords_list)

        if actions is not None:  # training time
            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]

            loss_dict = dict()
            a_hat, is_pad_hat, (mu, logvar), probs, binaries = self.model(qpos, image, env_state, actions, is_pad,
                                                                          vq_sample)
            return self.compute_loss(a_hat, is_pad_hat, mu, logvar, probs, binaries, actions, is_pad)
        
        else:  # inference time
            a_hat, _, (_, _), _, _ = self.model(qpos, image, env_state,
                                                vq_sample=vq_sample)  # no action, sample from prior
            return a_hat


class ACT2DMaskSparseDualPolicy(Multask_ACT2DMaskPolicy):
    def __init__(self,**cfgs):
        super(Multask_ACT2DMaskPolicy,self).__init__(**cfgs)
        self.use_DPMM = cfgs.get('use_DPMM', False)
        self.vae_weight = cfgs['vae_weight'] if 'vae_weight' in cfgs.keys() else 1.0
        self.recon_weight = cfgs['recon_weight'] if 'recon_weight' in cfgs.keys() else 1.0
        self.recon_stat_weight = self.recon_weight * 0.5
    def forward(self, qpos, left,right, action=None, is_pad=None, vq_sample=None,*args,**kwargs):
        env_state = None
        update_dpmm = kwargs.get('update_dpmm', False)
        
        actions = action

        import MinkowskiEngine as ME
        input_feats_list = left["input_feats_list"]
        input_coords_list = left["input_coords_list"]
        if len(input_feats_list) > 0:
            left = ME.SparseTensor(input_feats_list,input_coords_list)
        else:
            left = None 

        input_feats_list = right["input_feats_list"]
        input_coords_list = right["input_coords_list"]
        if len(input_feats_list) > 0:
            right = ME.SparseTensor(input_feats_list,input_coords_list)
        else:
            right = None


            
        if actions is not None:  # training time
            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]

            
            a_hat, is_pad_hat, (mu, logvar), probs, binaries, reconst, latent_z = self.model(qpos=qpos, left=left,right=right, env_state=env_state, actions=actions, is_pad=is_pad,
                                                                          vq_sample=vq_sample,*args,**kwargs)
            
            return self.compute_loss(a_hat, is_pad_hat, mu, logvar, probs, binaries, reconst, latent_z, actions, is_pad)
        else:  # inference time
            a_hat, _, (_, _), _, _, _, _ = self.model(qpos=qpos, left=left,right=right, env_state=env_state,
                                                vq_sample=vq_sample,*args,**kwargs)  # no action, sample from prior
            return a_hat
    
    def set_image_processor(self,clip_processor):
        from .image_processor import ClipImageProcessor
        self._mask_processing = ClipImageProcessor(clip_processor)

    @torch.inference_mode
    def _preprocess(self,datas):
        pre_process = lambda s_qpos: (s_qpos - self._stats['qpos_mean']) / self._stats['qpos_std']
        qpos = torch.from_numpy(pre_process(datas["qpos"])).float().cuda().unsqueeze(0)
        
        left = self._mask_processing(datas["image"][self.cfgs.camera_names[0]],datas["left_target_maps"])
        right = self._mask_processing(datas["image"][self.cfgs.camera_names[0]],datas["right_target_maps"])

        return dict(
            qpos=qpos,
            left=left,
            right=right,
            left_latent_goal=datas.get("left_latent_goal", None).float().cuda().unsqueeze(0),  # for multitask policy
            right_latent_goal=datas.get("right_latent_goal", None).float().cuda().unsqueeze(0),  # for multitask policy
        )


class ACT2DMaskSparseDualPolicy(Multask_ACT2DMaskPolicy):
    def __init__(self,**cfgs):
        super(Multask_ACT2DMaskPolicy,self).__init__(**cfgs)
        self.use_DPMM = cfgs.get('use_DPMM', False)

    def forward(self, qpos, left,right, action=None, is_pad=None, vq_sample=None,*args,**kwargs):
        env_state = None
        update_dpmm = kwargs.get('update_dpmm', False)
        
        actions = action

        import MinkowskiEngine as ME
        input_feats_list = left["input_feats_list"]
        input_coords_list = left["input_coords_list"]
        if len(input_feats_list) > 0:
            left = ME.SparseTensor(input_feats_list,input_coords_list)
        else:
            left = None 

        input_feats_list = right["input_feats_list"]
        input_coords_list = right["input_coords_list"]
        if len(input_feats_list) > 0:
            right = ME.SparseTensor(input_feats_list,input_coords_list)
        else:
            right = None


            
        if actions is not None:  # training time
            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]

            
            a_hat, is_pad_hat, (mu, logvar), probs, binaries, reconst, latent_z = self.model(qpos=qpos, left=left,right=right, env_state=env_state, actions=actions, is_pad=is_pad,
                                                                          vq_sample=vq_sample,*args,**kwargs)
            
            return self.compute_loss(a_hat, is_pad_hat, mu, logvar, probs, binaries, reconst, latent_z, actions, is_pad)
        else:  # inference time
            a_hat, _, (_, _), _, _, _, _ = self.model(qpos=qpos, left=left,right=right, env_state=env_state,
                                                vq_sample=vq_sample,*args,**kwargs)  # no action, sample from prior
            return a_hat
    
    def set_image_processor(self,clip_processor):
        from .image_processor import ClipImageProcessor
        self._mask_processing = ClipImageProcessor(clip_processor)

    @torch.inference_mode
    def _preprocess(self,datas):
        pre_process = lambda s_qpos: (s_qpos - self._stats['qpos_mean']) / self._stats['qpos_std']
        qpos = torch.from_numpy(pre_process(datas["qpos"])).float().cuda().unsqueeze(0)
        
        left = self._mask_processing(datas["image"][self.cfgs.camera_names[0]],datas["left_target_maps"])
        right = self._mask_processing(datas["image"][self.cfgs.camera_names[0]],datas["right_target_maps"])

        return dict(
            qpos=qpos,
            left=left,
            right=right,
            left_latent_goal=datas.get("left_latent_goal", None).float().cuda().unsqueeze(0),  # for multitask policy
            right_latent_goal=datas.get("right_latent_goal", None).float().cuda().unsqueeze(0),  # for multitask policy
        )

class ACT2DBBoxPolicy(ACTPolicy):
    def __init__(self,**cfgs):
        super().__init__(**cfgs)
        self._mask_ids = self.cfgs.mask_ids

    @torch.inference_mode
    def _preprocess(self,datas):
        pre_process = lambda s_qpos: (s_qpos - self._stats['qpos_mean']) / self._stats['qpos_std']
        qpos = torch.from_numpy(pre_process(datas["qpos"])).float().cuda().unsqueeze(0)
        
        if 56 not in np.unique(datas["image"][self.cfgs.camera_names[0]]).tolist():
            mask_new = np.zeros_like(datas["image"][self.cfgs.camera_names[0]])
            for key,value in self._mask_mapping.items():
                mask_new[datas["image"][self.cfgs.camera_names[0]]== key] = value
        else:
            mask_new = datas["image"][self.cfgs.camera_names[0]]

        mask_ids = self._mask_ids

        decompressed_image = mask_new

        bboxes = np.zeros(4*len(mask_ids), dtype=np.float32) # x_min, y_min, x_max, y_max
        h,w = decompressed_image.shape[:2]
        for i, mask_id in enumerate(mask_ids):
            nonzero_indices = np.argwhere(mask_new==mask_id)
            # Compute the bounding box
            if len(nonzero_indices) > 0:
                y_min, x_min = nonzero_indices.min(axis=0)
                y_max, x_max = nonzero_indices.max(axis=0)
                bboxes[4*i:4*(i+1)] = [x_min/w,y_min/h,x_max/w,y_max/h]

        return dict(
            qpos=qpos,
            image=torch.from_numpy(bboxes).float().cuda().unsqueeze(0)
        )

def kl_divergence(mu, logvar, DPMM_model=None, latent_z=None):
    batch_size = mu.size(0)
    assert batch_size != 0
    if mu.data.ndimension() == 4:
        mu = mu.view(mu.size(0), mu.size(1))
    if logvar.data.ndimension() == 4:
        logvar = logvar.view(logvar.size(0), logvar.size(1))
        

    klds = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    total_kld = klds.sum(1).mean(0, True)
    dimension_wise_kld = klds.mean(0)
    mean_kld = klds.mean(1).mean(0, True)


    return total_kld, dimension_wise_kld, mean_kld
