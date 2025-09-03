from . import DETRVAE
import torch
import torch.nn as nn
import torch.nn.functional as F


class DETRVAE_Diffusion(DETRVAE):
    """ This is the DETR module that performs object detection """

    def _init_head(self, *args, **kwargs):
        from diffusers.schedulers import DDPMScheduler,DPMSolverMultistepScheduler,DDIMScheduler

        action_dim = self.action_dim

        hidden_dim = self.hidden_dim
        

        config = dict(num_train_timesteps=100,
                num_inference_timesteps=3,
                beta_schedule="squaredcos_cap_v2",  # Critical choice
                prediction_type= "sample",
                clip_sample=False)
        
        noise_scheduler_config = config
        self.noise_scheduler = DDIMScheduler(
            num_train_timesteps=noise_scheduler_config['num_train_timesteps'],
            beta_schedule=noise_scheduler_config['beta_schedule'],
            prediction_type=noise_scheduler_config['prediction_type'],
            clip_sample=noise_scheduler_config['clip_sample'],
        )
        self.noise_scheduler_sample = self.noise_scheduler

        self.num_train_timesteps = noise_scheduler_config['num_train_timesteps']
        self.num_inference_timesteps = noise_scheduler_config['num_inference_timesteps']
        self.prediction_type = noise_scheduler_config['prediction_type']
        
        from diffusion_rl.utils import TimestepEmbedder
        self.time_emb = TimestepEmbedder(hidden_dim,dtype=torch.float32)
        
        self.action_encoder = nn.Linear(action_dim,hidden_dim)        
        self.action_head = nn.Linear(hidden_dim, self.action_dim)

        

    def _init_vae(self,*args, **kwargs):
        pass
    
    def _encode(self, *args,**kwargs):
        return dict()
    def _return_results(self, *args, **kwargs):
        actions = kwargs.get("actions", None)
        if actions is None:
            return kwargs["results"]["x"]
        else:
            return kwargs["results"]["loss"]
        
    def _decode_actions(self, *args, **kwargs):
        actions = kwargs.get("actions", None)
        is_pad = kwargs.get("is_pad", None)
        qpos = kwargs["qpos"]
        src = kwargs["image_vars"]["src"]
        pos = kwargs["image_vars"]["pos"]
        proprio_input = kwargs["proprio_input"]

        if actions is None:
            x = torch.randn((qpos.shape[0],self.horizon,self.action_dim), device=qpos.device)
            
            self.noise_scheduler_sample.set_timesteps(self.num_inference_timesteps)
            # start the inverse diffusion process to generate the action conditioned on the noise

            for t in self.noise_scheduler_sample.timesteps:
                timesteps = torch.full((qpos.shape[0],), t, device=qpos.device, dtype=torch.long)

                t_embed = self.time_emb(timesteps)

                x_embed = self.action_encoder(x)

                hs = self.transformer(src, None, self.query_embed.weight, pos, t_embed, proprio_input,
                                      self.additional_pos_embed.weight,action_noisy=x_embed.permute(1,0,2))[0] # B,T,C
            
                sample = self.action_head(hs)  # B, action_dim, 512

                x = self.noise_scheduler_sample.step(sample , t, x).prev_sample
                x = x.to(hs.dtype)
            return dict(x=x)
        else:
            x_start = actions

            timesteps = torch.randint(0, self.num_train_timesteps, 
                                      (qpos.shape[0],), device=x_start.device).long()

            t_embed = self.time_emb(timesteps)

            noise = torch.randn_like(x_start)

            x_noisy = self.noise_scheduler.add_noise(actions, noise, timesteps)

            x_embed = self.action_encoder(x_noisy)

            hs = self.transformer(src, None, self.query_embed.weight, pos, t_embed, proprio_input,
                                      self.additional_pos_embed.weight,action_noisy=x_embed.permute(1,0,2))[0] # B,T,C
            
            x_recon = self.action_head(hs)  # B, action_dim, 512

            pred_type = self.prediction_type 
            if pred_type == 'epsilon':
                target = noise
            elif pred_type == 'sample':
                target = actions
            else:
                raise ValueError(f"Unsupported prediction type {pred_type}")
            all_l2 = F.mse_loss(x_recon, target, reduction='none')
            loss = (all_l2 * ~is_pad.unsqueeze(-1)).mean()
            return dict(loss=loss)

    


        
    
        
