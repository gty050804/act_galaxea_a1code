
import numpy as np
import os
import pickle
import torch
from dataset.utils import compute_dict_mean, set_seed
torch.set_num_threads(4)


import hydra

from omegaconf import DictConfig, OmegaConf

import logging
log = logging.getLogger(__name__)

# logging.Filter("OpenGL.acceleratesupport").filter(log)

@hydra.main(config_path='configs', config_name='eval_multask')
def eval_bc(cfgs_eval:DictConfig):
    
    set_seed(cfgs_eval.eval_seed)

    ckpt_dir = cfgs_eval.ckpt_dir

    orin_cfg = OmegaConf.load(os.path.join(ckpt_dir, 'config.yaml'))

    cfgs = OmegaConf.merge(
        cfgs_eval,
        orin_cfg    
    )

    cfgs.temporal_agg = cfgs_eval.temporal_agg # use `temporal_agg` from eval config

    OmegaConf.save(cfgs, os.path.join(ckpt_dir,"eval",".hydra", 'config_merge.yaml'))

    ckpt_path = os.path.join(ckpt_dir, cfgs.ckpt_name)

    policy = hydra.utils.instantiate(cfgs.agents)

    loading_status = policy.deserialize(torch.load(ckpt_path), ckpt=False)

    log.info(loading_status)

    policy.cuda()
    policy.eval()


    stats_path = os.path.join(ckpt_dir, f'dataset_stats.pkl')
    with open(stats_path, 'rb') as f:
        stats = pickle.load(f)
    
    policy.set_stats(stats)

    eval_manager = hydra.utils.instantiate(cfgs.environments)

    clip_generator = hydra.utils.instantiate(cfgs.clip_generator)
    
    eval_manager.set_clip_generator(clip_generator)

    log.info("clip init")
    
    eval_manager.run_agent(policy)



if __name__ == "__main__":
    eval_bc()

