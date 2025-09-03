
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

@hydra.main(config_path='configs', config_name='eval')
def eval_bc(cfgs:DictConfig):
    
    set_seed(cfgs.eval_seed)

    ckpt_dir = cfgs.ckpt_dir

    cfgs = OmegaConf.merge(
        cfgs,
        OmegaConf.load(os.path.join(ckpt_dir, 'config.yaml'))
    )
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

    eval_manager.test_agent(policy, cpu_set=None, epoch=None)





if __name__ == "__main__":
    eval_bc()

