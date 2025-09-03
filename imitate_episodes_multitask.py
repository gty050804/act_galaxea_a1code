import shutil
import numpy as np
import os
import pickle
from itertools import repeat
from tqdm import tqdm
import torch
torch.set_num_threads(4)
import hydra
from omegaconf import DictConfig, OmegaConf
import warnings
warnings.filterwarnings("ignore")
from dataset.utils import compute_dict_mean, set_seed
from dataset.data_utils import load_sample_data
from writer_utils import UniWriter
import logging

log = logging.getLogger(__name__)

from collections.abc import Mapping
def to_cuda(data):
    if isinstance(data, Mapping):
        return {k: to_cuda(v) for k, v in data.items()}
    elif isinstance(data, torch.Tensor):
        return data.cuda()
    else:
        return data

@hydra.main(config_path="configs", config_name="base_multask", version_base="1.3")
def main(cfgs: DictConfig):

    args = cfgs

    ckpt_dir = args.ckpt_dir
    set_seed(args.seed)

    task_config = cfgs.tasks

    OmegaConf.save(args, os.path.join(ckpt_dir, 'config.yaml'))

    os.makedirs(os.path.join(ckpt_dir,"arch"),exist_ok=True)

    if not os.path.exists(os.path.join(ckpt_dir,"arch","train.py")):
        shutil.copy("./imitate_episodes.py",os.path.join(ckpt_dir,"arch","train.py"))
    if not os.path.exists(os.path.join(ckpt_dir,"arch","dataset.py")):
        shutil.copy("./dataset/episode_dataset.py",os.path.join(ckpt_dir,"arch","dataset.py"))



    if not os.path.isdir(ckpt_dir):
        os.makedirs(ckpt_dir)
        os.makedirs(os.path.join(ckpt_dir, "tensorboard"))

    train_dataloader, val_dataloader, stats = hydra.utils.instantiate(cfgs.datasets)

    # save dataset stats
    stats_path = os.path.join(ckpt_dir, 'dataset_stats.pkl')
    with open(stats_path, 'wb') as f:
        pickle.dump(stats, f)

        set_seed(cfgs.seed)

    policy = hydra.utils.instantiate(cfgs.agents)
    
    use_DPMM = cfgs.use_DPMM

    config = cfgs

    seed = cfgs.seed

    min_val_loss = np.inf
    best_ckpt_info = None
    epoch_init = 0
    step = 0

    if config['resume_ckpt_path'] is not None:
        checkpoint = torch.load(os.path.join(config['resume_ckpt_path'],
                                             f'policy_last_seed_{seed}.ckpt'))
        loading_status = policy.deserialize(checkpoint["state_dict"])
        best_ckpt_info = checkpoint["best_info"]
        step = checkpoint["step"]
        # epoch_init = checkpoint["epoch"]
        min_val_loss = best_ckpt_info[1]
        log.info(f'loaded! {loading_status}')

    writer = UniWriter(log_dir=os.path.join(cfgs.ckpt_dir, "tensorboard"))

    policy.cuda()
    optimizer = policy.optimizer

    train_dataloader = repeater(train_dataloader)
    
    tbar = tqdm(range(step, cfgs.num_steps + 1),desc="train")
    policy.train()
    for step in tbar:

        _, data = next(train_dataloader)
        optimizer.zero_grad()

        data = to_cuda(data)

        #### record trained data
        data_idx = data['idx'].cpu().numpy()
        task_num = np.zeros_like(data_idx) #data['task_idx'].cpu().numpy()
        buffer.add(task_num, data_idx)
                    
        forward_dict = policy(**data)  
        # backward
        loss = forward_dict['loss']
        loss.backward()
        optimizer.step()
        tbar_info = {"step": step}

        for k, v in forward_dict.items():
            writer.add_scalar(f"train/{k}", v.item(), step=step)
            tbar_info[k] = v.item()
        tbar.set_postfix(tbar_info)

        if (step + 1) % 100 == 0:
            infos = [f"Step {step + 1}"]
            for key, v in tbar_info.items():
                infos.append(f"{key}: {v}")
            log.info(' '.join(infos))

        # wandb.log(forward_dict, step=step)  # not great, make training 1-2% slower

        # if step % save_every == 0:
        #     ckpt_path = os.path.join(ckpt_dir, f'policy_step_{step}_seed_{seed}.ckpt')
        #     torch.save(policy.serialize(), ckpt_path)

        if ((step + 1) % cfgs.validate_every == 0) or (step == cfgs.num_steps - 1):
            log.info('validating')
            policy.eval()
            with torch.inference_mode():

                validation_dicts = []
                for batch_idx, data in tqdm(enumerate(val_dataloader),desc="validation",total=len(val_dataloader)):
                    data = to_cuda(data)
                    
                    forward_dict = policy(**data)  
                    validation_dicts.append(forward_dict)

                    # if batch_idx == 50:
                    #     break

                validation_summary = compute_dict_mean(validation_dicts)

                epoch_val_loss = validation_summary['loss']
                if epoch_val_loss < min_val_loss:
                    min_val_loss = epoch_val_loss
                    best_ckpt_info = (step, min_val_loss)

                    # save best

                    ckpt_path = os.path.join(cfgs.ckpt_dir, f'policy_best_seed_{seed}.ckpt')
                    torch.save(policy.serialize(ckpt=False), ckpt_path)

            for k in list(validation_summary.keys()):
                validation_summary[f'val_{k}'] = validation_summary.pop(k)
                writer.add_scalar(f"val/{k}", validation_summary[f'val_{k}'], step=step)
                # wandb.log(validation_summary, step=step)
            log.info(f'Val loss:   {epoch_val_loss:.5f}')
            summary_string = ''
            for k, v in validation_summary.items():
                summary_string += f'{k}: {v:.3f} '
            log.info(summary_string)

            # after validation save ckpt

            ckpt_path = os.path.join(ckpt_dir, f'policy_last_seed_{seed}.ckpt')
            torch.save({'best_info': best_ckpt_info,
                        'step': step + 1,
                        # 'epoch': epoch + 1,
                        "state_dict": policy.serialize()}, ckpt_path)

            policy.train()

    best_step, min_val_loss = best_ckpt_info

    log.info(f'Training finished:\nSeed {seed}, val loss {min_val_loss:.6f} at step {best_step}')


    
def repeater(data_loader):
    epoch = 0
    for loader in repeat(data_loader):
        for data in loader:
            yield (epoch, data)
        print(f'Epoch {epoch} done')
        epoch += 1

if __name__ == "__main__":
    main()

