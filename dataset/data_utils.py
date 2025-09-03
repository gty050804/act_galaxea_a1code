import numpy as np
import torch
import os
import h5py
import cv2
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.data import Subset
import torchvision.transforms as transforms
from .utils import find_all_hdf5, flatten_list, get_norm_stats
import hydra
from omegaconf import DictConfig, OmegaConf
from .episode_dataset import collate_fn

train_dataset = None
batch_sampler_train = None
train_len_list = []
data_loader_factory = None
def BatchSampler(batch_size, episode_len_l, sample_weights):
    sample_probs = np.array(sample_weights) / np.sum(sample_weights) if sample_weights is not None else None
    sum_dataset_len_l = np.cumsum([0] + [np.sum(episode_len) for episode_len in episode_len_l])
    while True:
        batch = []
        for _ in range(batch_size):
            episode_idx = np.random.choice(len(episode_len_l), p=sample_probs)
            step_idx = np.random.randint(sum_dataset_len_l[episode_idx], sum_dataset_len_l[episode_idx + 1])
            batch.append(step_idx)
        yield batch


def load_data(**args):
    global train_dataset
    global batch_sampler_train
    global train_len_list
    global data_loader_factory
    args = DictConfig(args)

    dataset_dir_l = args.dataset_dir

    if isinstance(dataset_dir_l, str):
        dataset_dir_l = [dataset_dir_l]

    train_ratio = args.get("train_ratio", 0.99)
    skip_mirrored_data = args.get("skip_mirrored_data", False)
    sample_weights = args.get("sample_weights", None)
    stats_dir_l = args.get("stats_dir", None)

    dataset_path_list_list = [find_all_hdf5(dataset_dir,skip_mirrored_data ) for dataset_dir in dataset_dir_l]

    num_episodes_0 = len(dataset_path_list_list[0])
    dataset_path_list = flatten_list(dataset_path_list_list)


    num_episodes_l = [len(dataset_path_list) for dataset_path_list in dataset_path_list_list]
    num_episodes_cumsum = np.cumsum(num_episodes_l)


    shuffled_episode_ids_0 = np.random.permutation(num_episodes_0)
    train_episode_ids_0 = shuffled_episode_ids_0[:int(train_ratio * num_episodes_0)]
    val_episode_ids_0 = shuffled_episode_ids_0[int(train_ratio * num_episodes_0):]



    train_episode_ids_l = [train_episode_ids_0] + [np.arange(num_episodes) + num_episodes_cumsum[idx] for
                                                   idx, num_episodes in enumerate(num_episodes_l[1:])]
    val_episode_ids_l = [val_episode_ids_0]
    train_episode_ids = np.concatenate(train_episode_ids_l)
    val_episode_ids = np.concatenate(val_episode_ids_l)
    print(
        f'\n\nData from: {dataset_dir_l}\n- Train on {[len(x) for x in train_episode_ids_l]} episodes\n- Test on {[len(x) for x in val_episode_ids_l]} episodes\n\n')


    _, all_episode_len = get_norm_stats(dataset_path_list)
    train_episode_len_l = [[all_episode_len[i] for i in train_episode_ids] for train_episode_ids in train_episode_ids_l]
    val_episode_len_l = [[all_episode_len[i] for i in val_episode_ids] for val_episode_ids in val_episode_ids_l]
    train_episode_len = flatten_list(train_episode_len_l)
    val_episode_len = flatten_list(val_episode_len_l)


    if stats_dir_l is None:
        stats_dir_l = dataset_dir_l
    elif type(stats_dir_l) == str:
        stats_dir_l = [stats_dir_l]

    # dataset stats will be saved
    norm_stats, _ = get_norm_stats(
        flatten_list([find_all_hdf5(stats_dir, skip_mirrored_data) for stats_dir in stats_dir_l]))
    print(f'Norm stats from: {stats_dir_l}')
    batch_sampler_train = BatchSampler(args.batch_size_train, train_episode_len_l, sample_weights )
    # batch_sampler_val = BatchSampler(args.batch_size_val, val_episode_len_l, None)



    DATASET = hydra.utils.instantiate(
        args.dataset,
    )

    train_dataset = DATASET(dataset_path_list=dataset_path_list, 
                            norm_stats=norm_stats,
                            episode_ids=train_episode_ids, 
                            episode_len=train_episode_len)
    if len(val_episode_ids) > 0:
        val_dataset = DATASET(dataset_path_list=dataset_path_list, 
                            norm_stats=norm_stats,
                            episode_ids=val_episode_ids, 
                            episode_len=val_episode_len
                              )
    else:
        val_dataset = None


    
    data_loader_factory = hydra.utils.instantiate(
        args.dataloader,
    )
    
    train_len_list = [len(train_dataset)]
    train_dataloader = data_loader_factory(dataset=train_dataset, batch_sampler=batch_sampler_train)
    if val_dataset is not None:
        val_dataloader = data_loader_factory(dataset=val_dataset,shuffle=True,batch_size=args.batch_size_val)
    else:
        val_dataloader = val_dataset

    return train_dataloader, val_dataloader, norm_stats


# def load_sample_data(data_idx, args):
#     '''Load sample data for DPMM training.
#     TODO: 这里的data_lenghts需要是后续多任务数据集的每个任务数据的长度列表。
#     '''
#     global train_dataset
#     global batch_sampler_train
#     global train_len_list
#     global data_loader_factory
#     ### calcu global index
#     data_lengths = train_len_list
#     if len(data_lengths) ==  1:
#         global_indices = data_idx
#     else:
#         raise NotImplementedError("Multi-task data loading not implemented yet.")
    
#     dpmm_batchsets = Subset(train_dataset, global_indices)
#     #print('wyx debug: subset len', len(dpmm_batchsets))
    
#     # sample_dataloader = DataLoader(
#     #                     dpmm_batchsets,
#     #                     batch_size=args.batch_size_train,
#     #                     num_workers=1,
#     #                     pin_memory=True,
#     #                     shuffle=False,
#     #                 )
#     sample_dataloader = data_loader_factory(dataset=dpmm_batchsets,
#                                             shuffle=False,
#                                             batch_size=args.batch_size_train)
#     return sample_dataloader