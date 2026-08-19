import importlib
import random
import torch
from datetime import datetime, timedelta
from torch.utils.data import DataLoader, Sampler, BatchSampler, SubsetRandomSampler, SequentialSampler,RandomSampler
from torch.utils.data.distributed import DistributedSampler

from main.utils.commn import distributed, get_rank



def import_from(module_name, name):
    """
    动态地从指定模块导入一个具体的对象。
    
    参数:
    - module_name: 字符串，指定模块的名称。
    - name: 字符串，需要从模块中导入的对象名称。

    返回:
    - 导入的对象。
    """
    module = importlib.import_module(module_name)
    return getattr(module, name)


def build_dataloader(cfg, time_ls, train=True):

    data_method = cfg.data_method
    
    module = f'main.data_utils.{data_method}'
    
    MissionDataset = import_from(module, 'MissionDataset')
    
    dataset = MissionDataset(cfg, time_ls)
    if distributed():
        world_size = torch.cuda.device_count()  # 或者你指定的 GPU 数量
        rank = get_rank()
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=train)
    else:
        ind_ls = list(range(len(dataset)))
        if train:
            # random.seed(epoch)
            # random.shuffle(ind_ls)
            # sampler = SubsetRandomSampler(ind_ls)
            sampler = RandomSampler(dataset)

        else:
            sampler = SequentialSampler(dataset)
    if train:
        batch_size = cfg.batch_size
    else:
        batch_size = 8
    dataLoader = DataLoader(dataset = dataset,
                            sampler = sampler,
                            batch_size = batch_size,
                            num_workers = cfg.num_workers,
                            pin_memory = True)
    return dataLoader
    
    