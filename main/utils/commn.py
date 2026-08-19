import os
import torch
import torch.distributed as dist    
import importlib


def dist_judge():
    if torch.distributed.is_initialized():
        # 分布式训练模式
        global_rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        local_rank = int(os.environ['LOCAL_RANK']) if 'LOCAL_RANK' in os.environ else None

        if world_size > 1:
            # 多节点多卡训练
            print(f"Multi-node multi-GPU training. Global Rank: {global_rank}, World Size: {world_size}, Local Rank: {local_rank}")
        else:
            # 单机多卡训练
            print(f"Single-node multi-GPU training. Global Rank: {global_rank}, World Size: {world_size}, Local Rank: {local_rank}")
        return True
    else:
        # 非分布式训练
        print("Single-GPU training.")
        return False
    
    
def distributed():
    num_gpus = int(os.environ['WORLD_SIZE']) if "WORLD_SIZE" in os.environ else 1
    distributed = num_gpus > 1
    return distributed
    
    
def get_rank():
    if not dist.is_available():
        return 0
    if not dist.is_initialized():
        return 0
    return dist.get_rank()


def get_local_rank():
    if 'LOCAL_RANK' not in os.environ:
        return get_rank()
    else:
        return int(os.environ['LOCAL_RANK'])


def synchronize():
    '''
    Helper function to synchronize among all processes when using distributed training
    '''
    if not dist.is_available():
        return
    if not dist.is_initialized():
        return
    world_size = dist.get_world_size()
    if world_size == 1:
        return
    dist.barrier()


def __mkdir__(file_name):
    dir_name = os.path.dirname(file_name)
    if not os.path.exists(dir_name):
        try:
            os.makedirs(dir_name)
        except:
            pass


import os

class FileUtils(object):
    def __init__(self):
        super().__init__()
    pass

    @staticmethod
    def makedir(dirs):
        if not os.path.exists(dirs):
            os.makedirs(dirs)

    @staticmethod
    def makefile(dirs, filename):
        f = open(os.path.join(dirs, filename), "a")
        f.close()
    
    def make_updir(file_name):
        dir_name = os.path.dirname(file_name)
        if not os.path.exists(dir_name):
            os.makedirs(dir_name) 
            
            
import time
import datetime
from datetime import datetime, timedelta

class TimeCounter:
    def __init__(self, start_epoch, num_epochs, epoch_iters):
        self.start_epoch = start_epoch
        self.num_epochs = num_epochs
        self.epoch_iters = epoch_iters
        self.start_time = None
        
    def reset(self):
        self.start_time = time.time()
        
    def step(self, epoch, batch):
        used = time.time() - self.start_time
        finished_batch_nums = (epoch - self.start_epoch) * self.epoch_iters + batch
        batch_time_cost = used / finished_batch_nums
        total = (self.num_epochs - self.start_epoch) * self.epoch_iters * batch_time_cost
        left = total - used
        return str(timedelta(seconds=left))
        

def folder_mkdir(file_path):
    if os.path.exists(file_path) is False and get_rank() == 0:
        try:
            os.makedirs(file_path)
        except:
            print(f'[LOCAL RANK {get_rank()}] {file_path} is  exist')


import shutil

def save_config(module_name, work_dir):
    '''
    Helper function to save the config setting
    '''
    import datetime
    log_path = os.path.join(work_dir, 'logs')
    folder_mkdir(work_dir)
    if get_rank() == 0:
        # datestr = datetime.datetime.now().strftime('%Y%m%d%H')
        datestr = (datetime.datetime.now() + datetime.timedelta(hours=8)).strftime("%Y%m%d%H")
        save_path = os.path.join(log_path, f"{datestr}_config.py")
        ori_config_path = module_name.replace('.','/') + '.py'
        __mkdir__(save_path)
        shutil.copyfile(ori_config_path, save_path)    
        
        
        
import logging
from datetime import datetime, timedelta



def beijing(sec, what):
    beijing_time = datetime.now() + timedelta(hours=8)
    return beijing_time.timetuple()

logging.Formatter.converter = beijing

def __mkdir__(file_name):
    dir_name = os.path.dirname(file_name)
    if not os.path.exists(dir_name):
        try:
            os.makedirs(dir_name)
        except:
            pass


def create_logger(save_path, type='Train'):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    now = (datetime.now() + timedelta(hours=8)).strftime("%Y%m%d%H")
    log_file = f'{save_path}/logs/{type}_log_{now}.log'
    # import pdb;pdb.set_trace()
    try:
        __mkdir__(log_file)
    except:
        pass
    fileinfo = logging.FileHandler(log_file)

    controshow = logging.StreamHandler()
    controshow.setLevel(logging.INFO)

    formatter = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s")
    fileinfo.setFormatter(formatter)
    controshow.setFormatter(formatter)

    logger.addHandler(fileinfo)
    logger.addHandler(controshow)
    return logger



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


import torch
import torch.nn as nn

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_num_parameters(num_params):
    """将参数量格式化为 K / M / B 可读字符串。"""
    if num_params >= 1e9:
        return f'{num_params / 1e9:.2f}B'
    if num_params >= 1e6:
        return f'{num_params / 1e6:.2f}M'
    if num_params >= 1e3:
        return f'{num_params / 1e3:.2f}K'
    return str(num_params)

# def register_hooks(module):
#     """递归注册hooks到所有模块"""
#     global total_flops  # 使用全局变量

#     # 定义hook函数
#     def hook(module, input, output):
#         nonlocal total_flops
#         if isinstance(module, nn.Conv2d):
#             # 计算卷积层FLOPs
#             batch_size, _, out_height, out_width = output.shape
#             kernel_height, kernel_width = module.kernel_size
#             in_channels = module.in_channels
#             out_channels = module.out_channels
#             groups = module.groups
#             flops_per_instance = (kernel_height * kernel_width * in_channels / groups) * out_channels
#             total_flops += flops_per_instance * out_height * out_width * batch_size
#         elif isinstance(module, nn.Linear):
#             # 计算全连接层FLOPs
#             in_features = module.in_features
#             out_features = module.out_features
#             total_flops += in_features * out_features * input[0].size(0)

#     # 注册hook到当前模块
#     module.register_forward_hook(hook)

#     # 递归调用此函数注册子模块的hook
#     for child in module.children():
#         register_hooks(child)

# def count_flops(model, inputs):
#     # 全局FLOPs计数器初始化
#     global total_flops
#     total_flops = 0

#     # 注册hooks
#     register_hooks(model)

#     # 使用随机生成的输入数据通过模型进行一次前向传播
#     with torch.no_grad():
#         # test_input = torch.randn(input_size)
#         model(inputs)

#     # 返回计算的FLOPs
#     return total_flops


use_gpu = torch.cuda.is_available()
device = "cuda" if use_gpu else "cpu"

res_dict = {
        'ems_inner_fc0' : torch.randn((1, 1, 8, 69, 109)).to(device),

        'met': torch.randn((1, 2, 20, 69, 109)).to(device),
        'interp_met': torch.randn((1, 7, 20, 69, 109)).to(device),
        
        'step': torch.tensor([[1]]).to(device),
        'fc0str': ['2018071708'],
        'fcstr': ['2018071714'] ,
        
        'out_index': [[0, 1, 2, 3, 4, 5]],
        
        'apl_fc0-0': torch.randn((1, 75, 6)).to(device),
        'apl_fc0-1': torch.randn((1, 75, 6)).to(device),
        'apl_fc': torch.randn((1, 75, 6)).to(device), 
        'inter_labs': torch.randn((1, 75, 7, 6)).to(device),
        'inter_mask': torch.randn((1, 75, 7, 6)).to(device),
}
