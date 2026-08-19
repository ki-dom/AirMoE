import os
import random
import sys
sys.path.append('../')
sys.path.append('../../')
import argparse
import importlib
import numpy as np
import matplotlib.pyplot as plt
import torch
# from thop import profile
import torch.distributed as dist

from main.utils.commn import distributed, save_config, TimeCounter, __mkdir__
from main.utils.commn import get_local_rank, get_rank, count_parameters, format_num_parameters, res_dict
from main.data_utils import build_dataloader

from main.utils.checkpoint import save_checkpoint, load_checkpoint, load_checkpoint_base_on_model, load_checkpoint_mixprec_model

from main.model import build_model
from main.model.optimizer import build_optimizer, WarmupScheduler, model_forzen, model_unforzen
from main.model.optimizer import update_optimizer_lr, build_scheduler
from main.model.optimizer import build_base_optimizer, set_param_groups_with_lr, print_model_lrs

use_gpu = torch.cuda.is_available()
device = "cuda" if use_gpu else "cpu"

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

def set_random_seed(seed):
    # 设置 Python 内置的随机数生成器的种子
    random.seed(seed)

    # 设置 Numpy 随机数生成器的种子
    np.random.seed(seed)

    # 设置 PyTorch 随机数生成器的种子
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # 如果使用多个 GPU 进行训练，设置所有 GPU 的随机数生成器种子
    torch.cuda.manual_seed_all(seed)
    # 设置 PyTorch 的随机数生成器的确定性选项
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def draw_loss(loss_all,  epoch, cfg, name, val_loss_epochs=None):
    plt.figure()
    plt.plot(range(len(loss_all)), loss_all, label='train')
    if val_loss_epochs is not None:
        plt.plot(range(len(val_loss_epochs)), val_loss_epochs, label='valid')
    plt.legend()
    plt.xlabel(name)
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.title(f'Training Loss')
    s_name = os.path.join(cfg.work_dir, 'logs', 'imgs', f'loss_img_{name}.png')
    __mkdir__(s_name)
    plt.savefig(s_name)
    plt.close()
    cfg.logger.info(f'[Save Loss imgs Successed Epoch {epoch} ] ||| {s_name}]')

def __init__():
    parser = argparse.ArgumentParser()

    parser.add_argument('--configs', type=str, default='stageDone_1127_cross_regression_quantileLoss_pretrain_finetune_fuxi_sha_natCtrl_dataioUpdate_v1')
    parser.add_argument('--config_pkg', type=str, default='configs_SH',
                        help='Config package under main/, e.g. configs_SH or configs_BJ')
    parser.add_argument("--local_rank", type=int, default=0, help="Local rank for distributed training")

    args = parser.parse_args()
    module_name = 'main.' + args.config_pkg + '.' + args.configs
    xconfig = importlib.import_module(module_name)

    save_config(module_name, xconfig.work_dir)
    __mkdir__(os.path.join(xconfig.work_dir, 'model_base', 'o.pth'))
    xconfig.logger.info('[Work Dir]: ' + xconfig.work_dir)
    xconfig.logger.info('[Configs]: ' + module_name)
    # torch.manual_seed(xconfig.rand_seed)
    # random.seed(xconfig.rand_seed)
    set_random_seed(xconfig.rand_seed)
    if use_gpu:
        torch.cuda.set_device(args.local_rank)
        # torch.set_num_threads(2)
    # gpu = int(os.environ['LOCAL_RANK'])
    if distributed():
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        dist.init_process_group(backend='nccl',
                                world_size=world_size,
                                rank=rank,
                                init_method='env://'
                                )
    # print_environment_variables(xconfig)
    return xconfig

def main():
    cfg = __init__()

    model = build_model(cfg)

    model.cuda() if use_gpu else model.cpu()

    num_params = count_parameters(model)
    cfg.logger.info('[ Model Parameters ] ||| {} ({:,})'.format(
        format_num_parameters(num_params), num_params))

    if distributed():
        model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[get_local_rank()],
                output_device=get_local_rank(),
                broadcast_buffers=False,
                find_unused_parameters=True
                # find_unused_parameters=False
                )
    optimizer = build_optimizer(cfg, model)

    start_epoch = 0
    start_part = 0
    batch_nums = 0
    if cfg.resume_model is not None:
        model, optimizer, scheduler, plan = load_checkpoint(cfg.resume_model, model, optimizer, scheduler)
        start_epoch = plan['epoch']
        start_part = plan['part']
        cfg.logger.info(f'[Resume Model] ||| {cfg.resume_model} ')
    elif cfg.pre_model is not None:
        model, _, _ , _ = load_checkpoint(cfg.pre_model, model)
        cfg.logger.info(f'[Pre Model] ||| {cfg.pre_model} ')
    for istep in cfg.step_ls:
        train_loader = build_dataloader(cfg, cfg.train_list_dict[istep], train=True)
        start_epoch = cfg.start_epoch
        epoch_batch_num = len(train_loader)
        time_counter = TimeCounter(start_epoch, cfg.num_epochs, epoch_batch_num)
        time_counter.reset()
        valid_loader = build_dataloader(cfg, cfg.valid_list_dict[istep], train=False)
        batch_num = len(train_loader.batch_sampler)
        scheduler = build_scheduler(cfg, optimizer, epoch_batch_num, int(epoch_batch_num/3))

        warmup = None
        if cfg.warmup:
            warmup = WarmupScheduler(cfg, optimizer, stop_lr=cfg.learning_rate, warmup_steps=int(epoch_batch_num/3))

        cfg.logger.info('{:#^75}'.format(' Data Information '))
        cfg.logger.info(f'[DATA INFO] ||| [All Batch Num] {batch_num} ||| [Batch Size] {cfg.batch_size} ||| [Num of samples] {len(train_loader.dataset)} ')
        cfg.logger.info('{:#^75}'.format(' Data Information '))

        # loss_epochs = torch.zeros(cfg.num_epochs, 3)
        # valid_loss_epochs = torch.zeros(cfg.num_epochs, 3)
        loss_fac = ['All', 'APL', 'MET']
        loss_batch = []

        train_module = f'main.api.{cfg.train_method}'

        train_onepart = import_from(train_module, 'train_onepart')
        valid_onepart = import_from(train_module, 'valid_onepart')

        epoch_count = 0

        lr_ls = []
        loss_ = []
        loss_all = []
        loss_dict = {}
        epoch_loss_ = torch.zeros(cfg.num_epochs, 1)
        valid_loss_epochs_ = torch.zeros(cfg.num_epochs, 1)
        for iepoch in range(start_epoch, cfg.num_epochs):
            model, batch_nums, loss_, loss_all, loss_epoch = train_onepart(cfg, model, train_loader, optimizer, scheduler, iepoch, batch_nums, time_counter, warmup, lr_ls=lr_ls, loss_=loss_, loss_all=loss_all, loss_dict=loss_dict)
            save_file = os.path.join(cfg.work_dir, 'model', 'epoch_{}.pth'.format(iepoch))
            save_checkpoint(save_file, model, iepoch, optimizer, scheduler)
            cfg.logger.info('[Save Model]: ' + os.path.join(cfg.work_dir, 'model', 'epoch_{}.pth'.format(iepoch)))
            valid_loss = valid_onepart(cfg, model, valid_loader)
            epoch_loss_[iepoch] = torch.tensor(loss_epoch).mean(dim=0)
            valid_loss_epochs_[iepoch] = valid_loss.mean(dim=0)
            # loss_batch.extend(loss_)

            if get_rank() == 0:
                # draw_loss(loss_batch, iepoch, cfg, 'Batches')
                if iepoch > 5:
                    draw_loss(epoch_loss_, iepoch, cfg, 'Epoches', valid_loss_epochs_)

            epoch_count += 1

if __name__ == '__main__':
    main()