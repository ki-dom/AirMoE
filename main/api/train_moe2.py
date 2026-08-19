"""
MOE2 模型训练脚本 — PM2.5 单变量版本

特点:
    - 损失函数: MSE / SmoothL1 (带掩码, 由 cfg.loss_type 选择)
    - 模型输出: (bs, T, N, 1) 直接输出 T 步 PM2.5 (非自回归)
    - 数据加载: data_io_moe2.MOE2Dataset
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import MSELoss
from torch.cuda.amp import autocast, GradScaler
from torch.nn.utils import clip_grad_norm_
import matplotlib.pyplot as plt

from main.utils.commn import get_local_rank, get_rank, distributed
from main.utils.checkpoint import save_checkpoint

from .utils import draw_loss

use_gpu = torch.cuda.is_available()
device = "cuda" if use_gpu else "cpu"


# ============================================================
# MSE 损失 (带掩码)
# ============================================================
def mse_loss_with_mask(pred, target, mask):
    """
    Args:
        pred:   (bs, T, N, 1)  预测值
        target: (bs, T, N, 1)  真实值
        mask:   (bs, T, N, 1)  有效数据掩码 (1=有效, 0=缺失)
    Returns:
        loss: 标量
    """
    error = (pred - target) ** 2
    error = error * mask
    loss = error.sum() / mask.sum()
    return loss


# ============================================================
# SmoothL1 损失 (带掩码)
# ============================================================
def smooth_l1_loss_with_mask(pred, target, mask, beta=1.0):
    """
    Args:
        pred:   (bs, T, N, 1)  预测值
        target: (bs, T, N, 1)  真实值
        mask:   (bs, T, N, 1)  有效数据掩码 (1=有效, 0=缺失)
        beta:   SmoothL1 阈值, 同 torch.nn.SmoothL1Loss
    Returns:
        loss: 标量
    """
    error = F.smooth_l1_loss(pred, target, reduction='none', beta=beta)
    error = error * mask
    loss = error.sum() / mask.sum()
    return loss


def compute_train_loss(cfg, pred, target, mask):
    """根据 cfg.loss_type 选择训练损失函数。"""
    loss_type = getattr(cfg, 'loss_type', 'mse').lower()
    if loss_type == 'smooth_l1':
        beta = getattr(cfg, 'smooth_l1_beta', 1.0)
        return smooth_l1_loss_with_mask(pred, target, mask, beta=beta)
    if loss_type == 'mse':
        return mse_loss_with_mask(pred, target, mask)
    raise ValueError(f'Unsupported loss_type: {loss_type}')


# ============================================================
# 逐变量 RMSE / MAE
# ============================================================
def vars_rmse_mae(predictions, targets):
    """
    Args:
        predictions: (bs, T, N, D)
        targets:     (bs, T, N, D)
    Returns:
        rmse: (D,) 逐变量 RMSE
        mae:  (D,) 逐变量 MAE
    """
    mse = torch.mean((predictions - targets) ** 2, dim=(0, 1, 2))
    rmse = torch.sqrt(mse)
    mae = torch.mean(torch.abs(predictions - targets), dim=(0, 1, 2))
    return rmse, mae


def __makedir__(file_name):
    file_dir = os.path.dirname(file_name)
    if not os.path.exists(file_dir):
        try:
            os.makedirs(file_dir)
        except:
            pass


def line_out(fn, lines):
    __makedir__(fn)
    with open(fn, 'w') as file:
        file.write('\n'.join(lines))
    print(f'[Line Save] ||| {fn}')


# ============================================================
# 训练一个 epoch
# ============================================================
def train_onepart(cfg, model, train_loader, optimizer, scheduler, epoch, batch_nums, time_counter,
                  warmup=None, lr_ls=[], loss_all=[], loss_=[], loss_dict={}):
    model.train()
    loss_epoch = []
    loss_dict = {}

    for batch_num, res_dict in enumerate(train_loader):

        warmup_flag = False

        # ---- MOE2 前向传播: (bs, T, N, D) → (bs, T, N, 1) ----
        pred, _ = model.forward_res_dict(res_dict)
        y = res_dict['y'].to(pred)
        mask = res_dict['mask'].to(pred)

        # ---- 训练损失 (MSE / SmoothL1) ----
        loss = compute_train_loss(cfg, pred, y, mask)

        # ---- warmup ----
        if epoch == 0:
            if warmup is not None:
                if batch_num < warmup.steps:
                    warmup()
                    warmup_flag = True

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if cfg.scheduler == 'StepCosineLR':
            if warmup_flag:
                pass
            else:
                scheduler.step(batch_nums)
        batch_nums += 1
        lr_ls.append(optimizer.param_groups[0]['lr'])

        if batch_num % cfg.display_interval == 0:
            cfg.logger.info(
                '[LOCAL_RANK %d Epoch %d Batch %d ] ||| [lr: %.7f] [Loss: %.4f] ||| LeftTime %s MaxMemory %dMB' %
                (get_local_rank(),
                 epoch,
                 batch_num,
                 optimizer.param_groups[0]['lr'],
                 loss.item(),
                 time_counter.step(epoch + 1, batch_num),
                 torch.cuda.max_memory_allocated(device) / 1024 ** 2))

            # 打印逐变量 RMSE
            rmse_vars, mae_vars = vars_rmse_mae(pred.detach(), y)
            head_ = ['   vars   ']
            info_ = ['{:^5}'.format(ivar) for ivar in cfg.out_vars]
            head_.extend(info_)
            head_ = ' ||| '.join(head_)
            cfg.logger.info(head_)

            head_ = ['   RMSE   ']
            info_ = ['{:^5.2f}'.format(ivar.item()) for ivar in rmse_vars]
            head_.extend(info_)
            head_ = ' ||| '.join(head_)
            cfg.logger.info(head_)

            head_ = ['   MAE    ']
            info_ = ['{:^5.2f}'.format(ivar.item()) for ivar in mae_vars]
            head_.extend(info_)
            head_ = ' ||| '.join(head_)
            cfg.logger.info(head_)

        loss_all.append([loss.item(), 0, 0])
        loss_.append(loss.item())
        loss_epoch.append(loss.item())

    cfg.logger.info('{:#^75}'.format(' Loss Norm DATA Loss Info '))
    draw_loss(loss_, 'epoch_{}_{}'.format(epoch, batch_nums), cfg, 'Batches_all')

    prb_ls = []
    for ikey, ival in loss_dict.items():
        if ival > 0.7:
            prb_ls.append(ikey)
    save_dir = 'data_preprocess/station_code/NationCtrl/basic_info'
    save_fn = os.path.join(save_dir, f'epoch_{epoch}.txt')
    line_out(save_fn, prb_ls)
    draw_loss(lr_ls, epoch, cfg, name='Debug')
    return model, batch_nums, loss_, loss_all, loss_epoch


# ============================================================
# 验证
# ============================================================
def valid_onepart(cfg, model, valid_loader, max_batches=5):
    """
    Args:
        max_batches: 最多验证多少个 batch; None 表示跑完整 valid loader。
    """
    model.eval()
    loss_all = []

    with torch.no_grad():
        for batch_num, res_dict in enumerate(valid_loader):
            pred, _ = model.forward_res_dict(res_dict)
            y = res_dict['y'].to(pred)
            mask = res_dict['mask'].to(pred)

            loss = compute_train_loss(cfg, pred, y, mask)

            # 反归一化后计算 RMSE (取第一个时间步)
            y_innorm = cfg.data_cfg.data_trans.innorm_data(
                y[:, 0, :, :], cfg.out_vars_index)
            pred_innorm = cfg.data_cfg.data_trans.innorm_data(
                pred[:, 0, :, :], cfg.out_vars_index)
            pred_innorm = torch.clamp(pred_innorm, min=0)
            rmse = torch.sqrt(torch.mean((pred_innorm - y_innorm) ** 2))

            loss_all.append(loss.item())
            if batch_num % 5 == 0:
                cfg.logger.info(
                    '[LOCAL_RANK %d Valid ] ||| [Loss: %.4f] [ir_RMSE: %.4f] ||| MaxMemory %dMB' %
                    (get_local_rank(),
                     loss.item(),
                     rmse.item(),
                     torch.cuda.max_memory_allocated(device) / 1024 ** 2))

            if max_batches is not None and batch_num + 1 >= max_batches:
                break

    if not loss_all:
        return torch.tensor(float('inf'))
    loss_all = torch.tensor(loss_all).mean(dim=0)
    return loss_all
