"""
MOE2 模型测试脚本 — PM2.5 单变量版本

特点:
    - 损失函数: MSE
    - 模型输出: (bs, T, N, 1) 直接输出 T 步 PM2.5 (非自回归)
    - res_dict 字段: 'x', 'y', 'fc0_time', 'met', 'step', 'mask'
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn import MSELoss
from torch.cuda.amp import autocast, GradScaler
from torch.nn.utils import clip_grad_norm_
import matplotlib.pyplot as plt

from main.utils.commn import get_local_rank, get_rank, distributed
from main.utils.checkpoint import save_checkpoint

from .utils import criterion, plot_time_series_figures, update_static_metrics, evaluate_and_save_sudden_change

use_gpu = torch.cuda.is_available()
device = "cuda" if use_gpu else "cpu"


# ============================================================
# 逐变量 RMSE / MAE / SMAPE
# ============================================================
def vars_rmse_mae(predictions, targets):
    """
    Args:
        predictions: (bs, N, D)
        targets:     (bs, N, D)
    Returns:
        rmse:  (D,) 逐变量 RMSE
        mae:   (D,) 逐变量 MAE
        smape: (D,) 逐变量 SMAPE
    """
    mse = torch.mean((predictions - targets) ** 2, dim=(0, 1))
    rmse = torch.sqrt(mse)
    mae = torch.mean(torch.abs(predictions - targets), dim=(0, 1))
    abs_diff = torch.abs(predictions - targets)
    denom = (torch.abs(predictions) + torch.abs(targets)) / 2.0
    eps = 1e-8
    ratio = torch.where(denom < eps, torch.zeros_like(abs_diff), abs_diff / denom)
    smape = torch.mean(ratio, dim=(0, 1))
    return rmse, mae, smape


# ============================================================
# 测试主函数
# ============================================================
def test_onepart(cfg, model, valid_loader, istep, static_lines=[], static_dict={}):
    model.eval()
    all_fc0_time = []

    # 按时间步分别收集预测和标签
    all_pred_dict = {inum: [] for inum in range(1, istep + 1)}
    all_labs_dict = {inum: [] for inum in range(1, istep + 1)}

    for batch_num, res_dict in enumerate(valid_loader):

        # ---- MOE2 前向传播: (bs, T, N, D) → (bs, T, N, 1) ----
        pred, _ = model.forward_res_dict(res_dict)
        y = res_dict['y']
        mask = res_dict['mask']

        # 反归一化每个时间步
        h1_step_ls = list(range(1, res_dict['step'][0] + 1))

        pred = pred.detach().cpu()
        y = y.detach().cpu()

        for i in h1_step_ls:
            ir_labs = cfg.data_cfg.data_trans.innorm_data(
                y[:, i - 1, :, :], cfg.out_vars_index)
            ir_outs = cfg.data_cfg.data_trans.innorm_data(
                pred[:, i - 1, :, :], cfg.out_vars_index)
            ir_outs = torch.clamp(ir_outs, min=0)
            all_pred_dict[i].append(ir_outs.cpu())
            all_labs_dict[i].append(ir_labs.cpu())

        # 时间信息
        fc0_time = res_dict['fc0_time']
        fc0_time_timestamp = [pd.to_datetime(t, format='%Y%m%d%H') for t in fc0_time]
        all_fc0_time.extend(fc0_time_timestamp)

        if batch_num % 20 == 0:
            cfg.logger.info(
                '[LOCAL_RANK %d Var %s Test ] ||| Batch %d ||| MaxMemory %dMB' %
                (get_local_rank(),
                 ' '.join(cfg.out_vars),
                 batch_num,
                 torch.cuda.max_memory_allocated(device) / 1024 ** 2))

    # ---- 按时间步汇总统计 ----
    for istep_ in range(1, res_dict['step'][0] + 1):
        all_pred = torch.concat(all_pred_dict[istep_], dim=0)
        all_labs = torch.concat(all_labs_dict[istep_], dim=0).to(torch.float32)

        RMSE_vars, MAE_vars, SMAPE_vars = vars_rmse_mae(all_pred, all_labs)
        mae, mse, rmse = criterion(all_pred, all_labs)

        head_ = ['   vars   ']
        info_ = ['{:^10}'.format(ivar) for ivar in cfg.out_vars]
        head_.extend(info_)
        head_ = ' ||| '.join(head_)
        cfg.logger.info(head_)
        static_lines.append(head_)

        head_ = [f'step{istep_} RMSE  ']
        update_static_metrics(static_dict, istep_, RMSE_vars, MAE_vars, SMAPE_vars)
        info_ = ['{:^10.4f}'.format(ivar.item()) for ivar in RMSE_vars]
        head_.extend(info_)
        head_ = ' ||| '.join(head_)
        cfg.logger.info(head_)
        static_lines.append(head_)

        head_ = [f'step{istep_} MAE  ']
        info_ = ['{:^10.4f}'.format(ivar.item()) for ivar in MAE_vars]
        head_.extend(info_)
        head_ = ' ||| '.join(head_)
        cfg.logger.info(head_)
        static_lines.append(head_)
        
        head_ = [f'step{istep_} SMAPE  ']
        info_ = ['{:^10.4f}'.format(ivar.item()) for ivar in SMAPE_vars]
        head_.extend(info_)
        head_ = ' ||| '.join(head_)
        cfg.logger.info(head_)
        static_lines.append(head_)

        static_lines.append('\n')

        # ---- 保存结果 ----
        all_fc0_time_arr = np.array(all_fc0_time)
        all_time_arr = np.array(all_fc0_time) + pd.Timedelta(f'{int(istep_ * cfg.freq)}H')
        all_pred_np = all_pred.detach().cpu().numpy()
        all_labs_np = all_labs.cpu().numpy()
        city_num = all_pred_np.shape[1]

        for inum, ivar in enumerate(cfg.out_vars):
            for idx in range(city_num):
                folder_save_path = os.path.join(cfg.result_dir, 'result', f'step{istep_}', ivar)
                Path(folder_save_path).mkdir(parents=True, exist_ok=True)
                city_pred = all_pred_np[:, idx, inum]
                city_gt = all_labs_np[:, idx, inum]
                cfg.logger.info(f' [Data Info] ||| {ivar} has sample {city_gt.shape[0]} ')
                result_city = dict(fc0_time=all_fc0_time_arr, time=all_time_arr,
                                   preds=city_pred, gts=city_gt)
                result_pd = pd.DataFrame(result_city)
                file_save_path = os.path.join(folder_save_path,
                                              f'city_{cfg.data_cfg.grid_ls[idx]}.csv')
                result_pd.to_csv(file_save_path, index=False)
                cfg.logger.info(f'[Result Save at]||| {file_save_path}')

    evaluate_and_save_sudden_change(
        cfg, all_pred_dict, all_labs_dict,
        static_lines=static_lines, static_dict=static_dict,
    )
    return static_lines
