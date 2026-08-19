import os
import random
import sys
sys.path.append('../')
sys.path.append('../../')
import pandas as pd
import argparse
import importlib
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.distributed as dist

from main.utils.commn import distributed, save_config, __mkdir__, import_from
from main.data_utils import build_dataloader
from main.utils.checkpoint import save_checkpoint, load_checkpoint
from main.model import build_model
from main.api.utils import plot_columns_as_subplots, build_metric_summary_dfs

use_gpu = torch.cuda.is_available()
device = "cuda" if use_gpu else "cpu"

def __init__():
    parser = argparse.ArgumentParser()

    parser.add_argument('--configs', type=str, default='stageDone_1127_cross_regression_quantileLoss_pretrain_finetune_sha_natCtrl_dataioUpdate_v1')
    parser.add_argument('--config_pkg', type=str, default='configs_SH',
                        help='Config package under main/, e.g. configs_SH or configs_BJ')
    parser.add_argument("--local_rank", type=int, default=0, help="Local rank for distributed training")

    args = parser.parse_args()

    module_name = 'main.' + args.config_pkg + '.' + args.configs
    xconfig = importlib.import_module(module_name)
    save_config(module_name, xconfig.result_dir)
    __mkdir__(os.path.join(xconfig.result_dir, 'model_base', 'o.pth'))
    xconfig.logger.info('[Work Dir]: ' + xconfig.result_dir)
    xconfig.logger.info('[Configs]: ' + module_name)
    torch.manual_seed(xconfig.rand_seed)
    random.seed(xconfig.rand_seed)

    if use_gpu:
        torch.cuda.set_device(args.local_rank)
        torch.set_num_threads(2)
    # gpu = int(os.environ['LOCAL_RANK'])
    if distributed():
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        dist.init_process_group(backend='nccl',
                                world_size=world_size,
                                rank=rank,
                                init_method='env://')
    return xconfig

def __makedir__(file_name):
    file_dir = os.path.dirname(file_name)
    if not os.path.exists(file_dir):
        os.makedirs(file_dir)

def line_out(fn, lines):
    __makedir__(fn)
    with open(fn, 'w') as file:
        file.write('\n'.join(lines))
    print(f'[Line Save] ||| {fn}')

def main():
    cfg = __init__()
    # import pdb;pdb.set_trace()
    cfg.logger.info('{:#^75}'.format(f' [Test Process] '))

    model = build_model(cfg)
    model, _, _, _ = load_checkpoint(cfg.eval_model, model)
    cfg.logger.info(f'[Eval Model] {cfg.eval_model} loaded')
    model.cuda() if use_gpu else model.cpu()
    # for istep in cfg.step_ls:
    static_lines = []
    static_dict = {'rmse': {}, 'mae': {}, 'smape': {}}
    for istep in cfg.test_step_ls:
        # train_loader = build_dataloader(cfg, cfg.train_list_dict[istep], train=True)
        test_loader = build_dataloader(cfg, cfg.test_list_dict[istep], train=False)
        batch_num = len(test_loader.batch_sampler)
        cfg.logger.info('{:#^75}'.format(f' Step{istep} Data Information '))
        cfg.logger.info(f'[DATA INFO] ||| [All Batch Num] {batch_num} ||| [Batch Size] 4 ||| [Num of samples] {len(test_loader.dataset)} ')
        cfg.logger.info('{:#^75}'.format(f' Step{istep} Data Information '))

        test_module = f'main.api.{cfg.test_module}'

        test_onepart = import_from(test_module, 'test_onepart')

        test_onepart(cfg, model, test_loader, istep, static_lines, static_dict)
    df_rmse, df_mae, df_smape, df_all = build_metric_summary_dfs(static_dict, cfg.out_vars)
    save_fn = os.path.join(cfg.result_dir, 'result', 'result_mult_summary.csv')
    __mkdir__(save_fn)
    df_all.to_csv(save_fn)
    save_fn_rmse = os.path.join(cfg.result_dir, 'result', 'result_mult_summary_rmse.csv')
    save_fn_mae = os.path.join(cfg.result_dir, 'result', 'result_mult_summary_mae.csv')
    save_fn_smape = os.path.join(cfg.result_dir, 'result', 'result_mult_summary_smape.csv')
    df_rmse.to_csv(save_fn_rmse)
    df_mae.to_csv(save_fn_mae)
    df_smape.to_csv(save_fn_smape)
    # Sudden Change（若 test_onepart 已写入 static_dict）
    sc = static_dict.get('sudden_change') or {}
    if sc:
        sc_rows = []
        for var, vals in sc.items():
            sc_rows.append({
                'Time': 'SuddenChange',
                'variable': var,
                'Test MAE': vals.get('mae'),
                'Test RMSE': vals.get('rmse'),
                'Test SMAPE': vals.get('smape'),
                'n_points': vals.get('n_points'),
            })
        df_sc = pd.DataFrame(sc_rows)
        save_fn_sc = os.path.join(cfg.result_dir, 'result', 'sudden_change_metrics.csv')
        __mkdir__(save_fn_sc)
        df_sc.to_csv(save_fn_sc, index=False)
        cfg.logger.info(f'[SuddenChange summary] {save_fn_sc}\n{df_sc}')
    save_fn = os.path.join(cfg.result_dir, 'result', 'result_mult_summary.png')
    plot_columns_as_subplots(df_rmse, 2, 3, save_fn)

if __name__ == '__main__':
    main()