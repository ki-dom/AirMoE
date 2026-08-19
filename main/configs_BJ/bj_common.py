"""北京实验共享配置片段。"""

import os
import pandas as pd
import numpy as np
import torch

from main.configs_SH.utils import create_logger, load_stat_info, Norm2UnNorm

use_gpu = torch.cuda.is_available()
device = 'cuda' if use_gpu else 'cpu'

out_vars = ['PM2.5']
inp_vars = ['SO2', 'NO2', 'PM10', 'PM2.5', 'CO', 'O3']
all_vars = ['AQI', 'SO2', 'NO2', 'PM10', 'PM2.5', 'CO', 'O3']
out_vars_index = [all_vars.index(ivar) for ivar in out_vars]
inp_vars_index = [all_vars.index(ivar) for ivar in inp_vars]

freq = 3
init_freq = 3
step_ls = [24]

region_dict = {
    'inner': {
        'lat0p1': np.linspace(41.0, 39.0, 21),
        'lon0p1': np.linspace(115.0, 118.0, 31),
        'resolution': '0p1',
    },
    'outer': {
        'lat0p1': np.linspace(41.0, 39.0, 21),
        'lon0p1': np.linspace(115.0, 118.0, 31),
        'resolution': '0p1',
    },
}

BJ_APL_DIR = 'data_rap/AirPollution/Station_data/Beijing/beijing_qc_stat2grid'
BJ_PRB_DIR = 'data_preprocess/station_code/Beijing/basic_info/pros_time'
BJ_MET_DIR = 'data_rap/meo/beijing/npz'

NUM_STATIONS = 35
MOE_MET_CHANNELS = 24 * 5
MOE_MET_H = 21
MOE_MET_W = 31

# 2017 年站点最近邻采样 [T(°C), P(hPa), RH(%), ws(km/h), wd(deg)] 的 mean/std
# 统计文件: data_rap/meo/beijing/npz/beijing_station_met5_mean_std_2017.npz
BJ_MET5_TEMP_MEAN = 13.3695
BJ_MET5_TEMP_STD = 11.7492
BJ_MET5_PRES_MEAN = 1000.1345
BJ_MET5_PRES_STD = 21.1353
BJ_MET5_RH_MEAN = 40.6559
BJ_MET5_RH_STD = 21.2102
BJ_MET5_WIND_MEAN = [31.8483, 184.3537]
BJ_MET5_WIND_STD = [21.5626, 99.4550]

rand_seed = 2024
num_workers = 1
num_labels = len(out_vars)


def make_data_cfg(years):
    years_list = list(years)

    class _DataCfg:
        # MOE 等：z-score 网格气象
        met_inner = [f'{BJ_MET_DIR}/beijing_0p1_{iyear}_{iyear}.npz' for iyear in years_list]
        # AirPhyNet/DualODE/AirFormer/PM25GNN：原始物理量气象
        met_inner_unnorm = [
            f'{BJ_MET_DIR}/beijing_0p1_{iyear}_{iyear}_unnorm.npz' for iyear in years_list
        ]
        met_outer = met_inner
        apl_inner = []
        apl_outer = []
        apl_csv_dir = BJ_APL_DIR
        apl_inner_stat = os.path.join(apl_csv_dir, 'npz_unnorm')
        years = years_list
        lon_lat_info, grid_ls = load_stat_info(apl_csv_dir)
        mean_df = pd.read_csv(os.path.join(apl_csv_dir, 'mean_grid_df.csv'), index_col=0)
        std_df = pd.read_csv(os.path.join(apl_csv_dir, 'std_grid_df.csv'), index_col=0)
        data_trans = Norm2UnNorm(mean_df, std_df, grid_ls, all_vars)
        apl_inner_mean_nc = None
        apl_inner_std_nc = None
        apl_inner_mean_max = None
        apl_outer_mean_nc = None
        apl_outer_std_nc = None
        apl_outer_mean_max = None
        region_dict = region_dict

        def __init__(self):
            pass

    return _DataCfg()


def get_bj_prb_met_apl_time_ls(prb_dir=BJ_PRB_DIR, years=(2017, 2018)):
    """加载北京缺测列表与 npz 有效时间键（气象已为本地时，不做 +8H 偏移）。"""
    met_prb_dict = {}
    apl_prb_dict = {}
    for ifn in os.listdir(prb_dir):
        path = os.path.join(prb_dir, ifn)
        if not os.path.isfile(path):
            continue
        with open(path, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]
        if 'met_' in ifn:
            for line in lines:
                met_prb_dict[line] = 0
        elif 'qpl_' in ifn:
            for line in lines:
                apl_prb_dict[line] = 0

    valid_aq_keys = set()
    aq_dir = os.path.join(BJ_APL_DIR, 'npz_unnorm')
    for year in years:
        fn = os.path.join(aq_dir, f'{year}.npz')
        if os.path.exists(fn):
            valid_aq_keys.update(np.load(fn, allow_pickle=True).files)

    valid_met_keys = set()
    for year in years:
        fn = os.path.join(BJ_MET_DIR, f'beijing_0p1_{year}_{year}.npz')
        if os.path.exists(fn):
            valid_met_keys.update(np.load(fn, allow_pickle=True).files)

    return met_prb_dict, apl_prb_dict, valid_aq_keys, valid_met_keys


def gene_bj_time_ls(
    time_ls,
    freq,
    step_ls,
    met_prb_dict,
    apl_prb_dict,
    valid_aq_keys,
    valid_met_keys=None,
    require_met=False,
    threshold=1.0,
):
    """
    北京时间样本列表：除缺测列表外，还要求时刻存在于 AQ npz；
    MOE 额外要求历史窗口气象键齐全。
    """
    time_step_dict = {}
    for itime in time_ls:
        fc0_str = itime.strftime('%Y%m%d%H')
        if fc0_str not in valid_aq_keys or fc0_str in apl_prb_dict:
            continue

        for T in step_ls:
            hist_ok = True
            for i in range(T):
                offset = -(T - 1 - i)
                hist_time = itime + pd.Timedelta(f'{int(offset * freq)}H')
                hist_str = hist_time.strftime('%Y%m%d%H')
                if hist_str not in valid_aq_keys or hist_str in apl_prb_dict:
                    hist_ok = False
                    break
                if require_met and valid_met_keys is not None:
                    if hist_str not in valid_met_keys or hist_str in met_prb_dict:
                        hist_ok = False
                        break
            if not hist_ok:
                continue

            fc_ok = True
            for i in range(1, T + 1):
                fc_time = itime + pd.Timedelta(f'{int(i * freq)}H')
                fc_str = fc_time.strftime('%Y%m%d%H')
                if fc_str not in valid_aq_keys or fc_str in apl_prb_dict:
                    fc_ok = False
                    break
            if not fc_ok:
                continue

            if require_met and valid_met_keys is not None:
                fc0_1_str = (itime - pd.Timedelta(f'{freq}H')).strftime('%Y%m%d%H')
                if fc0_str in met_prb_dict or fc0_1_str in met_prb_dict:
                    continue

            sample = [fc0_str, T]
            time_step_dict.setdefault(T, []).append(sample)

    return time_step_dict
