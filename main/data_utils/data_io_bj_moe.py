"""
北京 MOE 数据加载 — 站点 npz + 北京网格气象 (5 通道, 无 ems)。

met 形状: (T*5, 21, 31)
"""

import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from main.configs_SH.utils import Norm2UnNorm

all_vars = ['AQI', 'SO2', 'NO2', 'PM10', 'PM2.5', 'CO', 'O3']
all_vars_index = [0, 1, 2, 3, 4, 5, 6]
MET_CHANNELS = 5


def load_npz(fn):
    loaded_data = np.load(fn, allow_pickle=True)
    return {key: val for key, val in loaded_data.items()}


class DataRead(object):
    def __init__(self, cfg):
        self.apl_csv_dir = cfg.data_cfg.apl_inner_stat
        self.data_trans = cfg.data_cfg.data_trans
        self.inp_vars = cfg.inp_vars
        self.out_vars = cfg.out_vars
        self.inp_vars_index = [all_vars.index(ivar) for ivar in cfg.inp_vars]
        self.out_vars_index = [all_vars.index(ivar) for ivar in cfg.out_vars]
        self.met_inner = self._load_met_data(cfg.data_cfg.met_inner)
        self.npzs = self._load_npz_data(cfg.data_cfg.years)

    def _load_met_data(self, fns):
        data = {}
        for ifn in fns:
            loaded = np.load(ifn, allow_pickle=True)
            data.update({key: loaded[key] for key in loaded})
        return data

    def _load_npz_data(self, years):
        npzs = {}
        for iyear in years:
            ifn = os.path.join(self.apl_csv_dir, f'{iyear}.npz')
            npzs.update(load_npz(ifn))
        return npzs

    def _load_station(self, time_str):
        idf = self.npzs[time_str]
        idf = np.clip(idf, a_min=0, a_max=None)
        iarr = self.data_trans.norm_data(idf, all_vars_index)
        arr = iarr[:, :, self.inp_vars_index]
        if arr.ndim == 3:
            arr = arr[0]
        return arr.astype(np.float32)

    def _load_label(self, time_str):
        idf = self.npzs[time_str]
        idf = np.clip(idf, a_min=0, a_max=None)
        iarr = self.data_trans.norm_data(idf, all_vars_index)
        arr = iarr[:, :, self.out_vars_index]
        if arr.ndim == 3:
            arr = arr[0]
        return arr.astype(np.float32)

    def _load_met_hist(self, hist_time_strs):
        met_ls = []
        for ts in hist_time_strs:
            if ts not in self.met_inner:
                raise KeyError(f'Missing met key {ts}')
            met_ls.append(self.met_inner[ts].astype(np.float32))
        return np.concatenate(met_ls, axis=0)


class MOE2BJDataset(Dataset):
    """北京 MOE 数据集。"""

    def __init__(self, cfg, time_ls):
        self.datas = DataRead(cfg)
        self.time_ls = time_ls
        self.freq = cfg.freq
        self.out_vars_index = [all_vars.index(ivar) for ivar in cfg.out_vars]
        self.inp_vars_index = [all_vars.index(ivar) for ivar in cfg.inp_vars]
        self.data_trans = cfg.data_cfg.data_trans

    def _load_station(self, time_str):
        return self.datas._load_station(time_str)

    def _load_label(self, time_str):
        return self.datas._load_label(time_str)

    def get_sample(self, time_ls):
        fc0_str = time_ls[0]
        T = int(time_ls[1])
        fc0_timestamp = pd.to_datetime(fc0_str, format='%Y%m%d%H')

        hist_time_strs = [
            (fc0_timestamp - pd.Timedelta(f'{int((T - 1 - i) * self.freq)}H')).strftime('%Y%m%d%H')
            for i in range(T)
        ]
        fc_time_strs = [
            (fc0_timestamp + pd.Timedelta(f'{int((i + 1) * self.freq)}H')).strftime('%Y%m%d%H')
            for i in range(T)
        ]

        x = np.stack([self._load_station(ts) for ts in hist_time_strs], axis=0)
        y = np.stack([self._load_label(ts) for ts in fc_time_strs], axis=0)
        mask = (~np.isnan(y)).astype(np.float32)
        y = np.nan_to_num(y, nan=0)
        met = self.datas._load_met_hist(hist_time_strs)

        return {
            'x': x,
            'y': y,
            'fc0_time': fc0_str,
            'met': met,
            'step': T,
            'mask': mask,
        }

    def __getitem__(self, index):
        return self.get_sample(self.time_ls[index])

    def __len__(self):
        return len(self.time_ls)


MissionDataset = MOE2BJDataset
