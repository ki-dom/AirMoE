"""
MOE2 模型数据加载器 (Data I/O) — PM2.5 单变量版本

与 data_io_moe.py 的区别:
    - 标签 y / mask 为 (T, N, 1) (out_vars = ['PM2.5'])
    - 气象只用历史窗口: T 个历史时刻 met (各 12 通道) + ems (8 通道)
      → (T*12 + 8, H, W)  (原版用未来预测气象)

每条样本格式: [fc0_str, T]
    - fc0_str:  历史窗口最后一个时间点 'YYYYMMDDHH'
    - T:        时间步数 (输入=输出=T)

历史窗口: [fc0 - (T-1)*freq, fc0 - (T-2)*freq, ..., fc0]
预测窗口: [fc0 + freq, fc0 + 2*freq, ..., fc0 + T*freq]
"""

import os
import numpy as np
import pandas as pd
import xarray as xr
import torch
from torch.utils.data import Dataset

from .utils import __makedir__
from main.configs_SH.utils import load_stat_info, Norm2UnNorm


# ============================================================
# 全局变量
# ============================================================
apl_vars = ['AQI', 'SO2', 'NO2', 'PM10', 'PM2.5', 'CO', 'O3',
            'emsbc', 'emsoc', 'emsso2', 'emsn2o', 'emsnh3', 'emsnmvocs', 'emsnox', 'emsco']
ems_vars = ['emsbc', 'emsoc', 'emsso2', 'emsn2o', 'emsnh3', 'emsnmvocs', 'emsnox', 'emsco']
all_vars = ['AQI', 'SO2', 'NO2', 'PM10', 'PM2.5', 'CO', 'O3']
all_vars_index = [0, 1, 2, 3, 4, 5, 6]


def load_npz(fn):
    loaded_data = np.load(fn, allow_pickle=True)
    restored_data = {key: ival for key, ival in loaded_data.items()}
    return restored_data


# ============================================================
# DataRead — 数据读取与预处理
# ============================================================
class DataRead(object):
    def __init__(self, cfg):
        self.apl_vars = cfg.apl_vars
        self.ems_vars = cfg.ems_vars
        self.apl_inner_mean_max = self.load_stic_nc2arr(
            cfg.data_cfg.apl_inner_mean_max, self.ems_vars)

        self.met_inner = self.load_data(cfg.data_cfg.met_inner)
        self.apl_inner = self.load_data(cfg.data_cfg.apl_inner)

        self.apl_csv_dir = cfg.data_cfg.apl_inner_stat
        self.mean = cfg.data_cfg.mean_df
        self.std = cfg.data_cfg.std_df

        self.out_vars_index = [self.apl_vars.index(ivar) for ivar in cfg.out_vars]
        self.grid_ls = cfg.data_cfg.grid_ls
        self.csv_vars = cfg.inp_vars
        self.npzs = self.load_npz_data(self.csv_vars, cfg.data_cfg.years)

    def load_data(self, fns):
        data = {}
        for ifn in fns:
            loaded_data = np.load(ifn, allow_pickle=True)
            restored_data = {key: loaded_data[key] for key in loaded_data}
            data.update(restored_data)
        return data

    def load_stic_nc2arr(self, fn, vars_ls):
        ds = xr.open_dataset(fn)
        ds = ds.squeeze()
        iarr = self.nc2arr(ds, vars_ls)
        iarr = iarr[:, np.newaxis, np.newaxis]
        return iarr.astype(np.float32)

    def nc2arr(self, iapl, vars_ls):
        def ds2array(ds, vars_ls, dim=1):
            np_arrays = [np.expand_dims(ds[var].values, dim) for var in vars_ls]
            np_ar = np.concatenate(np_arrays, axis=dim)
            return np_ar
        iapl_np = ds2array(iapl, vars_ls, 0)
        return iapl_np.astype(np.float32)

    def load_npz_data(self, vars, years):
        npzs = {}
        for iyear in years:
            ifn = os.path.join(self.apl_csv_dir, f'{iyear}.npz')
            inpz = load_npz(ifn)
            npzs.update(inpz)
        return npzs


# ============================================================
# MOE2Dataset — MOE2 数据集
# ============================================================
class MOE2Dataset(Dataset):
    """
    MOE2 模型数据集 (PM2.5 单变量)。

    time_ls 格式: [[fc0_str, T], ...]

    res_dict 包含:
        - 'x':         (T, N, D) float32  历史窗口污染物数据 (D = len(inp_vars) = 6)
        - 'y':         (T, N, 1) float32  预测窗口 PM2.5 标签
        - 'fc0_time':  str                历史窗口最后一个时间点
        - 'met':       (T*12+8, H, W) float32  历史 met(T*12) + ems(8) 通道拼接
        - 'step':      int                T
        - 'mask':      (T, N, 1) float32  有效数据掩码
    """

    def __init__(self, cfg, time_ls):
        self.datas = DataRead(cfg)
        self.time_ls = time_ls
        self.freq = cfg.freq
        self.inp_vars = cfg.inp_vars
        self.out_vars = cfg.out_vars
        self.out_vars_index = [all_vars.index(ivar) for ivar in cfg.out_vars]
        self.inp_vars_index = [all_vars.index(ivar) for ivar in cfg.inp_vars]
        self.data_trans = cfg.data_cfg.data_trans

    def _load_station(self, time_str):
        """加载单个时刻的站点数据，返回 (N, len(inp_vars)) 归一化数组。"""
        idf = self.datas.npzs[time_str]
        idf = np.clip(idf, a_min=0, a_max=None)
        iarr = self.data_trans.norm_data(idf, all_vars_index)
        arr = iarr[:, :, self.inp_vars_index]  # (1, N, D_inp) or (N, D_inp)
        if arr.ndim == 3:
            arr = arr[0]  # (N, D_inp)
        return arr.astype(np.float32)

    def _load_label(self, time_str):
        """加载单个时刻的标签数据，返回 (N, len(out_vars)) 归一化数组。"""
        idf = self.datas.npzs[time_str]
        idf = np.clip(idf, a_min=0, a_max=None)
        iarr = self.data_trans.norm_data(idf, all_vars_index)
        arr = iarr[:, :, self.out_vars_index]  # (1, N, D_out) or (N, D_out)
        if arr.ndim == 3:
            arr = arr[0]  # (N, D_out)
        return arr.astype(np.float32)

    def _load_ems(self, time_str):
        """
        加载CAMS排放数据 (8, H, W), 经 log 变换。

        CAMS 数据共 15 通道 (7 污染物 + 8 排放物),
        取后 8 通道 (ems_vars) 并做 log 变换。
        """
        cams_data = self.datas.apl_inner[time_str]        # (15, H, W)
        ems_data = cams_data[7:15]                         # (8, H, W)  仅排放物
        max_mean = self.datas.apl_inner_mean_max            # (8, 1, 1)
        ems = ems_data / max_mean * 2
        ems = np.clip(ems, a_min=0, a_max=None)
        log_base = np.float32(1 + 25)
        ems = np.log10(ems * 2.5e4 + 1) / np.log10(log_base) * 0.5 + ems
        return ems.astype(np.float32)

    def _load_met_ems(self, fc0_str, hist_time_strs):
        """
        加载并拼接 历史 met + ems → (T*12 + 8, H, W)。

        met:  T 个历史时刻 (与输入窗口对齐), 每步 12 通道 → (T*12, H, W)
        ems:  1 个时间步 (fc0), 8 通道 → (8, H, W)

        Args:
            fc0_str:        历史窗口最后一个时间点 'YYYYMMDDHH'
            hist_time_strs: list[str], 长度 T, 历史窗口时间序列 (从早到晚)
        """
        # ---- 历史 met: 每个历史时刻 met_inner[time - 8H] → (12, H, W) ----
        met_ls = []
        for ts in hist_time_strs:
            met_time = pd.to_datetime(ts, format='%Y%m%d%H')
            met_key = (met_time - pd.Timedelta('8H')).strftime('%Y%m%d%H')
            inner_met = self.datas.met_inner[met_key].astype(np.float32)  # (12, H, W)
            met_ls.append(inner_met)
        hist_met = np.concatenate(met_ls, axis=0)  # (T*12, H, W)

        # ---- ems (fc0 时刻) ----
        ems = self._load_ems(fc0_str)  # (8, H, W)

        # ---- 通道拼接 ----
        met_ems = np.concatenate([hist_met, ems], axis=0)  # (T*12 + 8, H, W)
        return met_ems

    def get_sample(self, time_ls):
        """
        根据 time_ls = [fc0_str, T] 构建一个样本。

        Returns:
            res_dict: 包含 x, y, fc0_time, met, step, mask
        """
        fc0_str = time_ls[0]
        T = int(time_ls[1])

        fc0_timestamp = pd.to_datetime(fc0_str, format='%Y%m%d%H')

        # ---- 1. 构建历史窗口时间序列 (从早到晚) ----
        hist_time_strs = [
            (fc0_timestamp - pd.Timedelta(f'{int((T - 1 - i) * self.freq)}H')
             ).strftime('%Y%m%d%H')
            for i in range(T)
        ]

        # ---- 2. 构建预测窗口时间序列 ----
        fc_time_strs = [
            (fc0_timestamp + pd.Timedelta(f'{int((i + 1) * self.freq)}H')
             ).strftime('%Y%m%d%H')
            for i in range(T)
        ]

        # ---- 3. 加载历史窗口数据 → (T, N, D) ----
        x_list = [self._load_station(ts) for ts in hist_time_strs]
        x = np.stack(x_list, axis=0)  # (T, N, D)

        # ---- 4. 加载预测窗口标签 → (T, N, 1) ----
        y_list = [self._load_label(ts) for ts in fc_time_strs]
        y = np.stack(y_list, axis=0)  # (T, N, 1)

        # ---- 5. 掩码 ----
        mask = (~np.isnan(y)).astype(np.float32)
        y = np.nan_to_num(y, nan=0)

        # ---- 6. 历史气象 + 排放 → (T*12+8, H, W) ----
        met = self._load_met_ems(fc0_str, hist_time_strs)

        # ---- 7. 构建返回字典 ----
        res_dict = {
            'x': x,                        # (T, N, D)
            'y': y,                        # (T, N, 1)
            'fc0_time': fc0_str,          # str
            'met': met,                    # (T*12+8, H, W)
            'step': T,                     # int
            'mask': mask,                  # (T, N, 1)
        }

        return res_dict

    def __getitem__(self, index):
        ifn_ls = self.time_ls[index]
        res_dict = self.get_sample(ifn_ls)
        return res_dict

    def __len__(self):
        return len(self.time_ls)


# ============================================================
# 项目统一接口别名 (build_dataloader 需要 MissionDataset)
# ============================================================
MissionDataset = MOE2Dataset


# ============================================================
# 批次整理函数 (collate_fn)
# ============================================================
def moe_collate_fn(batch):
    """
    将 MOE2Dataset 返回的单个样本整理为一个批次。
    """
    res = {}

    for key in ['x', 'y', 'mask']:
        arrs = [item[key] for item in batch]
        res[key] = torch.from_numpy(np.stack(arrs, axis=0))

    met_list = [item['met'] for item in batch]
    res['met'] = torch.from_numpy(np.stack(met_list, axis=0))

    res['fc0_time'] = [item['fc0_time'] for item in batch]
    res['step'] = [item['step'] for item in batch]

    return res


# ============================================================
# 数据配置 (DataConfig)
# ============================================================
years = list(range(2016, 2024))


def load_stat_info_wrapper():
    stat_dir = 'data_rap/AirPollution/Station_data/NationCtrl_Shanghai/singleVars_years/NationCtrl_qc_shanghai/shanghai_qc_stat2grid'
    return load_stat_info(stat_dir)


class data_cfg:
    met_outer = [f'data_rap/AirPollution/region/yangtze/npz/yangtze_0p25_{iyear}_{iyear}.npz'
                 for iyear in years]
    met_inner = [f'data_rap/era5/region/met/shanghai/npz/shanghai_0p1_{iyear}_{iyear}.npz'
                 for iyear in years]
    apl_outer = [f'data_rap/AirPollution/region/apl/yangtze/npz/apl_yangtze_0p25_{iyear}_{iyear}.npz'
                 for iyear in years]
    apl_inner = [f'data_preprocess/cams_npz/shanghai/unnorm_npz/shanghai_{iyear}.npz'
                 for iyear in years]

    apl_csv_dir = 'data_rap/AirPollution/Station_data/NationCtrl_Shanghai/singleVars_years/NationCtrl_qc_shanghai/shanghai_qc_stat2grid'
    apl_inner_stat = os.path.join(apl_csv_dir, 'npz_unnorm')
    years = years

    lon_lat_info, grid_ls = load_stat_info_wrapper()
    mean_df = pd.read_csv(os.path.join(apl_csv_dir, 'mean_grid_df.csv'), index_col=0)
    std_df = pd.read_csv(os.path.join(apl_csv_dir, 'std_grid_df.csv'), index_col=0)
    data_trans = Norm2UnNorm(mean_df, std_df, grid_ls, all_vars)

    apl_inner_mean_nc = 'data_new/statistic/statistic_cams_merge_SH/shanghai/mean.nc'
    apl_inner_std_nc = 'data_new/statistic/statistic_cams_merge_SH/shanghai/std.nc'
    apl_inner_mean_max = 'data_new/statistic/statistic_cams_merge_SH/shanghai/max_mean.nc'
    apl_outer_mean_nc = 'basic_data/stic/yangtze/mean.nc'
    apl_outer_std_nc = 'basic_data/stic/yangtze/std.nc'
    apl_outer_mean_max = 'basic_data/stic/yangtze/max_mean.nc'

    def __init__(self):
        pass


class cfg:
    data_cfg = data_cfg()
    out_vars = ['PM2.5']
    inp_vars = ['SO2', 'NO2', 'PM10', 'PM2.5', 'CO', 'O3']
    apl_vars = all_vars
    ems_vars = ems_vars
    freq = 6

    def __init__(self):
        pass


# ============================================================
# 测试
# ============================================================
if __name__ == '__main__':
    cfg = cfg()
    time_ls = [['2016010418', 12]]  # fc0='2016010418', T=12

    dataset = MOE2Dataset(cfg, time_ls)
    res_dict = dataset.get_sample(time_ls[0])

    print("=== MOE2 Dataset 测试 ===")
    for k, v in res_dict.items():
        if isinstance(v, np.ndarray):
            print(f"{k}: shape={v.shape}, dtype={v.dtype}")
        else:
            print(f"{k}: {v}")
