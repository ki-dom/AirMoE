import os
import pandas as pd
import numpy as np
import torch
import random
import bisect

def get_prb_time_ls(fn_dir):
    fns = [os.path.join(fn_dir, ifn) for ifn in os.listdir(fn_dir)]
    prb_dict = {}
    for ifn in fns:
        with open(ifn, 'r') as file:
            lines = file.readlines()
            if 'met_' in ifn:
                lines = [(pd.to_datetime(iline.strip(), format='%Y%m%d%H') + pd.Timedelta('8H')).strftime('%Y%m%d%H')
                         for iline in lines]
            for iline in lines:
                prb_dict[iline.strip()] = 0
    return prb_dict

def get_prb_met_apl_time_ls(fn_dir):
    met_fns = [os.path.join(fn_dir, ifn) for ifn in os.listdir(fn_dir) if "fuxi" in ifn or "met" in ifn]
    apl_fns = [os.path.join(fn_dir, ifn) for ifn in os.listdir(fn_dir) if "fuxi" not in ifn and "met" not in ifn]

    met_prb_dict = {}
    for ifn in met_fns:
        with open(ifn, 'r') as file:
            lines = file.readlines()
            if 'met_' in ifn:
                lines = [(pd.to_datetime(iline.strip(), format='%Y%m%d%H') + pd.Timedelta('8H')).strftime('%Y%m%d%H')
                         for iline in lines]
            for iline in lines:
                met_prb_dict[iline.strip()] = 0
    apl_prb_dict = {}
    for ifn in apl_fns:
        with open(ifn, 'r') as file:
            lines = file.readlines()
            if 'met_' in ifn:
                lines = [(pd.to_datetime(iline.strip(), format='%Y%m%d%H') + pd.Timedelta('8H')).strftime('%Y%m%d%H')
                         for iline in lines]
            for iline in lines:
                apl_prb_dict[iline.strip()] = 0

    return met_prb_dict, apl_prb_dict

# prb_dict = get_prb_time_ls()

def log_decreasing_function(num_steps, start=1, end=0.1):
    # 使用对数空间生成从1到0.1的递减序列
    values = np.logspace(np.log10(start), np.log10(end), num_steps, base=10)
    return values

def sample_by_ratio_np(lst, ratio):
    """
    使用numpy从列表中按照给定比例随机采样。

    参数:
    - lst: 输入的列表。
    - ratio: 采样比例，介于0和1之间。

    返回:
    - 采样结果列表。
    """
    arr = np.array(lst)
    sample_size = int(len(arr) * ratio)  # 计算采样大小
    indices = np.random.choice(len(arr), size=sample_size, replace=False)  # 生成随机索引
    return arr[indices].tolist()  # 返回采样结果

def gene_time_ls(time_ls, step_dict, freq, step_ls):

    time_step_dict = {}
    for itime in time_ls:
        fc0_str = itime.strftime('%Y%m%d%H')
        if fc0_str in prb_dict:
            continue
        for istep in step_ls:
            idl_hour = int(istep * freq)
            fc = itime + pd.Timedelta(f'{idl_hour}H')
            fc_str = fc.strftime('%Y%m%d%H')
            if fc_str in prb_dict:
                continue
            fc0_24_base, fc_24_base = base_time_get(fc0_str, fc_str)
            if fc0_24_base in prb_dict:
                continue
            if fc_24_base in prb_dict:
                continue
            itime_ls = [fc0_str, fc_str, istep]
            if istep in time_step_dict:
                time_step_dict[istep].append(itime_ls)
            else:
                time_step_dict[istep] = [itime_ls]
    time_ls = []
    for istep in step_ls:
        itime_ls = time_step_dict[istep]
        ils = sample_by_ratio_np(itime_ls, step_dict[istep])
        time_ls.extend(ils)
    return time_ls

def gene_fc01_time_ls(time_ls, freq, step_ls, prb_dict):

    time_step_dict = {}
    for itime in time_ls:
        fc0_0_str = itime.strftime('%Y%m%d%H')
        fc0_1_str = (itime - pd.Timedelta(f'{freq}H')).strftime('%Y%m%d%H')
        if fc0_0_str in prb_dict or fc0_1_str in prb_dict:
            continue
        for istep in step_ls:
            idl_hour = int(istep * freq)
            fc = itime + pd.Timedelta(f'{idl_hour}H')
            fc_str = fc.strftime('%Y%m%d%H')
            if fc_str in prb_dict:
                continue
            itime_ls = [fc0_1_str, fc0_0_str, fc_str, istep]
            if istep in time_step_dict:
                time_step_dict[istep].append(itime_ls)
            else:
                time_step_dict[istep] = [itime_ls]
    return time_step_dict

def gene_fc01_interStep_time_ls(time_ls, freq, inter_step_ls, step_ls, inter_freq, met_prb_dict, apl_prb_dict, threshold):
    time_step_dict = {}
    prb_dict = {}
    prb_dict.update(met_prb_dict)
    prb_dict.update(apl_prb_dict)
    for itime in time_ls:
        fc0_0_str = itime.strftime('%Y%m%d%H')
        fc0_1_str = (itime - pd.Timedelta(f'{freq}H')).strftime('%Y%m%d%H')


        if fc0_0_str in prb_dict or fc0_1_str in prb_dict:
            continue
        for istep_ in step_ls:
            not_flag_ = []
            for istep in range(1, istep_+1):
                idl_hour = int(istep * freq)
                fc = itime + pd.Timedelta(f'{idl_hour}H')
                fc_str = fc.strftime('%Y%m%d%H')
                if fc_str in prb_dict:
                    not_flag_.append(True)
                itime_ls = [fc0_1_str, fc0_0_str, fc_str, istep]
            if any(not_flag_):
                continue
            last_hour = int(istep * freq)

            hourly_fc_ls = [itime + pd.Timedelta(f'{int(inter_freq*i_intp_step)}H') for i_intp_step in range(1, last_hour+1)]
            hourly_fc_str_ls = [i_inter_fc.strftime('%Y%m%d%H') for i_inter_fc in hourly_fc_ls]
            met_flag = [inter_fc_str in met_prb_dict for inter_fc_str in hourly_fc_str_ls]
            apl_flag = [inter_fc_str in apl_prb_dict for inter_fc_str in hourly_fc_str_ls]

            if sum(met_flag) > 0 :
                continue
            if sum(apl_flag)<= threshold*last_hour and len(apl_flag) == last_hour:
                not_flag_.append(False)
            else:
                not_flag_.append(True)
            if any(not_flag_):
                continue
            if istep_ in time_step_dict:
                time_step_dict[istep].append(itime_ls)
            else:
                time_step_dict[istep] = [itime_ls]
    return time_step_dict

def gene_fc01_multStepLab_time_ls(time_ls, freq, step_ls, prb_dict):

    time_step_dict = {}
    for itime in time_ls:
        fc0_0_str = itime.strftime('%Y%m%d%H')
        fc0_1_str = (itime - pd.Timedelta(f'{freq}H')).strftime('%Y%m%d%H')
        if fc0_0_str in prb_dict or fc0_1_str in prb_dict:
            continue
        for istep_ in step_ls:
            flag_ = []
            for istep in range(1, istep_+1):
                idl_hour = int(istep * freq)
                fc = itime + pd.Timedelta(f'{idl_hour}H')
                fc_str = fc.strftime('%Y%m%d%H')
                if fc_str in prb_dict:
                    flag_.append(True)
                itime_ls = [fc0_1_str, fc0_0_str, fc_str, istep]
            if any(flag_):
                continue
            if istep_ in time_step_dict:
                time_step_dict[istep].append(itime_ls)
            else:
                time_step_dict[istep] = [itime_ls]
    return time_step_dict

def gene_test_time_ls(time_ls, freq, step_ls, span=8, prb_dict={}):

    time_fc0_dict = {}
    for itime in time_ls:
        fc0_str = itime.strftime('%Y%m%d%H')
        if fc0_str in prb_dict:
            continue
        for istep in step_ls:
            idl_hour = int(istep * freq)
            fc = itime + pd.Timedelta(f'{idl_hour}H')
            fc_str = fc.strftime('%Y%m%d%H')
            if fc_str in prb_dict:
                continue
            fc0_24_base, fc_24_base = base_time_get(fc0_str, fc_str)
            if fc0_24_base in prb_dict:
                continue
            if fc_24_base in prb_dict:
                continue
            itime_ls = [fc0_str, fc_str, istep]
            if fc0_str in time_fc0_dict:
                time_fc0_dict[fc0_str].append(itime_ls)
            else:
                time_fc0_dict[fc0_str] = [itime_ls]
    time_step_dict = {}
    for ikey, ival in time_fc0_dict.items():
        if len(ival) == len(step_ls):
            for itime_ in ival:
                if itime_[-1] in time_step_dict:
                    time_step_dict[itime_[-1]].append(itime_)
                else:
                    time_step_dict[itime_[-1]] = [itime_]
    time_ls = []
    for istep in step_ls:
        itime_ls = time_step_dict[istep][::span]
        time_ls.extend(itime_ls)
    return time_ls

def base_time_get(fc0_time, fc_time):

    fc0_t = pd.to_datetime(fc0_time, format='%Y%m%d%H')
    fc_t = pd.to_datetime(fc_time, format='%Y%m%d%H')

    time_span = fc_t - fc0_t

    fc_24_base = fc_t - pd.Timedelta('24H')

    while fc_24_base > fc0_t:
        fc_24_base -= pd.Timedelta('24H')
    fc0_24_base = fc_24_base - time_span
    fc0_24_base = fc0_24_base.strftime('%Y%m%d%H')
    fc_24_base = fc_24_base.strftime('%Y%m%d%H')

    return fc0_24_base, fc_24_base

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

def load_stat_info(stat_dir):
    stat_info = pd.read_csv(os.path.join(stat_dir, 'stat_lon_lat_info.csv'), index_col=0)

    lon_lat_mapping = {}
    for ind in stat_info.index:
        lon_lat_mapping[ind] = stat_info.loc[ind].values
    grid_ls = list([ikey for ikey in lon_lat_mapping.keys()])
    grid_ls.sort()
    return lon_lat_mapping, grid_ls

class AbstractVocab:
    def __init__(self, vmin, vmax, stride):

        self.stoi = dict()
        self.itos = dict()

        for idx, val in enumerate(np.arange(vmin, vmax, stride)):
            val_round = np.round(val, 1)  # 必须采用四舍五入，否则numpy生成的浮点数小数位太多了
            self.stoi[val_round] = idx
            self.itos[idx] = val_round

        self.keys_in_stoi = list(self.stoi.keys())

    def _get_idx_by_val(self, value):
        # 使用 bisect_left 找到值应该插入的位置
        idx = bisect.bisect_left(self.keys_in_stoi, value)
        # 因为 bisect_left 返回的是 '左插入' 位置，我们可能需要调整这个位置
        if idx > 0 and (idx == len(self.keys_in_stoi) or value < self.keys_in_stoi[idx]):
            idx -= 1
        return idx

    def _get_val_by_idx(self, idx):
        return self.itos[idx]

    def _convert_to_valid_format(self, data):
        raw_data = None
        if isinstance(data, np.ndarray):
            raw_data = data
        elif isinstance(data, pd.DataFrame) or isinstance(data, pd.Series):
            raw_data = data.values
        elif isinstance(data, torch.Tensor):
            raw_data = data.numpy()
        else:
            raise TypeError(f"{type(data)} is not valid. Its type must be numpy.ndarray, pandas.DataFrame, pandas.Series or torch.Tensor")

        assert isinstance(raw_data, np.ndarray)==True, f'raw_data\'s type is not numpy.ndarray'
        return raw_data

    def convert_vals_to_ids(self, input_data):
        raw_data = self._convert_to_valid_format(input_data)
        vectorized_function = np.vectorize(self._get_idx_by_val)
        input_ids = vectorized_function(raw_data)
        return input_ids

    def convert_ids_to_vals(self, input_ids):
        raw_ids = self._convert_to_valid_format(input_ids)
        vectorized_function = np.vectorize(self._get_val_by_idx)
        output_data = vectorized_function(raw_ids)
        return output_data

    @property
    def size(self):
        return len(self.itos)

class Norm2UnNorm:
    def __init__(self, mean, std, grid_ls, vars):
        self.mean = mean
        self.std = std
        self.grid_ls = grid_ls
        self.np_mean = self.mean[self.grid_ls].loc[vars].values.T[np.newaxis,...]
        self.np_std = self.std[self.grid_ls].loc[vars].values.T[np.newaxis,...]
        self.torch_mean = torch.from_numpy(self.mean[self.grid_ls].loc[vars].values).transpose(1,0).unsqueeze(0)
        self.torch_std = torch.from_numpy(self.std[self.grid_ls].loc[vars].values).transpose(1,0).unsqueeze(0)
        # std = std
        # all_vars_index

    def innorm_data(self, data, vars):
        if isinstance(data, np.ndarray):
            data_r = data * self.np_std[:,:, vars] + self.np_mean[:,:, vars]
        elif isinstance(data, pd.DataFrame) or isinstance(data, pd.Series):
            mean = self.mean[self.grid_ls].loc[vars].values
            std = self.std[self.grid_ls].loc[vars].values
            data_r = data * std[:,:, vars] + mean[:,:, vars]
        elif isinstance(data, torch.Tensor):
            mean = self.torch_mean.to(device=data.device, dtype=data.dtype)
            std = self.torch_std.to(device=data.device, dtype=data.dtype)
            data_r = data * std[:, :, vars] + mean[:, :, vars]
        return data_r

    def norm_data(self, data, vars):
        if isinstance(data, np.ndarray):
            data_r = (data - self.np_mean[:,:, vars])/self.np_std[:,:, vars]
        elif isinstance(data, pd.DataFrame) or isinstance(data, pd.Series):
            mean = self.mean[self.grid_ls].loc[vars].values
            std = self.std[self.grid_ls].loc[vars].values
            data_r = (data - self.mean)/self.std
        elif isinstance(data, torch.Tensor):
            mean = self.torch_mean.to(device=data.device, dtype=data.dtype)
            std = self.torch_std.to(device=data.device, dtype=data.dtype)
            data_r = (data - mean[:, :, vars]) / std[:, :, vars]
        return data_r