import os
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs

import numpy as np
import torch
import bisect


def __makedir__(file_name):
    file_dir = os.path.dirname(file_name)
    if not os.path.exists(file_dir):
        os.makedirs(file_dir)
        
        

def plot_custom_contourf_grid(data_array, vars, lons, lats, save_name, figsize=(15, 10)):
    """
    绘制一个带定制经纬度范围的3行4列子图网格，每个子图显示带有海岸线的等高线图。

    参数:
    data_array (list of numpy.ndarray): 包含12个元素的列表，每个元素是一个将被绘制的2D numpy数组。
    subplot_titles (list of str): 包含12个子图标题的列表。
    lon_bounds (list of tuple): 每个子图的经度范围 [(min_lon, max_lon), ...]。
    lat_bounds (list of tuple): 每个子图的纬度范围 [(min_lat, max_lat), ...]。
    figsize (tuple): 图的尺寸，默认为 (15, 10)。
    """
    # if len(data_array) != 12 or len(subplot_titles) != 12:
    #     raise ValueError("data_array 和 subplot_titles 必须恰好包含12个元素")
    
    fig, axes = plt.subplots(nrows=3, ncols=4, figsize=figsize, subplot_kw={'projection': ccrs.PlateCarree()})
    axes = axes.flatten()  # 将axes数组展平以便于迭代

    for inum, ivars in enumerate(vars):
        ax = axes[inum]
        # 设置绘图范围
        ax.set_extent([lons[0], lons[-1], lats[0], lats[-1]], crs=ccrs.PlateCarree())
        
        # 绘制等高线填充图
        contour = ax.contourf(lons, 
                              lats, 
                              data_array[0, inum], 20, transform=ccrs.PlateCarree(), cmap='viridis')
        # 添加海岸线
        ax.coastlines()
        # 设置子图标题
        ax.set_title(ivars)
        cbar = plt.colorbar(contour, ax=ax, orientation='vertical', fraction=0.046, pad=0.04)
        cbar.set_label('Intensity')
        ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)

    # 调整子图间距
    plt.tight_layout()
    save_path = '/cpfs01/projects-HDD/cfff-4a8d9af84f66_HDD/public/fanxu/orient_V0827/program/project/apl_forcast/air_pollution_region_shanghai/imgs/data_loader_check'
    save_name = os.path.join(save_path, f'{save_name}.png')
    __makedir__(save_name)
    plt.savefig(save_name)
    print(f'Img save at {save_name}')
    
    
    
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
    
    


class Norm2UnNorm:
    
    def __init__(self, mean, std, grid_ls):
        
        self.mean = mean
        self.std = std
        self.grid_ls = grid_ls
    
    
    def norm_data(self, data, vars):
        if isinstance(data, np.ndarray):
            mean = self.mean[self.grid_ls].loc[vars].values
            std = self.std[self.grid_ls].loc[vars].values
        elif isinstance(data, pd.DataFrame) or isinstance(data, pd.Series):
            mean = self.mean[self.grid_ls].loc[vars].values
            std = self.std[self.grid_ls].loc[vars].values
        elif isinstance(data, torch.Tensor):
            mean = torch.from_numpy(self.mean[self.grid_ls].loc[vars].values).to(data)
            std = torch.from_numpy(self.std[self.grid_ls].loc[vars].values).to(data)
        data_r = data * std + mean
        return data_r

    def norm_data(self, data, vars):
        if isinstance(data, np.ndarray):
            mean = self.mean[self.grid_ls].loc[vars].values
            std = self.std[self.grid_ls].loc[vars].values
        elif isinstance(data, pd.DataFrame) or isinstance(data, pd.Series):
            mean = self.mean[self.grid_ls].loc[vars].values
            std = self.std[self.grid_ls].loc[vars].values
        elif isinstance(data, torch.Tensor):
            mean = torch.from_numpy(self.mean[self.grid_ls].loc[vars].values).to(data)
            std = torch.from_numpy(self.std[self.grid_ls].loc[vars].values).to(data)
        data_r = (data-mean)/std
        return data_r
        
        
        
        
    
        
    