import os
import os
from pathlib import Path
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import pandas as pd
import numpy as np
import xarray as xr
import torch
import shutil
from tqdm import tqdm
from torch.nn import CrossEntropyLoss, L1Loss, MSELoss
import matplotlib as mpl

from concurrent.futures import ThreadPoolExecutor, as_completed

def append_axes(axes, position="bottom", offset = 0.1, width = 0.02):

    if isinstance(axes, (tuple, list)):
        axi = axes[0]
        a0 = axes[0].get_position()
        a1 = axes[-1].get_position()
    else:
        axi = axes
        a0 = a1 = axes.get_position()

    if position == "bottom":
        x0, x1 = a0.x0, a1.x1
        bottom = min(a0.y0, a1.y0) - offset
        y0, y1 = bottom - width, bottom
    elif position == "right":
        y1, y0 = a0.y1, a1.y0
        right = max(a0.x1, a1.x1) + offset
        x0, x1 = right, right + width
    pos = mpl.transforms.Bbox.from_extents(x0, y0, x1, y1)
    cax = axi.figure.add_axes(pos)
    return cax
def set_colorbar(cbar, label="", labelsize=12, weight='medium'):
    # cbar.ax.tick_params(which='major', labelsize=12)
    cbar.ax.tick_params(which='minor', length=0)
    cbar.set_label(label=label, color='k', weight=weight, size=labelsize)

# def set_colorbar(cbar, label, fonsize=12):
#     cbar.ax.tick_params(labelsize=fonsize, which='major')
#     cbar.set_label(label, color='k', weight='medium', size=fonsize)
#     cbar.ax.xaxis.set_ticks_position('bottom')

def append_colorbar(
    img, axes, label="",
    label_weight="medium",
    label_size=12,
    offset = 0.1,
    width = 0.02,
    position="right",
    orientation='horizontal',
    extend="both",
    extendfrac=0.02,
    ticks=None,
    **kwargs
):
    cax = append_axes(axes, position, offset=offset, width=width)
    cbar = plt.colorbar(img, cax=cax, orientation=orientation, extend=extend, extendfrac=extendfrac, **kwargs)
    if ticks is not None:
        cbar.set_ticks(ticks)
    cbar.ax.tick_params(which='major', labelsize=label_size, length=0)
    cbar.set_label(label=label, color="k", weight=label_weight, size=label_size)


apl_vars = ['AQI', 'SO2', 'NO2', 'PM10', 'PM2.5', 'CO', 'O3']

mean = np.load('main/model/model_base/mean.npy')
std = np.load('main/model/model_base/std.npy')
apl_scaler_dict = {}
apl_scale = xr.open_dataset('data_rap/AirPollution/region/stic/shanghai/max_mean.nc')
apl_scale = apl_scale[apl_vars].to_array().values
apl_scale = apl_scale[:, np.newaxis]
apl_scaler_dict['inner'] = apl_scale

apl_scale = xr.open_dataset('data_rap/AirPollution/region/stic/yangtze/max_mean.nc')
apl_scale = apl_scale[apl_vars].to_array().values
apl_scale = apl_scale[:, np.newaxis]
apl_scaler_dict['outer'] = apl_scale


lons = np.linspace(0, 360, num=1440)  # 创建1440个从0到360的经度点
lats = np.linspace(-90, 90, num=721)  # 创建721个从-90到90的纬度点

def metarr_to_dataset(out):
    """
    将一组数组和它们的名称转换为 xarray.Dataset。

    参数:
        arrays (list of np.ndarray): 包含多个一维数组的列表。
        names (list of str): 对应于数组的名称列表。

    返回:
        xr.Dataset: 包含所有数组的数据集，每个数组成为一个变量。
    """

    # mean = np.expand_dims(mean, axis=0)
    # std = np.expand_dims(std, axis=0)
    arrays = out.detach().cpu().numpy()[0]
    arrays = arrays * std + mean
    data_vars = {}

    for name, array in zip(channel, arrays):
        # 确保数组是一维的
        # if array.ndim != 1:
        #     raise ValueError("All arrays must be one-dimensional.")
        # 将数组转换为 DataArray，并添加到字典中
        data_vars[name] = xr.DataArray(
                                data = array, 
                                dims = ['lat', 'lon'],
                                coords={'lat':lats, 'lon':lons})

    # 使用字典创建 Dataset
    dataset = xr.Dataset(data_vars)
    return dataset




def compute_rmse(out, tgt, skipna=True):
    if "normal" in out.dims:
        out = out.isel(normal=0, drop=True)
    if "member" in out.dims:
        out = out.mean("member")

    weights = np.cos(np.deg2rad(np.abs(tgt.lat)))
    error = (out - tgt) ** 2
    error = error.where(weights > 0, 0)

    if "time" in tgt.dims:
        rmse = np.sqrt(error.weighted(weights).mean(("time", "lat", "lon"), skipna=skipna))
    else:
        rmse = np.sqrt(error.weighted(weights).mean(("lat", "lon"), skipna=skipna))

    ds = xr.Dataset(dict(rmse=rmse))
    return ds




def compute_mae(out, tgt, skipna=True):
    if "normal" in out.dims:
        out = out.isel(normal=0, drop=True)
    if "member" in out.dims:
        out = out.mean("member")

    weights = np.cos(np.deg2rad(np.abs(tgt.lat)))
    error = np.abs(out - tgt)
    error = error.where(weights > 0, 0)

    if "time" in tgt.dims:
        rmse = np.sqrt(error.weighted(weights).mean(("time", "lat", "lon"), skipna=skipna))
    else:
        rmse = np.sqrt(error.weighted(weights).mean(("lat", "lon"), skipna=skipna))

    ds = xr.Dataset(dict(rmse=rmse))
    return ds


    
def arrays_to_dataset(region_dict, out, channel, data_type):
    """
    将一组数组和它们的名称转换为 xarray.Dataset。

    参数:
        arrays (list of np.ndarray): 包含多个一维数组的列表。
        names (list of str): 对应于数组的名称列表。

    返回:
        xr.Dataset: 包含所有数组的数据集，每个数组成为一个变量。
    """

    # mean = np.expand_dims(mean, axis=0)
    # std = np.expand_dims(std, axis=0)
    arrays = out.detach().cpu().numpy()
    
    data_vars = {}

    lons = region_dict[data_type]['lon0p1']  # 创建1440个从0到360的经度点
    lats = region_dict[data_type]['lat0p1']
    arrays = arrays*apl_scaler_dict[data_type]/2

    for name, array in zip(channel, arrays):
        # 确保数组是一维的
        # if array.ndim != 1:
        #     raise ValueError("All arrays must be one-dimensional.")
        # 将数组转换为 DataArray，并添加到字典中
        data_vars[name] = xr.DataArray(
                                data = array, 
                                dims = ['lat', 'lon'],
                                coords={'lat':lats, 'lon':lons})
    dataset = xr.Dataset(data_vars)
    return dataset


def arrays_to_dataset_0p4(out, channel, data_type):
    """
    将一组数组和它们的名称转换为 xarray.Dataset。

    参数:
        arrays (list of np.ndarray): 包含多个一维数组的列表。
        names (list of str): 对应于数组的名称列表。

    返回:
        xr.Dataset: 包含所有数组的数据集，每个数组成为一个变量。
    """

    # mean = np.expand_dims(mean, axis=0)
    # std = np.expand_dims(std, axis=0)
    arrays = out.detach().cpu().numpy()
    
    data_vars = {}
    if data_type == 'apl':
        lons = np.linspace(0, 360, num=900)  # 创建1440个从0到360的经度点
        lats = np.linspace(90, -90, num=451)
        arrays = arrays*apl_scale/2 * 1000
    elif data_type == 'met':
        lons = np.linspace(0, 360, num=1440)  # 创建1440个从0到360的经度点
        lats = np.linspace(90, -90, num=721)
        arrays = arrays * std + mean
    
    for name, array in zip(channel, arrays):
        # 确保数组是一维的
        # if array.ndim != 1:
        #     raise ValueError("All arrays must be one-dimensional.")
        # 将数组转换为 DataArray，并添加到字典中
        data_vars[name] = xr.DataArray(
                                data = array, 
                                dims = ['lat', 'lon'],
                                coords={'lat':lats, 'lon':lons})

    # 使用字典创建 Dataset
    dataset = xr.Dataset(data_vars)
    return dataset



def mae_lines(logger, out_ds, lab_ds, vars):
    
    fir_line = ['{:^12}'.format(ivar) for ivar in vars]
    line_str = '|||'.join(fir_line)
    logger.info(line_str)
    mode = "{:.2f}/{:.2f}"
    line_ = []
    for num, ivar in enumerate(vars):
        mae = compute_rmse(out_ds[ivar], lab_ds[ivar])
        line_.append(mode.format(mae.rmse.values.item(), lab_ds[ivar].max().values.item()).center(12))
    line_str = '|||'.join(line_)
    logger.info(line_str)

        
        

def arrays_to_test_dataset(out, channel, inter=0.75):
    """
    将一组数组和它们的名称转换为 xarray.Dataset。

    参数:
        arrays (list of np.ndarray): 包含多个一维数组的列表。
        names (list of str): 对应于数组的名称列表。

    返回:
        xr.Dataset: 包含所有数组的数据集，每个数组成为一个变量。
    """

    # mean = np.expand_dims(mean, axis=0)
    # std = np.expand_dims(std, axis=0)
    arrays = out.detach().cpu().numpy()
    # arrays = arrays * std + mean
    data_vars = {}
    # 创建经度数组，从0到360，间隔0.75度
    lons = np.round(np.arange(0, 360, inter), decimals=3)

    # 创建纬度数组，从-90到90，间隔0.75度
    lats = np.round(np.arange(-90, 90+inter, inter), decimals=3)

    # 逆序排列纬度数组
    lats = np.flip(lats)

    for name, array in zip(channel, arrays):
        # 确保数组是一维的
        # if array.ndim != 1:
        #     raise ValueError("All arrays must be one-dimensional.")
        # 将数组转换为 DataArray，并添加到字典中
        data_vars[name] = xr.DataArray(
                                data = array, 
                                dims = ['lat', 'lon'],
                                coords={'lat':lats, 'lon':lons})

    # 使用字典创建 Dataset
    dataset = xr.Dataset(data_vars)
    return dataset


def __mkdir__(file_name):
    dir_name = os.path.dirname(file_name)
    if not os.path.exists(dir_name):
        try:
            os.makedirs(dir_name)
        except:
            pass


def save_nc(save_name, ds, dtype=np.float32):
    
    # if os.path.exists(save_name):
    #     __remove__(save_name)
    __mkdir__(save_name)

    if 'time' in ds.dims:
        ds = ds.assign_coords(time=ds.time.astype(np.datetime64))
    from dask.diagnostics import ProgressBar
    ds = ds.astype(dtype)
    obj = ds.to_netcdf(save_name, compute=False)
    with ProgressBar():
        obj.compute()
    print(f' [Save Successed] ||| {save_name} ')



def chunk_time(ds):
    '''
    chunk 可以控制数据春方式，将数据分块进行延迟加载和并行计算
    :param ds:
    :return:
    '''
    dims = {k: v for k, v in ds.dims.items()}
    dims['time'] = 1
    if 'step' in dims:
        dims['step'] = 1
    ds = ds.chunk(dims)
    return ds


def __remove__(path):
    if os.path.isdir(path):
        shutil.rmtree(path)
    elif os.path.isfile(path):
        os.remove(path)
    else:
        print(f"{path} 既不是文件也不是目录")


def save_zarr(save_name, ds, dtype=np.float32):

    __mkdir__(save_name)
    if os.path.exists(save_name):
        __remove__(save_name)
    print(f' [Save Processed] ||| {save_name} ')
    from dask.diagnostics import ProgressBar
    if 'time' in ds.dims:
        ds = ds.assign_coords(time=ds.time.astype(np.datetime64))

    ds = ds.astype(dtype)
    obj = ds.to_zarr(save_name, compute=False)
    with ProgressBar():
        obj.compute()
    print(f' [Save Successed] ||| {save_name} ')
    
    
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



def save_zarr(save_name, ds, dtype=np.float32):
    
    __mkdir__(save_name)
    print(f' [Save Processed] ||| {save_name} ')
    from dask.diagnostics import ProgressBar
    if 'time' in ds.dims:
        ds = ds.assign_coords(time=ds.time.astype(np.datetime64))
    if os.path.exists(save_name):
        __remove__(save_name)
    ds = ds.astype(dtype)
    obj = ds.to_zarr(save_name, compute=False)
    with ProgressBar():
        obj.compute()
    print(f' [Save Successed] ||| {save_name} ')
    
    
    

def chunk_time(ds):
    '''
    chunk 可以控制数据春方式，将数据分块进行延迟加载和并行计算
    :param ds:
    :return:
    '''
    dims = {k: v for k, v in ds.dims.items()}
    dims['time'] = 1
    if 'step' in dims:
        dims['step'] = 1
    ds = ds.chunk(dims)
    return ds



def criterion(pred, label_data):
    mae_loss = L1Loss()
    mae = mae_loss(pred, label_data)

    mse_loss = MSELoss(reduction="mean")
    mse = mse_loss(pred, label_data)
    
    rmse = torch.sqrt(mse)

    return mae, mse, rmse


def plot_time_series_figures(cfg, ivar, folder_save_path):
    cfg.logger.info('Plot Time Series Figures')
    line_chart_save_dir = Path(folder_save_path).parent / 'line_charts'
    line_chart_save_dir.mkdir(parents=True, exist_ok=True)

    files = [f for f in Path(folder_save_path).rglob("*.csv") if f.is_file()]
        
    # 确保传递给 ThreadPoolExecutor.submit 的是一个包含所有参数的元组列表
    args_list = [(ifn, line_chart_save_dir, ivar, cfg.init_freq) for ifn in files]
    args_list = args_list[::4]
    plot_file(*args_list[0])
    with ThreadPoolExecutor(max_workers=20) as executor:
        futures = [executor.submit(plot_file, *plot_args) for plot_args in args_list]
        for future in tqdm(as_completed(futures), total=len(futures)):
            try:
                future.result()
            except Exception as e:
                cfg.logger.error(f"Error in thread: {e}")
    
    cfg.logger.info('plot completed')
    
    
    
def plot_file(ifn, line_chart_save_dir, indicator_name, freq):
        # ifn, line_chart_save_dir = plot_args
        line_chart_folder_dir = line_chart_save_dir
        line_chart_folder_dir.mkdir(parents=True, exist_ok=True)

        df = pd.read_csv(ifn)
        # 将时间列转换为datetime类型
        df['time'] = pd.to_datetime(df['time'])
        # 将时间列设置为索引
        df.set_index('time', inplace=True)
        df = df.resample(f'{freq}H', origin=df.index.values[0]).asfreq()   # 把时间序列补齐
        x_label = 'Date'
        fig, ax = plt.subplots(2, 1, figsize=(45, 8))  # 两个子图，整体图形宽为15，高为8
        
        # fig, axes = plt.subplots(nrows=1, ncols=1, figsize=(8, 6), constrained_layout=True)  # 设置布局大小和间隔
        # plt.figure(figsize=(10, 5))
        
        # 时序图
        ax[1].plot(df.index, df['gts'], label='Observe')
        ax[1].plot(df.index, df['preds'], label='Predict', linestyle='--')
        
        # 设置轴标签
        ax[1].set_xlabel(x_label, fontsize=14)
        ax[1].set_ylabel('Air Pollutant', fontsize=14)
        ax[1].set_title('Observe vs Predicted Values', fontsize=16)

        ax[1].legend()
        ax[1].grid(True)

        # 相关系数图
        ax[0].scatter(df['gts'], df['preds'], alpha=0.6, c='green')

        ax[0].set_title('Correlation between Observe and Predicted Values', fontsize=16)
        ax[0].set_xlabel('Observe', fontsize=14)
        ax[0].set_ylabel('Predict', fontsize=14)

        # 计算相关系数
        correlation = df['gts'].corr(df['preds'])
        # ax[1].text(0.5, 0.1, f'Pearson Correlation: {correlation:.2f}', transform=ax[1].transAxes, fontsize=12, ha='center')
        # 添加相关系数到图像
        ax[0].text(0.05, 0.95, f'Pearson Correlation: {correlation:.2f}', transform=ax[1].transAxes, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
        ax[0].grid(True)

        # 计算差异
        df['Error'] = df['gts'] - df['preds']
        # 计算 MAE
        mae = df['Error'].abs().mean()
        # 计算 MSE
        mse = np.square(df['Error']).mean()
        # 计算 RMSE
        rmse = np.sqrt(mse)
        
        # 添加大标题
        title = ifn.stem + " || {} || MAE:{:.2f} MSE:{:.2f} RMSE:{:.2f}".format(indicator_name, mae, mse, rmse)
        fig.suptitle(title, fontsize=20, y=1.05)  # y 参数用于调整标题的位置
        
        # 调整布局并显示
        plt.tight_layout()

        # 保存图片
        figure_name = f'{indicator_name}/{ifn.stem}'
        s_name = os.path.join(line_chart_folder_dir, indicator_name, ifn.stem+'.png')
        __mkdir__(s_name)
        fig.savefig(s_name, dpi=200, bbox_inches='tight')
        print(f'[Img save at] ||| {s_name}')
        plt.close(fig)



def vars_rmse_mae_smape(predictions, targets, eps=1e-8):
    """
    逐变量 RMSE / MAE / SMAPE。

    SMAPE(x, xhat) = (1/m) Σ |x - xhat| / ((|x| + |xhat|) / 2)
    当分母接近 0（真值与预测均接近 0）时，该项记为 0。

    Args:
        predictions, targets: (bs, N, D) 或可在 dim=(0,1) 上平均的张量
    Returns:
        rmse, mae, smape: 各 (D,)
    """
    mse = torch.mean((predictions - targets) ** 2, dim=(0, 1))
    rmse = torch.sqrt(mse)
    mae = torch.mean(torch.abs(predictions - targets), dim=(0, 1))
    abs_diff = torch.abs(predictions - targets)
    denom = (torch.abs(predictions) + torch.abs(targets)) / 2.0
    ratio = torch.where(denom < eps, torch.zeros_like(abs_diff), abs_diff / denom)
    smape = torch.mean(ratio, dim=(0, 1))
    return rmse, mae, smape


def update_static_metrics(static_dict, step_key, rmse_vars, mae_vars, smape_vars=None):
    """将逐步 RMSE / MAE / SMAPE 写入 static_dict，供 test.py 汇总到 CSV。"""
    static_dict.setdefault('rmse', {})[step_key] = [
        v.item() if hasattr(v, 'item') else float(v) for v in rmse_vars
    ]
    static_dict.setdefault('mae', {})[step_key] = [
        v.item() if hasattr(v, 'item') else float(v) for v in mae_vars
    ]
    if smape_vars is not None:
        static_dict.setdefault('smape', {})[step_key] = [
            v.item() if hasattr(v, 'item') else float(v) for v in smape_vars
        ]


def sudden_changes_mask(
    labels,
    threshold_start=75,
    threshold_change=20,
    null_val=np.nan,
):
    """
    AirFormer sudden-change mask（与 other_model/AirFormer-main/src/utils/metrics.py 一致）。

    对 t=1..T-1：若 curr > threshold_start 或 |curr-prev| > threshold_change，则 mask=1。
    t=0 恒为 0。缺失值位置清零。

    Args:
        labels: (B, T, N) 物理量纲标签
    Returns:
        mask: (B, T, N) float，0/1
    """
    if labels.dim() != 3:
        raise ValueError(f'labels 期望 (B,T,N)，得到 {tuple(labels.shape)}')
    labels = labels.float()
    B, T, N = labels.shape
    mask = torch.zeros(B, T, N, dtype=torch.float32, device=labels.device)
    for t in range(1, T):
        prev = labels[:, t - 1]
        curr = labels[:, t]
        # AirFormer 原实现为两次 where，等价于 OR
        hit = (curr > threshold_start) | (torch.abs(curr - prev) > threshold_change)
        if null_val is None or (isinstance(null_val, float) and np.isnan(null_val)):
            valid = ~(torch.isnan(curr) | torch.isnan(prev))
        else:
            valid = (prev > null_val + 0.1) & (curr > null_val + 0.1)
        mask[:, t] = (hit & valid).float()
    return mask


def _masked_mae_rmse_smape(pred, real, mask, eps=1e-8):
    """
    AirFormer masked MAE / RMSE / SMAPE。
    pred/real/mask: 同形状；若 mask 全 0 则返回 nan。
    SMAPE = mean( |pred-real| / ((|pred|+|real|)/2) )，分母接近 0 时该项为 0。
    """
    mask = mask.float()
    m = torch.mean(mask)
    if (not torch.isfinite(m)) or float(m) <= 0:
        return float('nan'), float('nan'), float('nan')
    mask = mask / m
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)

    abs_err = torch.abs(pred - real) * mask
    sq_err = (pred - real) ** 2 * mask
    abs_err = torch.where(torch.isnan(abs_err), torch.zeros_like(abs_err), abs_err)
    sq_err = torch.where(torch.isnan(sq_err), torch.zeros_like(sq_err), sq_err)
    mae = float(torch.mean(abs_err).item())
    rmse = float(torch.sqrt(torch.mean(sq_err)).item())

    denom = (torch.abs(pred) + torch.abs(real)) / 2.0
    ratio = torch.where(denom < eps, torch.zeros_like(denom), torch.abs(pred - real) / denom)
    smape_err = ratio * mask
    smape_err = torch.where(torch.isnan(smape_err), torch.zeros_like(smape_err), smape_err)
    smape = float(torch.mean(smape_err).item())
    return mae, rmse, smape


def _masked_mae_rmse(pred, real, mask):
    """兼容旧接口：仅返回 MAE / RMSE。"""
    mae, rmse, _ = _masked_mae_rmse_smape(pred, real, mask)
    return mae, rmse


def compute_sudden_change_metrics(
    preds,
    labels,
    threshold_start=75,
    threshold_change=20,
    null_val=np.nan,
):
    """
    Args:
        preds, labels: (B, T, N) 或 (B, T, N, 1)
    Returns:
        mae, rmse, smape, n_points, mask
    """
    if preds.dim() == 4:
        preds = preds.squeeze(-1)
    if labels.dim() == 4:
        labels = labels.squeeze(-1)
    mask = sudden_changes_mask(
        labels,
        threshold_start=threshold_start,
        threshold_change=threshold_change,
        null_val=null_val,
    )
    n_raw = int(mask.sum().item())
    mae, rmse, smape = _masked_mae_rmse_smape(preds, labels, mask)
    return mae, rmse, smape, n_raw, mask


def evaluate_and_save_sudden_change(
    cfg,
    all_pred_dict,
    all_labs_dict,
    static_lines=None,
    static_dict=None,
):
    """
    将逐步收集的预测拼成 (B,T,N,D)，计算 AirFormer Sudden Change MAE/RMSE/SMAPE，
    并写入 result/sudden_change_metrics.csv。
    """
    if not all_pred_dict:
        return None

    steps = sorted(all_pred_dict.keys())
    pred_ls = [torch.concat(all_pred_dict[t], dim=0) for t in steps]
    lab_ls = [torch.concat(all_labs_dict[t], dim=0).to(torch.float32) for t in steps]
    # (B, T, N, D)
    preds = torch.stack(pred_ls, dim=1)
    labels = torch.stack(lab_ls, dim=1)

    thr_start = float(getattr(cfg, 'sudden_change_threshold_start', 75))
    thr_change = float(getattr(cfg, 'sudden_change_threshold_change', 20))
    null_val = getattr(cfg, 'sudden_change_null_val', np.nan)

    out_vars = list(getattr(cfg, 'out_vars', ['PM2.5']))
    rows = []
    for d, ivar in enumerate(out_vars):
        if d >= preds.shape[-1]:
            break
        mae, rmse, smape, n_pts, _ = compute_sudden_change_metrics(
            preds[..., d],
            labels[..., d],
            threshold_start=thr_start,
            threshold_change=thr_change,
            null_val=null_val,
        )
        rows.append({
            'Time': 'SuddenChange',
            'variable': ivar,
            'horizon_steps': int(preds.shape[1]),
            'Test MAE': mae,
            'Test RMSE': rmse,
            'Test SMAPE': smape,
            'n_points': n_pts,
            'threshold_start': thr_start,
            'threshold_change': thr_change,
        })
        msg = (
            f'SuddenChange {ivar} ||| MAE: {mae:.4f} ||| RMSE: {rmse:.4f} '
            f'||| SMAPE: {smape:.4f} ||| n={n_pts} '
            f'(start>{thr_start} | |Δ|>{thr_change})'
        )
        if hasattr(cfg, 'logger') and cfg.logger is not None:
            cfg.logger.info(msg)
        if static_lines is not None:
            static_lines.append(msg)

        if static_dict is not None:
            static_dict.setdefault('sudden_change', {})
            static_dict['sudden_change'][ivar] = {
                'mae': mae, 'rmse': rmse, 'smape': smape, 'n_points': n_pts,
            }

    df = pd.DataFrame(rows)
    save_dir = os.path.join(cfg.result_dir, 'result')
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    # 若同一 result_dir 多次调用（多 horizon），按 horizon 区分文件名
    T = int(preds.shape[1])
    save_path = os.path.join(save_dir, f'sudden_change_metrics_T{T}.csv')
    df.to_csv(save_path, index=False)
    # 同时写一份不带 T 后缀的最新结果，方便直接查看
    latest_path = os.path.join(save_dir, 'sudden_change_metrics.csv')
    df.to_csv(latest_path, index=False)
    if hasattr(cfg, 'logger') and cfg.logger is not None:
        cfg.logger.info(f'[SuddenChange Save at]||| {save_path}')
        cfg.logger.info(f'[SuddenChange Save at]||| {latest_path}')
    return df


def build_metric_summary_dfs(static_dict, out_vars):
    """
    从 static_dict 构造 RMSE / MAE / SMAPE 汇总表。

    Returns:
        df_rmse, df_mae, df_smape: index=step, columns=out_vars
        df_all: 合并列 `{var}_RMSE` / `{var}_MAE` / `{var}_SMAPE`
    """
    df_rmse = pd.DataFrame(static_dict.get('rmse', {})).T
    df_mae = pd.DataFrame(static_dict.get('mae', {})).T
    df_smape = pd.DataFrame(static_dict.get('smape', {})).T
    if len(df_rmse.columns) == len(out_vars):
        df_rmse.columns = out_vars
    if len(df_mae.columns) == len(out_vars):
        df_mae.columns = out_vars
    if len(df_smape.columns) == len(out_vars):
        df_smape.columns = out_vars
    pieces = {}
    for v in out_vars:
        if v in df_rmse.columns:
            pieces[f'{v}_RMSE'] = df_rmse[v]
        if v in df_mae.columns:
            pieces[f'{v}_MAE'] = df_mae[v]
        if v in df_smape.columns:
            pieces[f'{v}_SMAPE'] = df_smape[v]
    df_all = pd.DataFrame(pieces)
    return df_rmse, df_mae, df_smape, df_all


def plot_columns_as_subplots(df, nrows, ncols, save_name):
    """
    绘制 DataFrame 的每一列作为子图的图表。
    
    参数:
    df (pd.DataFrame): 要绘制的 DataFrame。
    nrows (int): 子图的行数。
    ncols (int): 子图的列数。
    """
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(15, 10))  # 调整图像大小
    fig.subplots_adjust(hspace=0.4, wspace=0.4)  # 调整子图之间的间距

    # 遍历所有的列和对应的轴
    for ax, (colname, column_data) in zip(axes.flatten(), df.iteritems()):
        ax.plot(column_data)  # 在当前轴上绘制数据
        ax.set_title(colname)  # 设置子图的标题为列名
        ax.set_xlabel('Index')  # 设置x轴标签
        ax.set_ylabel('Value')  # 设置y轴标签
    
    # 如果有多余的子图轴，关闭它们
    for i in range(len(df.columns), nrows * ncols):
        axes.flatten()[i].axis('off')
    __mkdir__(save_name)
    plt.savefig(save_name)