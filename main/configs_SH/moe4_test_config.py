"""
MOE4 模型 — 测试配置 (PM2.5 单变量)

须与 moe4_train_config.py 模型参数保持一致。
"""

import os
import pandas as pd
import numpy as np
import torch

from .utils import create_logger, load_stat_info, Norm2UnNorm
from .utils import get_prb_met_apl_time_ls
from .moe_time_ls import gene_moe_time_ls


# ============================================================
# 测试配置
# ============================================================
use_gpu = torch.cuda.is_available()
device = "cuda" if use_gpu else "cpu"

work_dir = './work_dir_my/moe4_experiment/mult_step24_moe4_pm25_shaNatCtrl_2016_2023_v3'

##### Train Setting (shared for model build)
start_epoch = 0
rand_seed = 2024
num_epochs = 30
batch_size = 32
num_workers = 1
save_interval = 1
display_interval = 60

years = list(range(2023, 2024))  # 测试: 仅 2023 年

beg_time = f'2023-01-05 20:00:00'
end_time = f'2023-12-25 23:05:00'

out_vars = ['PM2.5']
inp_vars = ['SO2', 'NO2', 'PM10', 'PM2.5', 'CO', 'O3']
all_vars = ['AQI', 'SO2', 'NO2', 'PM10', 'PM2.5', 'CO', 'O3']
out_vars_index = [all_vars.index(ivar) for ivar in out_vars]
inp_vars_index = [all_vars.index(ivar) for ivar in inp_vars]

apl_vars = ['AQI', 'SO2', 'NO2', 'PM10', 'PM2.5', 'CO', 'O3']
ems_vars = ['emsbc', 'emsoc', 'emsso2', 'emsn2o', 'emsnh3', 'emsnmvocs', 'emsnox', 'emsco']

region_dict = {
    'inner': {
        'lat0p1': np.linspace(32.5, 30, 26),
        'lon0p1': np.linspace(119.5, 122.5, 31),
        'resolution': '0p1'
    },
    'outer': {
        'lat0p1': np.linspace(36, 26, 41),
        'lon0p1': np.linspace(114, 126, 49),
        'resolution': '0p25'}
}

num_steps = 28
freq = 3
init_freq = 3

time_ls = [itime for itime in pd.date_range(start=beg_time, end=end_time, freq=f'{init_freq}H')]

prb_dir = 'data_preprocess/station_code/NationCtrl/basic_info/pros_time'
met_prb_dict, apl_prb_dict = get_prb_met_apl_time_ls(prb_dir)

step_ls = [24]
test_step_ls = [24]

test_list_dict = gene_moe_time_ls(time_ls, freq, test_step_ls, met_prb_dict, apl_prb_dict, threshold=1)

train_method = 'train_moe2'
data_method = 'data_io_moe2'

num_labels = len(out_vars)

# ============================================================
# MOE4 模型参数 (须与 moe4_train_config.py 保持一致)
# ============================================================
moe_input_dim = 6              # 输入变量数 (6 种污染物)
moe_num_stations = 19          # 站点数
moe_time_steps = 24            # 时间步数 T (= step_ls[0])
moe_hidden_size = 128          # 隐藏层维度
moe_embed_channels = 32        # SharedEmbedding 初始通道 C
moe_num_experts = 3
moe_temporal_windows = [4, 12, 24]   # CT-MSA 窗口大小
moe_temporal_heads = 4
moe_spatial_heads = 4
moe_feature_heads = 4
moe_feature_layers = 3             # FeatureExpert 自注意力层数
moe_num_clusters = 4               # SpatialExpert 静态软聚类簇数
moe_dist_bias_eps = 1.0            # 距离 bias: 1/(dist_km + eps), 对角为 0
moe_freq = freq                     # 时间步间隔
moe_met_channels = 24 * 12 + 8     # 历史气象通道: met(T×12=144) + ems(8) = 152
moe_met_H = 26                     # 气象数据高度
moe_met_W = 31                     # 气象数据宽度

model_type = 'model_MOE_4'
model_name = 'moe_model'

#### Optimizer Setting (for model build compatibility)
opt_type = 'Adam'
learning_rate = 5e-4
weight_decay = 1e-4
dropout = 0.1
warmup = True
scheduler = 'StepCosineLR'
step_size = [4, 30, 40, 50]
loss_weight = 'fac_sum'

resume_model = None
pre_model = None

########################## Test Setting #########################
test_module = 'test_moe2'
result_dir = work_dir + '_results_0'
test_dir = os.path.join(result_dir, 'eval')

# IMPORTANT: 设置为你的 MOE4 checkpoint 路径
eval_model = os.path.join(work_dir, 'model', 'epoch_29.pth')

if eval_model is not None:
    init_freq = 3
    check_name = eval_model.split('/')[-1].split('.')[0]
    result_dir = os.path.join(test_dir, f'moe4_freq{init_freq}_' + check_name)

    time_ls = [itime for itime in pd.date_range(start=beg_time, end=end_time, freq=f'{init_freq}H')]
    test_step_ls = [24]
    test_list_dict = gene_moe_time_ls(time_ls, freq, test_step_ls, met_prb_dict, apl_prb_dict, threshold=1)

if eval_model is not None:
    logger = create_logger(result_dir, 'Test')
else:
    logger = create_logger(work_dir)

###### data setting ######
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
    lon_lat_info, grid_ls = load_stat_info(apl_csv_dir)
    mean_df = pd.read_csv(os.path.join(apl_csv_dir, 'mean_grid_df.csv'), index_col=0)
    std_df = pd.read_csv(os.path.join(apl_csv_dir, 'std_grid_df.csv'), index_col=0)
    data_trans = Norm2UnNorm(mean_df, std_df, grid_ls, all_vars)

    apl_inner_mean_nc = 'data_new/statistic/statistic_cams_merge_SH/shanghai/mean.nc'
    apl_inner_std_nc = 'data_new/statistic/statistic_cams_merge_SH/shanghai/std.nc'
    apl_inner_mean_max = 'data_new/statistic/statistic_cams_merge_SH/shanghai/max_mean.nc'
    apl_outer_mean_nc = 'basic_data/stic/yangtze/mean.nc'
    apl_outer_std_nc = 'basic_data/stic/yangtze/std.nc'
    apl_outer_mean_max = 'basic_data/stic/yangtze/max_mean.nc'

    region_dict = region_dict

    def __init__(self):
        pass


data_cfg = data_cfg()
