"""
MOE4 模型 — 训练配置 (PM2.5 单变量)

SpatialExpert: 静态软聚类 P(N,K) + 全站 self-attention + 距离 bias (1/dist)。
数据/训练入口与 MOE2/MOE3 相同: data_io_moe2, train_moe2, test_moe2
"""

import os
import pandas as pd
import numpy as np
import torch

from .utils import create_logger, load_stat_info, Norm2UnNorm
from .utils import get_prb_met_apl_time_ls
from .moe_time_ls import gene_moe_time_ls


# ============================================================
# 训练配置
# ============================================================
use_gpu = torch.cuda.is_available()
device = "cuda" if use_gpu else "cpu"

work_dir = './work_dir_my/moe4_experiment/mult_step24_moe4_pm25_shaNatCtrl_2016_2023_hpo'

##### Train Setting
start_epoch = 0
rand_seed = 42
num_epochs = 30
batch_size = 64
num_workers = 1
save_interval = 1
display_interval = 60

# 含 2023：valid/test 需加载该年数据；训练时段仍为 2016–2022
years = list(range(2016, 2024))

beg_time = f'2016-01-05 20:00:00'
end_time = f'2022-12-25 23:05:00'
# valid 与 moe4_test_config 测试时段一致
valid_beg_time = f'2023-01-05 20:00:00'
valid_end_time = f'2023-12-25 23:05:00'

# 输入 6 种污染物, 仅预测 PM2.5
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

prb_dir = 'data_preprocess/station_code/NationCtrl/basic_info/pros_time'
met_prb_dict, apl_prb_dict = get_prb_met_apl_time_ls(prb_dir)

# MOE: T 步输入 → T 步输出
step_ls = [24]

train_time_ls = [itime for itime in pd.date_range(start=beg_time, end=end_time, freq=f'{init_freq}H')]
valid_time_ls = [
    itime for itime in pd.date_range(start=valid_beg_time, end=valid_end_time, freq=f'{init_freq}H')
]
train_list_dict = gene_moe_time_ls(
    train_time_ls, freq, step_ls, met_prb_dict, apl_prb_dict, threshold=1.0)
valid_list_dict = gene_moe_time_ls(
    valid_time_ls, freq, step_ls, met_prb_dict, apl_prb_dict, threshold=1.0)

train_method = 'train_moe2'
data_method = 'data_io_moe2'

num_labels = len(out_vars)

# ============================================================
# MOE4 模型参数 (其余与 MOE2/MOE3 一致, 无 cluster_top_m)
# ============================================================
moe_input_dim = 6              # 输入变量数 (6 种污染物)
moe_num_stations = 19          # 站点数
moe_time_steps = 24            # 时间步数 T (= step_ls[0])
moe_hidden_size = 128          # 隐藏层维度 (首跑控显存, 可调大)
moe_embed_channels = 32        # SharedEmbedding 初始通道 C
moe_num_experts = 3
moe_temporal_windows = [4, 12, 24]   # CT-MSA 窗口大小
moe_temporal_heads = 4
moe_spatial_heads = 4
moe_feature_heads = 4
moe_feature_layers = 3             # FeatureExpert 自注意力层数
moe_num_clusters = 4               # SpatialExpert 静态软聚类簇数
moe_dist_bias_eps = 1.0            # 距离 bias: 1/(dist_km + eps), 对角为 0
moe_freq = freq                     # 6 小时间隔
moe_met_channels = 24 * 12 + 8     # 历史气象通道: met(T×12=144) + ems(8) = 152
moe_met_H = 26                     # 气象数据高度
moe_met_W = 31                     # 气象数据宽度

# 模型注册 (项目统一接口)
model_type = 'model_MOE_4'
model_name = 'moe_model'

### Optimizer Setting
opt_type = 'Adam'
learning_rate = 2e-4 
weight_decay = 3e-4                 
dropout = 0.2                      
warmup = True
scheduler = 'StepCosineLR'
step_size = [4, 30, 40, 50]
loss_weight = 'fac_sum'
resume_model = None
pre_model = None

# 损失函数: 'smooth_l1' 或 'mse'
loss_type = 'smooth_l1'
smooth_l1_beta = 1.0

resume_model = None
pre_model = None

########################## Test Setting #########################
#### checkpoint Setting ####
from .utils import gene_test_time_ls

test_module = 'test_moe2'
result_dir = work_dir + '_results_0'
test_dir = os.path.join(result_dir, 'eval')
eval_model = None

if eval_model is not None:
    init_freq = 24
    check_name = eval_model.split('/')[-1].split('.')[0]
    result_dir = os.path.join(test_dir, f'moe4_freq{init_freq}_' + check_name)

    years = list(range(2023, 2024))
    beg_time = f'2023-01-05 20:00:00'
    end_time = f'2023-12-25 23:05:00'
    time_ls = [itime for itime in pd.date_range(start=beg_time, end=end_time, freq=f'{init_freq}H')]
    test_step_ls = [12]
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
