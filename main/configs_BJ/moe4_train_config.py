"""MOE4 北京训练配置 — 2017 训练。"""

import os
import pandas as pd

from .bj_common import *

work_dir = './work_dir_bj/moe4_experiment/mult_step24_moe4_pm25_beijing_2017_2018_v2'

start_epoch = 0
num_epochs = 30
batch_size = 64
save_interval = 1
display_interval = 60


years = [2017, 2018]
beg_time = '2017-01-05 20:00:00'
end_time = '2017-12-25 23:00:00'
valid_beg_time = '2018-01-05 20:00:00'  # 与 moe4_test_config 一致
valid_end_time = '2018-03-20 23:00:00'

met_prb_dict, apl_prb_dict, valid_aq_keys, valid_met_keys = get_bj_prb_met_apl_time_ls(
    BJ_PRB_DIR, years=years)

train_time_ls = [t for t in pd.date_range(start=beg_time, end=end_time, freq=f'{init_freq}H')]
valid_time_ls = [
    t for t in pd.date_range(start=valid_beg_time, end=valid_end_time, freq=f'{init_freq}H')
]
train_list_dict = gene_bj_time_ls(
    train_time_ls, freq, step_ls, met_prb_dict, apl_prb_dict, valid_aq_keys, valid_met_keys,
    require_met=True, threshold=1.0)
valid_list_dict = gene_bj_time_ls(
    valid_time_ls, freq, step_ls, met_prb_dict, apl_prb_dict, valid_aq_keys, valid_met_keys,
    require_met=True, threshold=1.0)

train_method = 'train_moe2'
data_method = 'data_io_bj_moe'
test_module = 'test_moe2'

moe_input_dim = 6
moe_num_stations = NUM_STATIONS
moe_time_steps = 24
moe_hidden_size = 128
moe_embed_channels = 32
moe_num_experts = 3
moe_temporal_windows = [4, 12, 24]
moe_temporal_heads = 4
moe_spatial_heads = 4
moe_feature_heads = 4
moe_feature_layers = 3
moe_num_clusters = 5
moe_dist_bias_eps = 1.0
moe_freq = freq
moe_met_channels = MOE_MET_CHANNELS
moe_met_H = MOE_MET_H
moe_met_W = MOE_MET_W

model_type = 'model_MOE_4'
model_name = 'moe_model'

opt_type = 'Adam'
learning_rate = 3.5e-5    
weight_decay = 1e-4                     
dropout = 0.3                           
warmup = True
scheduler = 'StepCosineLR'
step_size = [4, 30, 40, 50]
loss_weight = 'fac_sum'
loss_type = 'smooth_l1'              
smooth_l1_beta = 1.0
resume_model = None
pre_model = None


result_dir = work_dir + '_results_0'
test_dir = os.path.join(result_dir, 'eval')
eval_model = None
logger = create_logger(work_dir)
data_cfg = make_data_cfg(years)
