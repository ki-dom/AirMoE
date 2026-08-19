
# export PATH="/cpfs01/projects-HDD/cfff-4a8d9af84f66_HDD/linyuetan/miniconda3/envs/py38apl/bin:$PATH"
# cd /cpfs01/projects-HDD/cfff-01ff502a0784_HDD/public/linyuetan/trans_fanxu/RAP_shanghai

# python test.py --configs stage0_1211_huabei_cross_regression_BiAttn_finetune_natCtrl_dataioUpdate_v1 --local_rank 1

# CUDA_VISIBLE_DEVICES=2 python test.py --configs stageDone_SH_cams_1127_fuxi_test_cross_regression_quantileLoss_pretrain_finetune_sha_natCtrl_dataioUpdate_v1
# CUDA_VISIBLE_DEVICES=1 python test.py --configs mytest_config
# CUDA_VISIBLE_DEVICES=2 python test.py --configs densenet_test_config
# CUDA_VISIBLE_DEVICES=0 python test.py --configs airformer_test_config
# CUDA_VISIBLE_DEVICES=3 python test.py --configs moe4_test_config
# CUDA_VISIBLE_DEVICES=0 python test.py --config_pkg configs_BJ --configs moe4_test_config
# CUDA_VISIBLE_DEVICES=0 python test.py --configs moe5_test_config
CUDA_VISIBLE_DEVICES=0 python test.py --config_pkg configs_BJ --configs moe4_test_config
# CUDA_VISIBLE_DEVICES=0 python test.py --configs moe4_hpo_test_config
# CUDA_VISIBLE_DEVICES=0 python test.py --config_pkg configs_BJ --configs moe4_hpo_test_config
# CUDA_VISIBLE_DEVICES=0 python test.py --config_pkg configs_BJ --configs dualode_test_config
# CUDA_VISIBLE_DEVICES=0 python test.py --config_pkg configs_BJ --configs stgcn_test_config
# CUDA_VISIBLE_DEVICES=1 python test.py --configs mtsf_test_config
# CUDA_VISIBLE_DEVICES=1 python test.py --configs gts_test_config
# CUDA_VISIBLE_DEVICES=1 python test.py --configs stgcn_test_config