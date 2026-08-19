
# export PATH="/cpfs01/projects-HDD/cfff-4a8d9af84f66_HDD/linyuetan/miniconda3/envs/py38apl/bin:$PATH"
# cd /cpfs01/projects-HDD/cfff-01ff502a0784_HDD/public/linyuetan/trans_fanxu/RAP_shanghai

# python -m torch.distributed.launch --nproc_per_node=2 --master_port=12240 train_step2step.py --configs stageDone_1127_cross_regression_quantileLoss_pretrain_finetune_fuxi_sha_natCtrl_dataioUpdate_v1
# python -m torch.distributed.launch --nproc_per_node=2 --master_port=12240 train_step2step.py --configs demo_step2

# CUDA_VISIBLE_DEVICES=2 python train_step2step.py --configs stageDone_SH_cams_1127_cross_regression_quantileLoss_pretrain_finetune_sha_natCtrl_dataioUpdate_v1
# CUDA_VISIBLE_DEVICES=1 python train_step2step.py --configs mytrain_config
# CUDA_VISIBLE_DEVICES=2 python train_step2step.py --configs densenet_train_config
# CUDA_VISIBLE_DEVICES=2 python train_step2step.py --configs airformer_train_config
CUDA_VISIBLE_DEVICES=2 python train_step2step.py --configs moe4_train_config
# CUDA_VISIBLE_DEVICES=0 python train_step2step.py --config_pkg configs_BJ --configs moe4_train_config
# CUDA_VISIBLE_DEVICES=0 python train_step2step.py --configs moe7_train_config