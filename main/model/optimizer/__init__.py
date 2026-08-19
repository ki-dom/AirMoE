import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, MultiStepLR, CosineAnnealingLR
from .optimizer import (
    WarmupScheduler,
    StepCosineLRScheduler,
    STGCNExponentialDecayScheduler,
    ConstantLRScheduler,
    GTSMultiStepLRScheduler,
    set_param_groups_with_lr,
    print_model_lrs,
    update_optimizer_lr,
)


def build_optimizer(cfg, model):
    if cfg.opt_type == 'Adam':
        adam_eps = getattr(cfg, 'adam_eps', 1e-8)
        optimizer = optim.Adam( model.parameters(),
                                lr=cfg.learning_rate,
                                weight_decay=cfg.weight_decay, eps=adam_eps)
    elif cfg.opt_type == 'SGD':
        optimizer = optim.SGD(  model.parameters(),
                                lr=cfg.learning_rate,
                                weight_decay=cfg.weight_decay)
    elif cfg.opt_type == 'AdamW':
        optimizer = optim.AdamW( model.parameters(),
                                lr=cfg.learning_rate,
                                weight_decay=cfg.weight_decay, eps=1e-8)
    elif cfg.opt_type == 'RMSProp':
        alpha = getattr(cfg, 'rmsprop_alpha', 0.9)
        optimizer = optim.RMSprop(
            model.parameters(),
            lr=cfg.learning_rate,
            alpha=alpha,
            eps=1e-10,
            weight_decay=cfg.weight_decay,
            momentum=getattr(cfg, 'rmsprop_momentum', 0.0),
        )
    else:
        raise ValueError(f'Unknown opt_type: {cfg.opt_type}')

    return optimizer


def build_scheduler(cfg, optimizer, batchs_num, start_batch):
    if cfg.scheduler == 'StepCosineLR':
        scheduler = StepCosineLRScheduler(optimizer, start_epoch=start_batch,
                                              total_epochs=int(cfg.num_epochs * batchs_num), eta_min=1e-9)
    elif cfg.scheduler == 'STGCNExponentialDecay':
        decay_epochs = getattr(cfg, 'stgcn_lr_decay_epochs', 5)
        decay_rate = getattr(cfg, 'stgcn_lr_decay_rate', 0.7)
        decay_steps = decay_epochs * batchs_num
        scheduler = STGCNExponentialDecayScheduler(
            optimizer, cfg.learning_rate, decay_steps, decay_rate=decay_rate)
    elif cfg.scheduler == 'ConstantLR':
        scheduler = ConstantLRScheduler()
    elif cfg.scheduler == 'GTSMultiStepLR':
        milestones = getattr(cfg, 'gts_lr_milestones', [20, 30, 40])
        gamma = getattr(cfg, 'gts_lr_decay_ratio', 0.1)
        scheduler = GTSMultiStepLRScheduler(optimizer, milestones, gamma=gamma)
    else:
        raise ValueError(f'Unknown scheduler: {cfg.scheduler}')
    return scheduler


def build_base_optimizer(cfg, model, params_group):
    if cfg.opt_type == 'Adam':
        optimizer = optim.Adam( params_group,
                                lr=cfg.learning_rate,
                                weight_decay=cfg.weight_decay, eps=1e-8)
    elif cfg.opt_type == 'SGD':
        optimizer = optim.SGD(  params_group,
                                lr=cfg.learning_rate,
                                weight_decay=cfg.weight_decay)
    if cfg.scheduler == 'StepLR':
    # 设置学习率调整策略，每2个epoch下降一次学习率
    #     scheduler = StepLR(optimizer, step_size=cfg.step_size, gamma=0.2)
        scheduler = MultiStepLR(optimizer, milestones=cfg.step_size, gamma=0.2)
    elif cfg.scheduler == 'CosineLR':
        scheduler = CosineAnnealingLR(optimizer, T_max=cfg.num_epochs-1, eta_min=1e-8)
    elif cfg.scheduler == 'StepCosineLR':
        scheduler = StepCosineLRScheduler(optimizer, start_epoch=min(cfg.step_size),
                                          total_epochs=cfg.num_epochs)
    return optimizer, scheduler



def model_forzen(cfg, model, frez_kwds_ls):


    # 冻结层
    for name, param in model.named_parameters():
        if any(keyword in name for keyword in frez_kwds_ls):
            param.requires_grad = True
            cfg.logger.info(f'Training layer: {name}')
        else:
            param.requires_grad = False
            cfg.logger.info(f'Freezing layer: {name}')
    return model


def model_unforzen(cfg, model, frez_kwds_ls):
    

    # 冻结层
    for name, param in model.named_parameters():
        # if any(keyword in name for keyword in frez_kwds_ls):
            if param.requires_grad == False:
                param.requires_grad = True
                cfg.logger.info(f'Unfroze layer: {name}')
    return model
        
    
# def set_param_groups_with_lr(model, keyword_lr_dict):
#     """
#     根据关键词设置模型中不同部分的学习率。

#     参数:
#     model (torch.nn.Module): 需要设置学习率的模型。
#     keyword_lr_dict (dict): 一个包含关键词和对应学习率的字典。

#     返回:
#     param_groups (list): 包含不同学习率的参数组列表。
#     """
#     param_groups = []
#     kwd_dict = {}
#     for keyword, lr in keyword_lr_dict.items():
#         params = [param for name, param in model.named_parameters() if keyword in name]
#         if params:
#             param_groups.append({'params': params, 'lr': lr})
#             print(f"Set learning rate of {lr} for layers containing: '{keyword}'")
#             kwd_dict[keyword] = lr
#     return param_groups, kwd_dict



