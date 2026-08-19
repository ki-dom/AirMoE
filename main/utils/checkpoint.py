import os
import torch
import torch.nn as nn
from collections import OrderedDict

from .commn import get_rank



def __mkdir__(file_name):
    dir_name = os.path.dirname(file_name)
    if not os.path.exists(dir_name):
        try:
            os.makedirs(dir_name)
        except:
            pass

def save_checkpoint(file_name, model, epoch, optimizer=None, scheduler=None):

    __mkdir__(file_name)
    save_dict = OrderedDict()
    if get_rank() == 0:
        if hasattr(model, 'module'):
            model = model.module
        save_dict['model_base'] = model.state_dict()
        save_dict['plan'] = dict(epoch=epoch)
        if optimizer is not None:
            save_dict['optimizer'] = optimizer.state_dict()
        # if scheduler is not None:
        #     save_dict['scheduler'] = scheduler.state_dict()
        torch.save(save_dict, file_name)


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    # 加载checkpoint
    if hasattr(model, 'module'):
        model = model.module
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model_dict = model.state_dict()
    ckpt_dict = checkpoint['model_base']
    check_ = OrderedDict()
    for k, v in model_dict.items():
        if k not in ckpt_dict:
            print(f'[load_checkpoint] {k} not in checkpoint, keep init weights')
            check_[k] = v
            continue
        if v.shape != ckpt_dict[k].shape:
            raise RuntimeError(
                f'shape mismatch for {k}: checkpoint {tuple(ckpt_dict[k].shape)} '
                f'vs model {tuple(v.shape)}')
        check_[k] = ckpt_dict[k]
    model.load_state_dict(check_)
    # 获取优化器的参数
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer'])
    # 获取调度器的参数
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint['scheduler'])

    if 'plan' in checkpoint:
        plan = checkpoint['plan']
    else:
        plan = None

    return model, optimizer, scheduler, plan





def load_checkpoint_base_on_model(cfg, checkpoint_path, model, optimizer=None, scheduler=None):
    
    if hasattr(model, 'module'):
            model = model.module
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    # 获取模型的参数
    checkpoint_model_keys = [ikey for ikey in checkpoint['model_base'].keys()]
    model_dict = model.state_dict()
    check_ = OrderedDict()
    kwds_dict = {}
    for num, (k, v) in enumerate(model_dict.items()):
        # if k != checkpoint_model_keys[num]:
        if k not in checkpoint['model_base']:
            check_[k] = model_dict[k]
            print(f'{k} weight init')
            kwds_dict[k] = 0
        else:
            if v.shape != checkpoint['model_base'][k].shape:
                model_dict[k][:,:checkpoint['model_base'][k].shape[1]] = checkpoint['model_base'][k]
                check_[k] = model_dict[k]
                kwds_dict[k] = 0
                print(f'{k} shape weight init')
            else:
                check_[k] = checkpoint['model_base'][k].to(v)
                print(f'{k} weight inherit')
        if cfg.head_weight_init:
            if k in ['decoder.0.head_base.weight', 'decoder.0.head_delta.weight']:
                check_[k] = model_dict[k]
    model.load_state_dict(check_)
    return model, kwds_dict


def load_checkpoint_mixprec_model(checkpoint_path, model, optimizer=None, scheduler=None):
    
    if hasattr(model, 'module'):
            model = model.module
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    # 获取模型的参数
    checkpoint_model_keys = [ikey for ikey in checkpoint['model_base'].keys()]
    model_dict = model.state_dict()
    check_ = OrderedDict()
    kwds_dict = {}
    for num, (k, v) in enumerate(model_dict.items()):
        if k != checkpoint_model_keys[num]:
            print('stop')
        check_[k] = checkpoint['model_base'][checkpoint_model_keys[num]].to(v.dtype)
        # if k in ['decoder.0.head_base.weight', 'decoder.0.head_delta.weight']:
        #     check_[k] = model_dict[k]
    model.load_state_dict(check_)
    return model, kwds_dict