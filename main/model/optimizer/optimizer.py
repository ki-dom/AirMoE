import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

class WarmupScheduler(object):
    def __init__(self, cfg, optimizer, start_lr=1e-8, stop_lr=1e-3, warmup_steps=10000, frequent=15):
        super(WarmupScheduler, self).__init__()
        self.optimizer = optimizer
        self.start_lr = start_lr
        self.stop_lr = stop_lr
        self.steps = float(warmup_steps)
        self.count = 0.
        self.frequent = frequent
        self.cfg = cfg

    def __call__(self):
        if self.count < self.steps and self.start_lr < self.stop_lr:
            self.count += 1
            next_lr = (self.count/self.steps)*(self.stop_lr - self.start_lr) + self.start_lr
            self.optimizer.param_groups[0]['lr'] = next_lr
            if self.count % self.frequent == 0:
                self.cfg.logger.info('warmup step: %d/%d next batch lr=%.2e' % (self.count, int(self.steps), next_lr))
                print('warmup step: %d/%d next batch lr=%.2e' % (self.count, int(self.steps), next_lr))


def set_param_groups_with_lr(model, keyword_lr_dict, lr, base_lr):
    """
    根据关键词设置模型中不同部分的学习率。
    """
    param_groups = []
    kwd_dict = {}
    for name, param in model.named_parameters():
        if any(keyword in name for keyword in keyword_lr_dict):
            # Find the corresponding learning rate from keyword_lr_dict
            keyword_lr = lr
            param_groups.append({'params': param, 'lr': keyword_lr})
        else:
            param_groups.append({'params': param, 'lr': base_lr})
    for i, param_group in enumerate(param_groups):
        param_names = [name for name, _ in model.named_parameters() if _ is param_group['params']]
        lr = param_group['lr']
        print(f"Param Group {i + 1}: Parameters: {param_names}, Learning Rate: {lr}")
    return param_groups, kwd_dict


def print_model_lrs(model, optimizer):
    """
    打印出模型每一个模块的学习率。
    """
    # 创建一个从参数到学习率的映射
    param_lr_mapping = {}
    for param_group in optimizer.param_groups:
        lr = param_group['lr']
        for param in param_group['params']:
            param_name = next(name for name, p in model.named_parameters() if p is param)
            param_lr_mapping[param_name] = lr

    # 打印每个模块的学习率
    print("Module Learning Rates:")
    for name, lr in param_lr_mapping.items():
        print(f"{name}: Learning Rate = {lr}")

def update_optimizer_lr(optimizer, new_lr):
    """
    更新优化器中所有参数组的学习率为统一的值。
    
    参数:
    optimizer (torch.optim.Optimizer): 需要更新学习率的优化器。
    new_lr (float): 要设置的新学习率。
    """
    for param_group in optimizer.param_groups:
        param_group['lr'] = new_lr


class StepCosineLRScheduler(object):
    def __init__(self, optimizer, start_epoch, total_epochs, eta_min=1e-8):
        self.optimizer = optimizer
        self.start_epoch = start_epoch
        self.total_epochs = total_epochs

        # 定义 LambdaLR 调度器，前 `start_epoch` 保持学习率不变
        self.lambda_lr = lambda epoch: 1.0 if epoch < start_epoch else 1
        self.lambda_scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=self.lambda_lr)
        # 定义 CosineAnnealingLR 调度器
        self.cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=(total_epochs - start_epoch), eta_min=eta_min)

    def step(self, epoch):
        # 在前 `start_epoch` 使用 LambdaLR 调度器，之后使用 CosineAnnealingLR 调度器
        if epoch < self.start_epoch:
            self.lambda_scheduler.step()
        else:
            self.cosine_scheduler.step()


class STGCNExponentialDecayScheduler(object):
    """
    对齐 STGCN 原版 tf.train.exponential_decay:
        decay_steps = decay_epochs * batches_per_epoch, decay_rate=0.7, staircase=True
    """

    def __init__(self, optimizer, initial_lr, decay_steps, decay_rate=0.7):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.decay_steps = max(int(decay_steps), 1)
        self.decay_rate = decay_rate
        self._last_step = -1

    def step(self, global_step):
        if global_step == self._last_step:
            return
        self._last_step = global_step
        factor = self.decay_rate ** (global_step // self.decay_steps)
        lr = self.initial_lr * factor
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr


class ConstantLRScheduler(object):
    """固定学习率 (PM2.5-GNN 原版无 lr decay)。"""

    def step(self, global_step=None):
        return


class GTSMultiStepLRScheduler(object):
    """对齐 GTS 原版 MultiStepLR (按 epoch 衰减)。"""

    def __init__(self, optimizer, milestones, gamma=0.1):
        self.optimizer = optimizer
        self.milestones = sorted(int(m) for m in milestones)
        self.gamma = gamma
        self._epoch = -1

    def step(self, global_step=None):
        return

    def step_epoch(self):
        self._epoch += 1
        if self._epoch in self.milestones:
            for param_group in self.optimizer.param_groups:
                param_group['lr'] *= self.gamma


if __name__ == '__main__':
    import torch
    import torch.optim as optim
    import torch.nn as nn
    import matplotlib.pyplot as plt

    # 定义一个简单的模型
    model = nn.Linear(10, 1)

    lr_ = 0.0001
    # 定义优化器
    optimizer = optim.SGD(model.parameters(), lr=lr_)

    # 定义总的训练周期数
    total_epochs = 50

    # 定义开始降低学习率的epoch
    start_epoch = 5

    schedualer = StepCosineLRScheduler(optimizer, start_epoch, total_epochs)

    # 模拟训练过程并记录每个 epoch 的学习率
    lrs = []

    for epoch in range(total_epochs):
        # 训练步骤（省略）...

        # 在前 `start_epoch` 使用 LambdaLR 调度器，之后使用 CosineAnnealingLR 调度器
        schedualer.step(epoch)

        # 记录当前学习率
        lrs.append(optimizer.param_groups[0]['lr'])
        print(f"Epoch {epoch + 1}, Learning Rate: {optimizer.param_groups[0]['lr']}")

    # 绘制学习率变化曲线
    plt.plot(range(1, total_epochs + 1), lrs)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.savefig('./cos_deline_lr.png')