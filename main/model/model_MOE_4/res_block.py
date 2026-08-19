"""
ResBlock + conv_inm — 从 mymodel2 复制，用于 FeatureExpert 视觉编码器。

包含:
- BasicBlock:   标准残差块 (Conv + BN + ReLU, stride=1)
- ConvBlock:    卷积 + 归一化 + 激活
- ResBlock:     残差块 = BasicBlock + ConvBlock (支持 stride≠1 下采样)
- conv_inm:     InstanceNorm2d 封装
"""

import torch
import torch.nn as nn


# ============================================================
# InstanceNorm2d 封装
# ============================================================
class conv_inm(nn.Module):
    def __init__(self, embed_dim, eps=1e-6):
        super().__init__()
        self.norm = nn.InstanceNorm2d(
            num_features=embed_dim, eps=eps, affine=False, track_running_stats=False)

    def forward(self, x):
        return self.norm(x)


# ============================================================
# BasicBlock — 标准残差块 (ResNet 18/34 风格，expansion=1)
# ============================================================
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, conv_norm=nn.BatchNorm2d):
        super().__init__()

        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3,
                      stride=stride, padding=1, bias=False),
            conv_norm(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels * BasicBlock.expansion,
                      kernel_size=3, padding=1, bias=False),
            conv_norm(out_channels * BasicBlock.expansion),
        )

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != BasicBlock.expansion * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * BasicBlock.expansion,
                          kernel_size=1, stride=stride, bias=False),
                conv_norm(out_channels * BasicBlock.expansion),
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.residual_function(x) + self.shortcut(x))


# ============================================================
# ConvBlock — 卷积 + 归一化 + SiLU 激活
# ============================================================
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride,
                 conv_norm, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, stride=stride,
                              kernel_size=kernel_size, padding=padding, bias=False)
        self.bn = conv_norm(out_channels)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


# ============================================================
# ResBlock — 视觉编码器基本块 (BasicBlock + 下采样 Conv)
# ============================================================
class ResBlock(nn.Module):
    """残差块 = BasicBlock(stride=1) + ConvBlock(可选 stride≠1 下采样)。"""
    def __init__(self, in_channels, out_channels, conv_norm, stride=1, padding=0):
        super().__init__()
        self.res_0 = BasicBlock(in_channels, out_channels,
                                conv_norm=conv_norm, stride=1)
        self.conv_0 = ConvBlock(out_channels, out_channels,
                                conv_norm=conv_norm, kernel_size=3,
                                stride=stride, padding=padding)

    def forward(self, x):
        x = self.res_0(x)
        x = self.conv_0(x)
        return x
