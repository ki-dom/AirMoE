"""
Spatial Attention - 空间注意力模块

提供统一的多头注意力，支持自注意力和交叉注意力，
同时用于 SpatialExpert 和 FeatureExpert。

核心特性:
- MultiHeadAttention: 标准多头注意力（自注意/交叉注意，无掩码）
- SpatialTransformerBlock: Pre-Norm 残差块 (Attn + MLP)
- SpatialAttentionEncoder: 多层 SpatialTransformerBlock 堆叠
- FeedForward: 标准 FFN
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .ct_msa_attention import PreNormBlock


# ============================================================
# 统一多头注意力（自注意力 / 交叉注意力）
# ============================================================
class MultiHeadAttention(nn.Module):
    """
    标准多头注意力，支持自注意力和交叉注意力。

    - 自注意力模式: forward(q=x), k=None, v=None → q=k=v=x
    - 交叉注意力模式: forward(q=query, k=key, v=value)

    与 CT-MSA 的区别：
    - 无因果掩码：token 间可互相看到（双向）
    - 无窗口限制：所有 token 间完全连接
    - 无位置编码：由外部处理

    Pre-Norm 和残差连接由外部的 PreNormBlock 负责，
    本模块只做纯注意力计算。
    """

    def __init__(self, dim, num_heads, dropout=0.1):
        super().__init__()

        assert dim % num_heads == 0, f"dim({dim}) 必须被 num_heads({num_heads}) 整除"

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_q = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, q, k=None, v=None, attn_bias=None):
        """
        Args:
            q: (bs, seq_q, C) — 查询序列
            k: (bs, seq_kv, C) | None — 键序列，None 则用 q
            v: (bs, seq_kv, C) | None — 值序列，None 则用 k
            attn_bias: (bs, 1, seq_q, seq_kv) | (bs, num_heads, seq_q, seq_kv) | None
        Returns:
            out: (bs, seq_q, C) — 注意力输出（纯计算，无残差）
        """
        if k is None:
            k = q
        if v is None:
            v = k

        bs = q.shape[0]

        q = self.W_q(q).reshape(bs, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(k).reshape(bs, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(v).reshape(bs, -1, self.num_heads, self.head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            attn = attn + attn_bias
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(bs, -1, self.dim)
        out = self.W_o(out)
        out = self.proj_drop(out)

        return out


# ============================================================
# 标准 FFN
# ============================================================
class FeedForward(nn.Module):
    """标准 FFN: Linear → GELU → Dropout → Linear → Dropout。"""

    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# Spatial Transformer Block（单块：PreNorm(Attn) + PreNorm(MLP)）
# ============================================================
class SpatialTransformerBlock(nn.Module):
    """
    单个 Spatial Transformer Block。

    结构（与 CTMSABlock 完全一致）：
        Input → LayerNorm → SpatialMultiHeadAttention → +残差
             → LayerNorm → MLP(GELU) → +残差 → Output

    采用 Pre-Norm 架构，通过 PreNormBlock 包装子层。
    """

    def __init__(self, dim, num_heads, mlp_ratio=2.0, dropout=0.1):
        super().__init__()

        # ---- 空间注意力子层 ----
        self.attn = MultiHeadAttention(
            dim=dim,
            num_heads=num_heads,
            dropout=dropout
        )

        # ---- MLP 子层（GELU，与 CTMSABlock 一致）----
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout),
        )

        # ---- Pre-Norm 残差连接 ----
        self.attn_block = PreNormBlock(dim, self.attn, dropout=dropout)
        self.mlp_block = PreNormBlock(dim, self.mlp, dropout=dropout)

    def forward(self, x):
        """
        Args:
            x: (bs, N, C) — 输入序列
        Returns:
            out: (bs, N, C) — 输出序列
        """
        # LayerNorm → SpatialMultiHeadAttention → 残差
        x = self.attn_block(x)

        # LayerNorm → MLP → 残差
        x = self.mlp_block(x)

        return x


# ============================================================
# Spatial Attention Encoder（多层堆叠）
# ============================================================
class SpatialAttentionEncoder(nn.Module):
    """
    空间注意力编码器（多层 SpatialTransformerBlock 堆叠）。

    与 CausalWindowedMultiHeadSelfAttention 风格一致：
    纯粹的多层 Transformer Block 堆叠，不包含输入/输出投影。
    """

    def __init__(self, dim, num_layers=3, num_heads=4, mlp_ratio=2.0, dropout=0.1):
        super().__init__()

        self.blocks = nn.ModuleList([
            SpatialTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

    def forward(self, x):
        """
        Args:
            x: (bs, N, C)
        Returns:
            out: (bs, N, C)
        """
        for block in self.blocks:
            x = block(x)
        return x


# ============================================================
# 测试 & 调试
# ============================================================
if __name__ == '__main__':

    print("=" * 60)
    print("测试 MultiHeadAttention（自注意力模式）")
    print("=" * 60)

    bs, N, C = 2, 19, 128
    x = torch.randn(bs, N, C)

    attn = MultiHeadAttention(dim=C, num_heads=4, dropout=0.1)
    out = attn(x)  # self-attention: q=x, k=v=None
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {out.shape}")

    print("\n" + "=" * 60)
    print("测试 MultiHeadAttention（交叉注意力模式）")
    print("=" * 60)

    q = torch.randn(bs, 6, C)   # 6 个查询 token
    kv = torch.randn(bs, N, C)  # 19 个 KV token
    out = attn(q, kv, kv)
    print(f"查询形状: {q.shape}, KV形状: {kv.shape}")
    print(f"输出形状: {out.shape}")

    print("\n" + "=" * 60)
    print("测试 SpatialTransformerBlock（PreNorm 包装）")
    print("=" * 60)

    block = SpatialTransformerBlock(
        dim=C, num_heads=4, mlp_ratio=2.0, dropout=0.1)
    out = block(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {out.shape}")

    print("\n" + "=" * 60)
    print("测试 SpatialAttentionEncoder (3层)")
    print("=" * 60)

    encoder = SpatialAttentionEncoder(
        dim=C,
        num_layers=3,
        num_heads=4,
        mlp_ratio=2.0,
        dropout=0.1
    )
    out = encoder(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {out.shape}")

    # 参数量统计
    total_params = sum(p.numel() for p in encoder.parameters())
    print(f"\nSpatialAttentionEncoder 参数量: {total_params:,}")
