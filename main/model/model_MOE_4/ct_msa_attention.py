"""
Causal Temporal Multi-Head Self-Attention (CT-MSA)

带因果掩码和分块窗口的多头自注意力机制，用于时间序列建模。
分块大小逐层扩大：Block 1 (W=4) → Block 2 (W=8) → Block 3 (W=12)

核心特性:
1. 因果掩码（Causal Mask）：确保不会看到未来时间点
2. 分块掩码（Chunked Window Mask）：将序列分块，块内独立做因果注意力
3. 两种掩码组合：块内因果性，块间无交互

示例 (T=12):
    W=4:  [t1 t2 t3 t4]  [t5 t6 t7 t8]  [t9 t10 t11 t12]  ← 3个独立块
    W=8:  [t1 t2 t3 t4 t5 t6 t7 t8]  [t9 t10 t11 t12]      ← 2个独立块
    W=12: [t1 t2 t3 t4 t5 t6 t7 t8 t9 t10 t11 t12]         ← 1个整块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class CausalWindowedAttention(nn.Module):
    """
    带因果掩码和分块窗口的多头自注意力。

    分块策略:
    - 将序列按 window_size 分块，每个块内独立计算
    - 块内应用因果掩码，确保不看到未来
    - 块间无信息交互

    示例 (T=12, W=4):
        块0: t0, t1, t2, t3  ← 块内因果注意力
        块1: t4, t5, t6, t7  ← 块内因果注意力
        块2: t8, t9, t10, t11  ← 块内因果注意力
    """

    def __init__(self, dim, num_heads, window_size=4, dropout=0.1):
        super().__init__()

        assert dim % num_heads == 0, f"dim({dim}) 必须被 num_heads({num_heads}) 整除"

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.scale = self.head_dim ** -0.5

        # QKV 投影
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)

    def _create_block_mask(self, T, device):
        """
        创建分块因果掩码。

        掩码规则:
        - 块内：只能看到当前和过去的token（因果掩码）
        - 块间：完全遮蔽（无交互）

        Args:
            T: 序列长度
            device: 设备
        Returns:
            mask: (T, T) bool 张量，True=可见
        """
        # 初始化全零掩码
        mask = torch.zeros(T, T, dtype=torch.bool, device=device)

        # 计算块数
        num_chunks = (T + self.window_size - 1) // self.window_size

        # 对每个块单独创建因果掩码
        for chunk_idx in range(num_chunks):
            start = chunk_idx * self.window_size
            end = min((chunk_idx + 1) * self.window_size, T)
            chunk_len = end - start

            # 块内因果掩码（下三角）
            chunk_mask = torch.tril(
                torch.ones(chunk_len, chunk_len,
                           dtype=torch.bool, device=device),
                diagonal=0
            )

            # 填充到全局掩码
            mask[start:end, start:end] = chunk_mask

        return mask

    def forward(self, x):
        """
        Args:
            x: (bs, T, C) — 输入序列
        Returns:
            out: (bs, T, C) — 注意力输出
        """
        bs, T, C = x.shape

        # ---- 1. 生成 Q, K, V ----
        qkv = self.qkv(x)  # (bs, T, 3*C)
        qkv = rearrange(qkv, 'bs t (three h d) -> three bs h t d',
                        three=3, h=self.num_heads)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (bs, num_heads, T, head_dim)

        # ---- 2. 构建分块因果掩码 ----
        attn_mask = self._create_block_mask(T, x.device)  # (T, T)

        # ---- 3. 计算注意力分数 ----
        attn_scores = torch.matmul(
            q, k.transpose(-1, -2)) * self.scale  # (bs, num_heads, T, T)

        # 应用掩码：masked_fill 将 False 位置设为 -inf
        attn_scores = attn_scores.masked_fill(
            ~attn_mask.unsqueeze(0).unsqueeze(0),  # 广播到 (1, 1, T, T)
            float('-inf')
        )

        # ---- 4. Softmax + Dropout ----
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_drop(attn_probs)

        # ---- 5. 加权求和 ----
        out = torch.matmul(attn_probs, v)  # (bs, num_heads, T, head_dim)

        # ---- 6. 恢复形状 + 投影 ----
        out = rearrange(out, 'bs h t d -> bs t (h d)')  # (bs, T, C)
        out = self.proj(out)
        out = self.proj_drop(out)

        return out


class PreNormBlock(nn.Module):
    """
    Pre-Norm 残差块。

    结构: x + Sublayer(LayerNorm(x))

    相比 Post-Norm 有更好的训练稳定性和梯度流。
    """

    def __init__(self, dim, sublayer, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.sublayer = sublayer
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(self.sublayer(self.norm(x)))


class CTMSABlock(nn.Module):
    """
    Causal Temporal Multi-Head Self-Attention Block (CT-MSA Block)

    对应论文中的单个 Block 结构（右图）：
        输入 → LayerNorm → CT-MSA → +残差 → LayerNorm → MLP → +残差 → 输出

    采用 Pre-Norm 架构。
    """

    def __init__(self, dim, num_heads, window_size=4, mlp_ratio=4.0, dropout=0.1):
        super().__init__()

        # ---- CT-MSA 子层 ----
        self.attn = CausalWindowedAttention(
            dim=dim,
            num_heads=num_heads,
            window_size=window_size,
            dropout=dropout
        )

        # ---- MLP 子层（GELU）----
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
            x: (bs, T, C) — 输入序列
        Returns:
            out: (bs, T, C) — 输出序列
        """
        # LayerNorm → CT-MSA → 残差
        x = self.attn_block(x)

        # LayerNorm → MLP → 残差
        x = self.mlp_block(x)

        return x


class CausalWindowedMultiHeadSelfAttention(nn.Module):
    """
    完整的 CT-MSA 编码器（多层堆叠）。

    包含 3 个 Block，分块大小逐层扩大：
        Block 1: W=4  (局部块内模式，细粒度)
        Block 2: W=8  (中等块内范围)
        Block 3: W=12 (全局块，整合全序列)

    这种设计使得网络能够逐层聚合更远距离的时间信息。

    示例 (T=12):
        Block 1 (W=4): 3个块 [t0-t3] [t4-t7] [t8-t11]  ← 细粒度局部模式
        Block 2 (W=8): 2个块 [t0-t7] [t8-t11]           ← 中等范围
        Block 3 (W=12): 1个块 [t0-t11]                  ← 全局整合
    """

    def __init__(self, dim, window_sizes=[4, 8, 12], num_heads=8, mlp_ratio=4.0, dropout=0.1):
        super().__init__()

        assert len(window_sizes) == 3, "需要 3 个窗口大小"

        # 3 层 CT-MSA Block
        self.blocks = nn.ModuleList([
            CTMSABlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_sizes[i],
                mlp_ratio=mlp_ratio,
                dropout=dropout
            )
            for i in range(3)
        ])

    def forward(self, x):
        """
        Args:
            x: (bs, T, C) — 输入序列
        Returns:
            out: (bs, T, C) — 经过 3 层 CT-MSA 的输出
        """
        for block in self.blocks:
            x = block(x)

        return x


# ============================================================
# 测试 & 调试
# ============================================================
if __name__ == '__main__':

    print("=" * 60)
    print("测试 CausalWindowedAttention")
    print("=" * 60)

    # 单头注意力测试
    attn = CausalWindowedAttention(
        dim=128, num_heads=8, window_size=4, dropout=0.1)
    x = torch.randn(2, 12, 128)  # (bs=2, T=12, C=128)
    out = attn(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {out.shape}")

    print("\n" + "=" * 60)
    print("测试 CTMSABlock")
    print("=" * 60)

    # 单个 Block 测试
    block = CTMSABlock(dim=128, num_heads=8, window_size=4,
                       mlp_ratio=4.0, dropout=0.1)
    out = block(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {out.shape}")

    print("\n" + "=" * 60)
    print("测试 CausalWindowedMultiHeadSelfAttention (3层)")
    print("=" * 60)

    # 完整 3 层 CT-MSA 测试
    ct_msa = CausalWindowedMultiHeadSelfAttention(
        dim=128,
        window_sizes=[4, 8, 12],
        num_heads=8,
        mlp_ratio=4.0,
        dropout=0.1
    )
    out = ct_msa(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {out.shape}")

    # 参数量统计
    total_params = sum(p.numel() for p in ct_msa.parameters())
    print(f"\nCT-MSA 参数量: {total_params:,}")

    print("\n" + "=" * 60)
    print("测试分块掩码可视化")
    print("=" * 60)

    # 可视化分块掩码
    T = 12
    window_size = 4

    # 手动构建分块掩码
    mask = torch.zeros(T, T, dtype=torch.bool)
    num_chunks = (T + window_size - 1) // window_size
    for chunk_idx in range(num_chunks):
        start = chunk_idx * window_size
        end = min((chunk_idx + 1) * window_size, T)
        chunk_len = end - start
        chunk_mask = torch.tril(torch.ones(
            chunk_len, chunk_len, dtype=torch.bool), diagonal=0)
        mask[start:end, start:end] = chunk_mask

    print(f"\n序列长度 T={T}, 分块大小 W={window_size}")
    print(f"分块数量: {num_chunks}")
    print("\n分块因果掩码 (Chunked Causal Mask):")
    print(mask.int().numpy())
    print("\n(1=可见, 0=遮蔽)")
    print("\n分块示意:")
    print(
        f"块0: t0-t{window_size-1} | 块1: t{window_size}-t{2*window_size-1} | 块2: t{2*window_size}-t{T-1}")

    # 测试不同窗口大小
    print("\n" + "=" * 60)
    print("不同分块大小的对比 (T=12)")
    print("=" * 60)
    for w in [4, 8, 12]:
        num_c = (T + w - 1) // w
        print(f"\nW={w}: {num_c}个块")
        m = torch.zeros(T, T, dtype=torch.bool)
        for c in range(num_c):
            s = c * w
            e = min((c + 1) * w, T)
            cl = e - s
            cm = torch.tril(torch.ones(cl, cl, dtype=torch.bool), diagonal=0)
            m[s:e, s:e] = cm
        print(m.int().numpy())
