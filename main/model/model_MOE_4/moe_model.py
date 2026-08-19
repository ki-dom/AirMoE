"""
MOE4 空气质量预测模型 — 在 MOE3 基础上修改 SpatialExpert

与 MOE3 的结构差异:
    SpatialExpert 使用可学习静态站点隶属 P(N,K) (行 softmax),
    全站 self-attention 加距离 bias (1/dist_km), 再类间注意力与 P 回填。

输入: x (bs, T, N, D)
    - T: 时间步数
    - N: 站点数量
    - D: 污染物变量数 (=6, 6 种污染物)

整体流程:
    x (bs,T,N,D)
        → SharedEmbedding: Linear(D->D*C) -> (bs,T,N,D,C)
                           concat time(4)+pos(4) -> proj(hidden) -> + var_emb(D,hidden)
        → h0 (bs,T,N,D,hidden)
        ├─→ TemporalExpert ─→ (bs,T,N,D,hidden)   (token = 时间点)
        ├─→ SpatialExpert  ─→ (bs,T,N,D,hidden)   (软聚类, token = 站点)
        ├─→ FeatureExpert  ─→ (bs,T,N,D,hidden)   (token = 污染物 + 气象)
        │
        └─→ Router(h0) ─→ (bs,T,N,D,3) softmax
                          │ 逐位置加权聚合
        → (bs,T,N,D,hidden) → reshape (bs,T,N,D*hidden)
        → 每步独立 MLP × T: (D*hidden) -> 1
        → pred (bs,T,N,1)  = PM2.5 预测

损失: MSE (无分位数)。
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .ct_msa_attention import CausalWindowedMultiHeadSelfAttention
from .spatial_attention import MultiHeadAttention, FeedForward, SpatialTransformerBlock
from .res_block import ResBlock, conv_inm


# ============================================================
# 时间戳编码 (TimeStamp Embedding)
# ============================================================
class TimeStampEmbedding(nn.Module):
    """
    时间戳编码模块。

    对每个时间步，用当前时刻的 (day_of_year, hour) 做 sin/cos 编码，
    每个时间步输出 4 维时间向量。

    fc0_time 是历史输入窗口的最后一个时间点，token i 对应的时间为：
        fc0_time - (T-1-i) * freq
    """

    def __init__(self, freq=6):
        super().__init__()
        self.freq = freq

    def time_encoding(self, time_data, T):
        """
        对单个样本生成时间编码（历史窗口）。

        Args:
            time_data: str, 格式 'YYYYMMDDHH', 历史窗口最后一个时间点
            T: int, 历史窗口长度
        Returns:
            tembs: (T, 1, 4) torch.float32 张量
        """
        init_time_pd = pd.to_datetime(time_data, format='%Y%m%d%H')
        init_time_array = np.array([init_time_pd])

        tembs = []
        freq = self.freq
        for i in range(T):
            # token i 对应 fc0_time - (T-1-i) * freq (历史窗口，从早到晚)
            offset = -(T - 1 - i)
            hours = np.array([pd.Timedelta(hours=offset * freq)])
            times = init_time_array[:, None] + hours[None]

            times_with_hour = [pd.Period(t, 'H') for t in times.reshape(-1)]
            norm_time = [(p.day_of_year / 366, p.hour / 24) for p in times_with_hour]
            norm_time_numpy = np.array(norm_time)

            norm_time_sin = np.sin(norm_time_numpy)
            norm_time_cos = np.cos(norm_time_numpy)
            time_emb = np.concatenate((norm_time_sin, norm_time_cos), axis=-1)
            time_emb = time_emb.reshape(-1)[np.newaxis, ...]
            tembs.append(time_emb)

        tembs = np.stack(tembs, axis=0)  # (T, 1, 4)
        tembs = torch.from_numpy(tembs).to(torch.float32)
        return tembs

    def forward(self, fc0_time, T):
        """
        Args:
            fc0_time: list[str], 长度为 bs, 每个样本的历史窗口最后一个时间点
            T: int, 历史窗口长度
        Returns:
            time_data: (T, bs, 4) torch.float32 张量
        """
        time_data = []
        for itime in fc0_time:
            single_time_data = self.time_encoding(itime, T)  # (T, 1, 4)
            time_data.append(single_time_data)
        time_data = torch.concat(time_data, dim=1)  # (T, bs, 4)
        return time_data


# ============================================================
# 共享嵌入 (Shared Embedding)
# ============================================================
class SharedEmbedding(nn.Module):
    """
    统一嵌入模块：将原始污染物输入映射为 (bs, T, N, D, hidden) 特征。

    流程:
        x (bs,T,N,D)
            → Linear(D -> D*C) → reshape (bs,T,N,D,C)
            → concat time_emb(4) + pos_emb(4) → (bs,T,N,D,C+8)
            → Linear(C+8 -> hidden) + GELU → (bs,T,N,D,hidden)
            → + var_emb(D,hidden)  [可学习, 区分污染物]
    """

    def __init__(self, D, N, hidden_size, embed_channels=32, freq=6,
                 lat_range=None, lon_range=None, station_lat_lons=None):
        super().__init__()

        self.D = D
        self.N = N
        self.hidden_size = hidden_size
        self.C = embed_channels

        # ---- 1. 输入 MLP: (bs,T,N,D) -> (bs,T,N,D*C) ----
        self.input_mlp = nn.Sequential(
            nn.Linear(D, D * embed_channels),
            nn.GELU(),
        )

        # ---- 2. 时间编码器 ----
        self.time_embedding = TimeStampEmbedding(freq=freq)

        # ---- 3. 空间位置编码 (预计算 (N, 4)) ----
        self.register_buffer(
            'station_pos_emb',
            self._get_station_positional_embedding(station_lat_lons, lat_range, lon_range),
            persistent=False,
        )

        # ---- 4. 投影到 hidden: (C + time(4) + pos(4)) -> hidden ----
        self.proj = nn.Sequential(
            nn.Linear(embed_channels + 8, hidden_size),
            nn.GELU(),
        )

        # ---- 5. 可学习污染物嵌入 (D, hidden), FeatureExpert 交叉注意力共享 ----
        self.var_emb = nn.Parameter(torch.randn(D, hidden_size) * 0.02)

    @staticmethod
    def position_encoding(lat, lon, lat_range, lon_range):
        """对单个站点生成 4 维位置编码。"""
        def calculate_relative_position(val, val_range, interval=0.001):
            diff = val - min(val_range)
            index = int(diff / interval)
            range_length = int((max(val_range) - min(val_range)) / interval)
            relative_position = index / range_length
            return relative_position

        lat_rel = calculate_relative_position(lat, lat_range)
        lon_rel = calculate_relative_position(lon, lon_range)
        pos = np.array([lat_rel, lon_rel])
        pos_sin = np.sin(pos)
        pos_cos = np.cos(pos)
        return np.concatenate((pos_sin, pos_cos), axis=-1)

    def _get_station_positional_embedding(self, station_lat_lons, lat_range, lon_range):
        """预计算所有站点的位置编码 (N, 4)。"""
        lat_lon_list = []
        for lon, lat in station_lat_lons:
            lat_lon_list.append(self.position_encoding(lat, lon, lat_range, lon_range))
        lat_lon_numpy = np.array(lat_lon_list)
        return torch.tensor(lat_lon_numpy, dtype=torch.float32)

    def forward(self, x, fc0_time):
        """
        Args:
            x: (bs, T, N, D)
            fc0_time: list[str], 长度为 bs
        Returns:
            h0: (bs, T, N, D, hidden)
            var_emb: (D, hidden) 可学习污染物嵌入
        """
        bs, T, N, D = x.shape

        # ---- 1. 输入 MLP -> (bs,T,N,D,C) ----
        h = self.input_mlp(x)  # (bs,T,N,D*C)
        h = rearrange(h, 'b t n (d c) -> b t n d c', d=D, c=self.C)  # (bs,T,N,D,C)

        # ---- 2. 时间编码 (bs,T,1,1,4) ----
        time_emb = self.time_embedding(fc0_time, T)        # (T, bs, 4)
        time_emb = time_emb.permute(1, 0, 2).to(h)         # (bs, T, 4)
        time_emb = time_emb[:, :, None, None, :].expand(bs, T, N, D, 4)

        # ---- 3. 位置编码 (bs,1,N,1,4) ----
        pos_emb = self.station_pos_emb.to(h)               # (N, 4)
        pos_emb = pos_emb[None, None, :, None, :].expand(bs, T, N, D, 4)

        # ---- 4. 拼接 + 投影 ----
        h = torch.cat([h, time_emb, pos_emb], dim=-1)      # (bs,T,N,D,C+8)
        h = self.proj(h)                                   # (bs,T,N,D,hidden)

        # ---- 5. 加污染物嵌入 ----
        h = h + self.var_emb[None, None, None, :, :]       # (bs,T,N,D,hidden)

        return h, self.var_emb


# ============================================================
# Expert 1: 时间专家 (Temporal Expert)
# ============================================================
class TemporalExpert(nn.Module):
    """
    沿时间维度 T 建模，token = 时间点，作用在 hidden 特征上。

    流程:
        h0 (bs,T,N,D,hidden) → rearrange (bs*N*D, T, hidden)
            → CT-MSA (3 层因果窗口注意力) → Linear(hidden,hidden)
            → rearrange (bs,T,N,D,hidden)
    """

    def __init__(self, hidden_size, window_sizes=[4, 8, 12], num_heads=8, dropout=0.1):
        super().__init__()
        self.ct_msa = CausalWindowedMultiHeadSelfAttention(
            dim=hidden_size,
            window_sizes=window_sizes,
            num_heads=num_heads,
            mlp_ratio=2.0,
            dropout=dropout,
        )
        self.out_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, h0):
        """
        Args:
            h0: (bs, T, N, D, hidden)
        Returns:
            out: (bs, T, N, D, hidden)
        """
        bs, T, N, D, H = h0.shape
        h = rearrange(h0, 'b t n d h -> (b n d) t h')  # (bs*N*D, T, hidden)
        h = self.ct_msa(h)                              # (bs*N*D, T, hidden)
        h = self.out_proj(h)
        out = rearrange(h, '(b n d) t h -> b t n d h', b=bs, n=N, d=D)
        return out


# ============================================================
def _haversine_km_matrix(station_lat_lons):
    """站点间 haversine 距离矩阵 (N, N), km。"""
    n = len(station_lat_lons)
    lats = np.array([lat for _, lat in station_lat_lons], dtype=np.float64)
    lons = np.array([lon for lon, _ in station_lat_lons], dtype=np.float64)
    r = 6371.0
    lat_r = np.radians(lats)
    lon_r = np.radians(lons)
    dlat = lat_r[:, None] - lat_r[None, :]
    dlon = lon_r[:, None] - lon_r[None, :]
    a = (np.sin(dlat / 2) ** 2
         + np.cos(lat_r[:, None]) * np.cos(lat_r[None, :]) * np.sin(dlon / 2) ** 2)
    dist = 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return dist.astype(np.float32)


def _build_dist_attn_bias(dist_km, eps=1.0):
    """Bias[i,j] = 1/(dist+eps), 对角为 0。返回 (1, 1, N, N)。"""
    bias = 1.0 / (dist_km + eps)
    np.fill_diagonal(bias, 0.0)
    return torch.from_numpy(bias).unsqueeze(0).unsqueeze(0)


# Expert 2: 空间专家 (Spatial Expert) — 静态软聚类 + 距离 bias
# ============================================================
class SpatialExpert(nn.Module):
    """
    沿站点维度 N 建模，token = 站点。MOE4 版:

    流程 (B = bs*T*D):
        h0 (bs,T,N,D,hidden) → rearrange (B, N, hidden)
        1. 静态软聚类: P = softmax(cluster_logits)  → (N, Kc), 每行和为 1
        2. 全站自注意力 + 距离 bias 1/dist → x_attn (B, N, hidden)
        3. cluster_feat = P^T @ x_attn → (B, Kc, hidden)
        4. 类间注意力: SpatialTransformerBlock → (B, Kc, hidden)
        5. 回填: ctx = P @ cluster_feat, concat[x_attn, ctx] → MLP → (B, N, hidden)
        → rearrange (bs,T,N,D,hidden)
    """

    def __init__(self, hidden_size, num_stations, num_clusters,
                 station_lat_lons, n_head=4, dropout=0.1, dist_eps=1.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_stations = num_stations
        self.num_clusters = num_clusters

        self.cluster_logits = nn.Parameter(torch.zeros(num_stations, num_clusters))

        dist_km = _haversine_km_matrix(station_lat_lons)
        self.register_buffer('dist_attn_bias', _build_dist_attn_bias(dist_km, eps=dist_eps))

        self.intra_attn = MultiHeadAttention(hidden_size, n_head, dropout)
        self.intra_norm = nn.LayerNorm(hidden_size)

        self.inter_block = SpatialTransformerBlock(
            dim=hidden_size, num_heads=n_head, mlp_ratio=2.0, dropout=dropout
        )

        self.merge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, h0):
        """
        Args:
            h0: (bs, T, N, D, hidden)
        Returns:
            out: (bs, T, N, D, hidden)
        """
        bs, T, N, D, H = h0.shape
        x = rearrange(h0, 'b t n d h -> (b t d) n h')
        B = x.shape[0]

        P = F.softmax(self.cluster_logits, dim=-1)

        attn_bias = self.dist_attn_bias.expand(B, -1, -1, -1)
        attn_out = self.intra_attn(self.intra_norm(x), attn_bias=attn_bias)
        x_attn = x + attn_out

        cluster_feat = torch.einsum('nk,bnh->bkh', P, x_attn)
        cluster_feat = self.inter_block(cluster_feat)

        ctx = torch.einsum('nk,bkh->bnh', P, cluster_feat)
        merged = self.merge_mlp(torch.cat([x_attn, ctx], dim=-1))

        out = rearrange(merged, '(b t d) n h -> b t n d h', b=bs, t=T, d=D)
        return out


# ============================================================
# Expert 3: 特征专家 (Feature Expert)
# ============================================================
class FeatureExpert(nn.Module):
    """
    沿变量维度 D 建模，token = 污染物 + 气象。

    流程:
        met (bs,C,H,W) → 视觉编码 → (bs,K,hidden) → connector → (bs,1,1,K,hidden)
        h0 (bs,T,N,D,hidden) 与广播的气象 token 拼接 → (bs,T,N,D+K,hidden)
            → rearrange (bs*T*N, D+K, hidden)
            → 3 层 SpatialTransformerBlock 自注意力
            → cross-attn: Q=var_emb(D,hidden), KV=SA输出 → (bs*T*N, D, hidden)
            → rearrange (bs,T,N,D,hidden)
    """

    def __init__(self, D, hidden_size, met_in_channels=152, met_H=26, met_W=31,
                 n_head=8, num_sa_layers=3, dropout=0.1):
        super().__init__()
        self.D = D
        self.hidden_size = hidden_size

        # ---- 气象视觉编码器 (ResNet 风格) ----
        self.vision_encoder = nn.Sequential(
        # stage 1: met_in_channels → 320, 26×31 → 13×16
        ResBlock(met_in_channels, 32, conv_norm=conv_inm, stride=2, padding=1),
        ResBlock(32, 32, conv_norm=conv_inm, stride=1, padding=1),
        # stage 2: 320 → 480, 13×16 → 7×8
        ResBlock(32, 64, conv_norm=conv_inm, stride=2, padding=1),
        ResBlock(64, 64, conv_norm=conv_inm, stride=1, padding=1),
        # stage 3: 480 → 640, 7×8 → 4×4
        ResBlock(64, 128, conv_norm=conv_inm, stride=2, padding=1),
        ResBlock(128, 128, conv_norm=conv_inm, stride=1, padding=1),
        # 640 → hidden_size, 空间尺寸不变
        nn.Conv2d(128, hidden_size, kernel_size=1),
        )

        # ---- 气象投影层 ----
        self.met_connector = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
        )

        # ---- 自注意力层 ----
        self.sa_blocks = nn.ModuleList([
            SpatialTransformerBlock(
                dim=hidden_size, num_heads=n_head, mlp_ratio=2.0, dropout=dropout
            )
            for _ in range(num_sa_layers)
        ])

        # ---- 末尾交叉注意力 ----
        self.cross_attn = MultiHeadAttention(hidden_size, n_head, dropout)
        self.ffn = FeedForward(hidden_size, hidden_size * 2, dropout)
        self.norm_ca_q = nn.LayerNorm(hidden_size)
        self.norm_ca_kv = nn.LayerNorm(hidden_size)
        self.norm_ffn = nn.LayerNorm(hidden_size)
        self.dropout_ca = nn.Dropout(dropout)

    def forward(self, h0, met, var_emb):
        """
        Args:
            h0: (bs, T, N, D, hidden)
            met: (bs, C, H, W) — 历史气象 (T*12 + 8 通道)
            var_emb: (D, hidden) — 共享污染物嵌入, 作为 cross-attn query
        Returns:
            out: (bs, T, N, D, hidden)
        """
        bs, T, N, D, Hd = h0.shape

        # ---- 1. 气象视觉编码 → (bs, K, hidden) ----
        met_emb = self.vision_encoder(met)                       # (bs, hidden, h', w')
        met_emb = rearrange(met_emb, 'bs c h w -> bs (h w) c')   # (bs, K, hidden)
        met_emb = self.met_connector(met_emb)                    # (bs, K, hidden)
        K = met_emb.shape[1]

        # ---- 2. 广播气象 token 并与 h0 沿 token 维拼接 ----
        met_b = met_emb[:, None, None, :, :].expand(bs, T, N, K, Hd)  # (bs,T,N,K,hidden)
        tokens = torch.cat([h0, met_b], dim=3)                        # (bs,T,N,D+K,hidden)
        tokens = rearrange(tokens, 'b t n s h -> (b t n) s h')        # (bs*T*N, D+K, hidden)

        # ---- 3. 自注意力 ----
        for block in self.sa_blocks:
            tokens = block(tokens)                                    # (bs*T*N, D+K, hidden)

        # ---- 4. 交叉注意力: Q = var_emb ----
        q = var_emb[None, :, :].expand(tokens.shape[0], -1, -1)       # (bs*T*N, D, hidden)
        ca_out = self.cross_attn(
            self.norm_ca_q(q),
            self.norm_ca_kv(tokens),
            self.norm_ca_kv(tokens),
        )                                                             # (bs*T*N, D, hidden)
        feat = self.dropout_ca(ca_out) + q                            # 残差 (基于 query)

        # ---- 5. FFN ----
        ffn_out = self.ffn(self.norm_ffn(feat))
        feat = self.dropout_ca(ffn_out) + feat                        # (bs*T*N, D, hidden)

        out = rearrange(feat, '(b t n) d h -> b t n d h', b=bs, t=T, n=N)
        return out


# ============================================================
# Router (门控网络)
# ============================================================
class Router(nn.Module):
    """
    逐位置门控网络。对 h0 (bs,T,N,D,hidden) 的每个位置计算 3 个专家的权重。
    """

    def __init__(self, hidden_size, num_experts=3):
        super().__init__()
        self.linear = nn.Linear(hidden_size, num_experts)

    def forward(self, h0):
        """
        Args:
            h0: (bs, T, N, D, hidden)
        Returns:
            weights: (bs, T, N, D, num_experts) softmax 权重
        """
        logits = self.linear(h0)                 # (bs,T,N,D,3)
        weights = F.softmax(logits, dim=-1)      # (bs,T,N,D,3)
        return weights


# ============================================================
# MOE 主模型
# ============================================================
class MOEModel(nn.Module):
    """
    PM2.5 单变量 MoE 预测主模型。

    forward:
        x (bs,T,N,D), fc0_time, met (bs,C,H,W)
            → SharedEmbedding → h0 (bs,T,N,D,hidden), var_emb (D,hidden)
            → 3 专家各输出 (bs,T,N,D,hidden)
            → Router(h0) → (bs,T,N,D,3) 加权聚合 → (bs,T,N,D,hidden)
            → reshape (bs,T,N,D*hidden) → 每步独立 MLP → pred (bs,T,N,1)
    """

    def __init__(self, cfg):
        super().__init__()

        self.device = cfg.device

        D = getattr(cfg, 'moe_input_dim', 6)
        N = getattr(cfg, 'moe_num_stations', 19)
        T = getattr(cfg, 'moe_time_steps', 12)
        hidden_size = getattr(cfg, 'moe_hidden_size', 128)
        dropout = getattr(cfg, 'dropout', 0.1)
        num_experts = getattr(cfg, 'moe_num_experts', 3)
        freq = getattr(cfg, 'moe_freq', 6)
        embed_channels = getattr(cfg, 'moe_embed_channels', 32)

        self.D = D
        self.N = N
        self.T = T
        self.hidden_size = hidden_size

        # ---- 共享嵌入 ----
        self.embedding = SharedEmbedding(
            D=D,
            N=N,
            hidden_size=hidden_size,
            embed_channels=embed_channels,
            freq=freq,
            lat_range=self._get_range(cfg, 'lat'),
            lon_range=self._get_range(cfg, 'lon'),
            station_lat_lons=self._get_station_lat_lons(cfg),
        )

        # ---- 三个专家 ----
        self.expert_temporal = TemporalExpert(
            hidden_size=hidden_size,
            window_sizes=getattr(cfg, 'moe_temporal_windows', [4, 8, 12]),
            num_heads=getattr(cfg, 'moe_temporal_heads', 8),
            dropout=dropout,
        )

        self.expert_spatial = SpatialExpert(
            hidden_size=hidden_size,
            num_stations=N,
            num_clusters=getattr(cfg, 'moe_num_clusters', 4),
            station_lat_lons=self._get_station_lat_lons(cfg),
            n_head=getattr(cfg, 'moe_spatial_heads', 4),
            dropout=dropout,
            dist_eps=getattr(cfg, 'moe_dist_bias_eps', 1.0),
        )

        self.expert_feature = FeatureExpert(
            D=D,
            hidden_size=hidden_size,
            met_in_channels=getattr(cfg, 'moe_met_channels', 152),
            met_H=getattr(cfg, 'moe_met_H', 26),
            met_W=getattr(cfg, 'moe_met_W', 31),
            n_head=getattr(cfg, 'moe_feature_heads', 8),
            num_sa_layers=getattr(cfg, 'moe_feature_layers', 3),
            dropout=dropout,
        )

        self.experts = nn.ModuleList([
            self.expert_temporal,
            self.expert_spatial,
            self.expert_feature,
        ])

        # ---- Router ----
        self.router = Router(hidden_size, num_experts=num_experts)

        # ---- 每步独立预测头: T 个 MLP, (D*hidden) -> 1 ----
        self.step_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(D * hidden_size, hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, 1),
            )
            for _ in range(T)
        ])

    def _get_range(self, cfg, coord):
        """从 cfg 中获取纬度或经度范围。"""
        inner = cfg.data_cfg.region_dict['inner']
        if coord == 'lat':
            return inner['lat0p1']
        else:
            return inner['lon0p1']

    def _get_station_lat_lons(self, cfg):
        """从 cfg 中获取站点经纬度列表 [(lon, lat), ...]。"""
        lon_lat_info = cfg.data_cfg.lon_lat_info
        grid_ls = cfg.data_cfg.grid_ls
        return [lon_lat_info[s] for s in grid_ls if s in lon_lat_info]

    def forward(self, x, fc0_time=None, met=None):
        """
        Args:
            x: (bs, T, N, D)
            fc0_time: list[str], 长度为 bs
            met: (bs, C, H, W) — 历史气象 (T*12 + 8 通道)
        Returns:
            pred: (bs, T, N, 1) — PM2.5 预测
            router_weights: (bs, T, N, D, 3) — 门控权重
        """
        x = x.to(self.device)
        met = met.to(self.device)

        # ---- 1. 共享嵌入 ----
        h0, var_emb = self.embedding(x, fc0_time)   # (bs,T,N,D,hidden), (D,hidden)
        bs, T, N, D, H = h0.shape

        # ---- 2. 三个专家 ----
        e1 = self.expert_temporal(h0)               # (bs,T,N,D,hidden)
        e2 = self.expert_spatial(h0)                # (bs,T,N,D,hidden)
        e3 = self.expert_feature(h0, met, var_emb)  # (bs,T,N,D,hidden)

        # ---- 3. Router 加权聚合 ----
        weights = self.router(h0)                   # (bs,T,N,D,3)
        expert_stack = torch.stack([e1, e2, e3], dim=-1)         # (bs,T,N,D,hidden,3)
        aggregated = (expert_stack * weights.unsqueeze(-2)).sum(dim=-1)  # (bs,T,N,D,hidden)

        # ---- 4. reshape + 每步独立 MLP ----
        agg = rearrange(aggregated, 'b t n d h -> b t n (d h)')  # (bs,T,N,D*hidden)
        step_outs = []
        for t in range(T):
            o = self.step_heads[t](agg[:, t])       # (bs, N, 1)
            step_outs.append(o)
        pred = torch.stack(step_outs, dim=1)        # (bs, T, N, 1)

        return pred, weights

    def forward_res_dict(self, res_dict):
        """
        从 data_io_moe2 返回的 res_dict 中提取字段并前向传播。

        Args:
            res_dict: dict, 包含 'x', 'fc0_time', 'met'
        Returns:
            pred: (bs, T, N, 1)
            router_weights: (bs, T, N, D, 3)
        """
        x = res_dict['x']
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)

        fc0_time = res_dict.get('fc0_time', None)
        if isinstance(fc0_time, str):
            fc0_time = [fc0_time]

        met = res_dict['met']
        if isinstance(met, np.ndarray):
            met = torch.from_numpy(met)

        return self.forward(x, fc0_time=fc0_time, met=met)


# ============================================================
# 模型构建入口 (项目统一接口)
# ============================================================
def build_model(cfg):
    """
    构建 MOE4 模型（项目统一入口函数）。

    在配置文件中设置:
        cfg.model_type = 'model_MOE_4'
        cfg.model_name = 'moe_model'
    """
    model = MOEModel(cfg)
    return model


# ============================================================
# 测试 & 调试
# ============================================================
if __name__ == '__main__':

    class MockCfg:
        device = 'cpu'
        moe_input_dim = 6
        moe_num_stations = 19
        moe_time_steps = 12
        moe_hidden_size = 64
        moe_embed_channels = 32
        dropout = 0.1
        moe_num_experts = 3
        moe_temporal_windows = [4, 8, 12]
        moe_temporal_heads = 8
        moe_spatial_heads = 4
        moe_feature_heads = 8
        moe_feature_layers = 3
        moe_num_clusters = 4
        moe_met_channels = 12 * 12 + 8   # = 152
        moe_met_H = 26
        moe_met_W = 31
        moe_freq = 6

        class DataCfg:
            region_dict = {'inner': {'lat0p1': [30.0, 32.0], 'lon0p1': [120.0, 123.0]}}
            lon_lat_info = {f's{i}': (121.0 + i * 0.1, 31.0 + i * 0.05) for i in range(19)}
            grid_ls = [f's{i}' for i in range(19)]
        data_cfg = DataCfg()

    cfg = MockCfg()
    model = build_model(cfg)

    bs, T, N, D = 2, 12, 19, 6
    x = torch.randn(bs, T, N, D)
    fc0_time = ['2019010100', '2019010200']
    met = torch.randn(bs, cfg.moe_met_channels, 26, 31)

    pred, weights = model(x, fc0_time=fc0_time, met=met)

    print(f"输入 x:        {tuple(x.shape)}")            # (2,12,19,6)
    print(f"met:           {tuple(met.shape)}")          # (2,152,26,31)
    print(f"预测 pred:     {tuple(pred.shape)}")          # (2,12,19,1)
    print(f"router 权重:   {tuple(weights.shape)}")       # (2,12,19,6,3)
    assert pred.shape == (bs, T, N, 1), "pred 形状应为 (bs,T,N,1)"
    assert torch.allclose(weights.sum(-1), torch.ones_like(weights.sum(-1)), atol=1e-5)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n模型参数量: {total_params:,}")
    print("烟雾测试通过。")
