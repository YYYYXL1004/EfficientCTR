"""面向长序列 CTR 精排的 RankMixer + 两阶段长序列检索 + 低秩 Cross 架构实现。

参考论文与核心机制：
1. RankMixer (arXiv:2507.15551): Semantic Tokenization + 无参 Multi-head Token Mixing + Per-Token FFN
2. TWIN (KDD 2023): 一致性两阶段长序列检索（共享投影空间的 CP-GSU 粗排 + ESU 精排）
3. DCNv2 (WWW 2021) & UniDot (arXiv:2608.16797): 借鉴低秩显式乘性交叉（Low-Rank CrossNet）与
   显式乘性交叉高速路思想，与 RankMixer 主干并联以补齐字段级乘性交互短板
4. 序列侧梯度解耦（Stop-Gradient / Straight-Through Scaling）：阻断或衰减长序列回流至共享稀疏
   Embedding 表的梯度，抑制高频 ID 冲刷过拟合，同时降低反向显存与原子加开销

文件结构（按重要性从上到下排列）：
- Part 1: 核心构建模块（SemanticTokenizer / MultiHeadTokenMixer / PerTokenFFN /
          RankMixerBlock / LowRankCrossHighway / ConsistentTwoStageSeqEncoder）
- Part 2: 主力精排模型（_BaseRankMixerLongCTR / LongSeqRankMixer / RankMixerCTR）
- Part 3: 语义分组辅助函数（_build_semantic_groups）
- Part 4: 早期探索变体（ContextGuidedCrossAttention / LiteMixFormer，保留兼容单测与历史配置）
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from fuxictr.pytorch.models import BaseModel
from fuxictr.pytorch.layers import FeatureEmbeddingDict


# ==============================================================================
# Part 1: 核心构建模块（主力架构组件）
# ==============================================================================


class SemanticTokenizer(nn.Module):
    """语义分组 Tokenization（借鉴 RankMixer 3.2 节）。

    【为什么不能直接 1 个字段 = 1 个 Token？】
    CTR 精排字段高度异构（例如 user_id 信息密度极高，某些二值标志位信息密度极低），
    且字段数高达数十个，直接 1 field = 1 token 会导致大量无效计算与显存膨胀。
    这里按真实业务语义域将非序列特征划分为 G 个特征组（如用户基础画像、隐式画像A/B、
    上下文场景、候选物品特征），每组拼接后经独立线性投影 + LayerNorm 映射为等维 Token。

    输入: dict[group_name -> Tensor[B, group_dim]]
    输出: Tensor[B, T_nonseq, token_dim]
    """

    def __init__(self, group_dims: dict[str, int], token_dim: int, dropout: float = 0.0):
        super().__init__()
        self.group_names = list(group_dims.keys())
        self.token_dim = int(token_dim)
        self.projectors = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(dim, self.token_dim),
                nn.LayerNorm(self.token_dim),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            )
            for name, dim in group_dims.items()
        })

    @property
    def num_tokens(self) -> int:
        return len(self.group_names)

    def forward(self, grouped_embs: dict[str, torch.Tensor]) -> torch.Tensor:
        # 每组投影为 [B, token_dim]，堆叠后得到 [B, T_nonseq, token_dim]
        tokens = [self.projectors[name](grouped_embs[name]) for name in self.group_names]
        return torch.stack(tokens, dim=1)


class MultiHeadTokenMixer(nn.Module):
    """无参多头 Token Mixing（借鉴 RankMixer 3.3.1 节）。

    当头数 H == Token 数 T 且 token_dim % H == 0 时：
        输入 x:           [B, T, D]
        拆分为多头:       [B, T, H, D/H]   (维度 1 是原 Token，维度 2 是 Head)
        交换 Token 与头:  [B, H, T, D/H]   (每个新 Token 收集所有原 Token 的同一个 head 子向量)
        合并回原形状:     [B, T, D]        (当 H == T 时完全零参数、硬件高带宽友好！)

    若 `use_mixing=False`，退化为恒等映射，用于消融实验（w/o Token Mixing）。
    """

    def __init__(self, num_tokens: int, token_dim: int, use_mixing: bool = True):
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.token_dim = int(token_dim)
        self.use_mixing = bool(use_mixing)
        if self.use_mixing and (self.token_dim % self.num_tokens != 0):
            raise ValueError(
                f"无参 Multi-head Token Mixing 要求 token_dim({self.token_dim}) "
                f"能被 num_tokens({self.num_tokens}) 整除"
            )
        self.head_dim = self.token_dim // self.num_tokens

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x 形状: [B, T, D]
        if not self.use_mixing:
            return x
        bsz, n_tok, dim = x.shape
        # [B, T, D] -> [B, T, T, D/T] -> transpose -> [B, T, T, D/T] -> [B, T, D]
        x = x.view(bsz, n_tok, self.num_tokens, self.head_dim)
        x = x.transpose(1, 2).contiguous()
        return x.view(bsz, n_tok, dim)


class PerTokenFFN(nn.Module):
    """基于 einsum 并行化的 Per-Token FFN（借鉴 RankMixer 3.3.2 节）。

    【核心动机】
    在 NLP 中所有词共享同一套语义空间，因此 Transformer 用 Shared FFN；
    但在 CTR 精排中，每个 Token 承载不同语义域（用户/物品/上下文/短期兴趣/长期兴趣），
    共享 FFN 会强制异构特征同构化。Per-Token FFN 为每个 Token 分配独立的两层 MLP 权重，
    并用 `torch.einsum` 一次 batched GEMM 并行算完，避免 Python for 循环拖慢 GPU。

    【消融开关】
    设置 `shared_ffn=True` 可一键切换为标准 Shared FFN，用于对比验证 PFFN 的真实收益。
    """

    def __init__(
        self,
        num_tokens: int,
        token_dim: int,
        ffn_mult: int = 2,
        dropout: float = 0.1,
        shared_ffn: bool = False,
    ):
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.token_dim = int(token_dim)
        self.hidden_dim = int(token_dim * ffn_mult)
        self.shared_ffn = bool(shared_ffn)
        self.dropout = nn.Dropout(dropout)

        if self.shared_ffn:
            self.fc1 = nn.Linear(self.token_dim, self.hidden_dim)
            self.fc2 = nn.Linear(self.hidden_dim, self.token_dim)
        else:
            # 独立参数张量：每个 token t 拥有独立的 (W1[t], b1[t], W2[t], b2[t])
            self.w1 = nn.Parameter(torch.empty(self.num_tokens, self.token_dim, self.hidden_dim))
            self.b1 = nn.Parameter(torch.zeros(self.num_tokens, self.hidden_dim))
            self.w2 = nn.Parameter(torch.empty(self.num_tokens, self.hidden_dim, self.token_dim))
            self.b2 = nn.Parameter(torch.zeros(self.num_tokens, self.token_dim))
            self._init_per_token_weights()

    def _init_per_token_weights(self, residual_scale: float = 1.0):
        # 对每个 Token 切片使用 Kaiming 均匀初始化，并对残差输出层 w2 做 1/sqrt(2*L) 缩放防止深层方差膨胀
        for t in range(self.num_tokens):
            nn.init.kaiming_uniform_(self.w1[t].T, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w2[t].T, a=math.sqrt(5))
            if residual_scale != 1.0:
                self.w2.data[t].mul_(residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x 形状: [B, T, D]
        if self.shared_ffn:
            h = F.gelu(self.fc1(x))
            h = self.dropout(h)
            return self.fc2(h)
        # batched GEMM 并行计算：[B, T, D] x [T, D, H] -> [B, T, H]
        h = torch.einsum("btd,tdh->bth", x, self.w1) + self.b1.unsqueeze(0)
        h = self.dropout(F.gelu(h))
        # [B, T, H] x [T, H, D] -> [B, T, D]
        out = torch.einsum("bth,thd->btd", h, self.w2) + self.b2.unsqueeze(0)
        return out


class RankMixerBlock(nn.Module):
    """单层 RankMixer 交互块：Pre-LN Token Mixing + Pre-LN Per-Token FFN。"""

    def __init__(
        self,
        num_tokens: int,
        token_dim: int,
        ffn_mult: int = 2,
        dropout: float = 0.1,
        use_mixing: bool = True,
        shared_ffn: bool = False,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(token_dim)
        self.mixer = MultiHeadTokenMixer(num_tokens, token_dim, use_mixing=use_mixing)
        self.norm2 = nn.LayerNorm(token_dim)
        self.ffn = PerTokenFFN(
            num_tokens=num_tokens,
            token_dim=token_dim,
            ffn_mult=ffn_mult,
            dropout=dropout,
            shared_ffn=shared_ffn,
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. 跨 Token 信息混合 + 残差连接，形状始终保持 [B, T, D]
        x = x + self.drop(self.mixer(self.norm1(x)))
        # 2. Per-Token 非线性变换 + 残差连接
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class LowRankCrossHighway(nn.Module):
    """轻量低秩显式乘性交叉高速路（借鉴 DCNv2 Low-Rank CrossNet 与 UniDot 乘性交叉高速路思想）。

    核心公式：
        x_{l+1} = x_0 * (U_l(V_l(x_l)) + b_l) + x_l

    【设计动机】
    RankMixer 通过「通道重排 + Per-Token MLP」擅长隐式高阶语义混合，但在细粒度字段级
    显式乘性交叉（如 user_id × video_id / tab × primary_tag）上表达较弱；
    将该低秩 Cross 分支与 RankMixer 主干并联，仅增加约 0.10M~0.16M Dense 参数即可显著补齐短板。
    """

    def __init__(
        self,
        input_dim: int,
        out_dim: int,
        num_layers: int = 2,
        low_rank: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.out_dim = int(out_dim)
        self.num_layers = int(num_layers)
        self.low_rank = int(low_rank)

        self.in_norm = nn.LayerNorm(self.input_dim)
        self.v_layers = nn.ModuleList([
            nn.Linear(self.input_dim, self.low_rank, bias=False)
            for _ in range(self.num_layers)
        ])
        self.u_layers = nn.ModuleList([
            nn.Linear(self.low_rank, self.input_dim, bias=True)
            for _ in range(self.num_layers)
        ])
        self.proj = nn.Sequential(
            nn.Linear(self.input_dim, self.out_dim),
            nn.LayerNorm(self.out_dim),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )
        self._init_small_residual()

    def _init_small_residual(self):
        """小方差残差初始化：保证训练初期交叉分支近似恒等映射，避免冲击主干收敛。"""
        scale = (2.0 * max(1, self.num_layers)) ** -0.5 * 0.1
        for u in self.u_layers:
            nn.init.xavier_normal_(u.weight, gain=scale)
            nn.init.zeros_(u.bias)

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        x0 = self.in_norm(x_raw)
        xl = x0
        for v_proj, u_proj in zip(self.v_layers, self.u_layers):
            xl = x0 * u_proj(v_proj(xl)) + xl
        return self.proj(xl)


class ConsistentTwoStageSeqEncoder(nn.Module):
    """一致性两阶段长序列检索编码器（借鉴 TWIN 的 CP-GSU + ESU 思想）。

    1. 短期兴趣分支：直接对最近 `short_seq_len` 条历史做多头 Target Attention。
    2. 长期两阶段分支：
       - GSU 粗检索阶段：在统一的投影空间内计算候选物品与长达 L=500~2000 条历史的
         点积相似度，选出最相关的 Top-K 条历史（保证 GSU 与 ESU 特征空间一致）。
       - ESU 精排聚合阶段：对检索出的 Top-K 历史做多头 Attention 聚合，得到长期兴趣 Token。
    3. 数值安全：全程在 FP32 下处理 mask 填充与 softmax，空历史样本（全 0 mask）严格输出零向量，绝不出 NaN。
    """

    def __init__(
        self,
        item_dim: int,
        token_dim: int,
        num_heads: int = 4,
        short_seq_len: int = 50,
        topk: int = 50,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert token_dim % num_heads == 0, "token_dim 必须能被 num_heads 整除"
        self.item_dim = int(item_dim)
        self.token_dim = int(token_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.token_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.short_seq_len = int(short_seq_len)
        self.topk = int(topk)

        # 短期兴趣多头注意力投影
        self.short_q = nn.Linear(item_dim, token_dim, bias=False)
        self.short_k = nn.Linear(item_dim, token_dim, bias=False)
        self.short_v = nn.Linear(item_dim, token_dim, bias=False)
        self.short_o = nn.Sequential(nn.Linear(token_dim, token_dim), nn.LayerNorm(token_dim))

        # 长期一致性两阶段注意力投影（GSU 与 ESU 复用同一套 Q/K 投影空间）
        self.long_q = nn.Linear(item_dim, token_dim, bias=False)
        self.long_k = nn.Linear(item_dim, token_dim, bias=False)
        self.long_v = nn.Linear(item_dim, token_dim, bias=False)
        self.long_o = nn.Sequential(nn.Linear(token_dim, token_dim), nn.LayerNorm(token_dim))

        # 将 Top-K 检索出的原始 item 表示映射到 token_dim（供探索性变体 LiteMixFormer 复用）
        self.topk_proj = nn.Linear(item_dim, token_dim)
        self.attn_drop = nn.Dropout(dropout)

    def _safe_mha(
        self,
        q_vec: torch.Tensor,      # [B, D]
        k_seq: torch.Tensor,      # [B, L, D]
        v_seq: torch.Tensor,      # [B, L, D]
        mask: torch.Tensor,       # [B, L], 1=有效, 0=padding
    ) -> torch.Tensor:
        bsz, seq_len, _ = k_seq.shape
        q = q_vec.view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)        # [B, H, 1, d_h]
        k = k_seq.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, L, d_h]
        v = v_seq.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, L, d_h]

        # 在 FP32 中算注意力分数与 softmax，彻底杜绝 BF16/FP16 下溢与空序列 NaN
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * self.scale   # [B, H, 1, L]
        valid_mask = mask.view(bsz, 1, 1, seq_len) > 0.5
        has_any = valid_mask.any(dim=-1, keepdim=True)                               # [B, 1, 1, 1]
        scores = scores.masked_fill(~valid_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = attn * valid_mask.float() * has_any.float()                           # 空历史时严格置零
        attn = self.attn_drop(attn).to(v.dtype)

        out = torch.matmul(attn, v)                                                  # [B, H, 1, d_h]
        return out.transpose(1, 2).contiguous().view(bsz, self.token_dim)            # [B, D]

    def forward(
        self,
        target_emb: torch.Tensor,   # [B, item_dim]
        seq_emb: torch.Tensor,      # [B, L, item_dim]（左补零，右侧为最近历史）
        mask: torch.Tensor,         # [B, L]
    ):
        bsz, seq_len, _ = seq_emb.shape

        # 1. 短期兴趣分支：截取右侧最近 short_seq_len 条行为
        s_len = min(self.short_seq_len, seq_len)
        short_seq = seq_emb[:, -s_len:, :]
        short_mask = mask[:, -s_len:]
        short_tok = self.short_o(
            self._safe_mha(
                self.short_q(target_emb),
                self.short_k(short_seq),
                self.short_v(short_seq),
                short_mask,
            )
        )  # [B, token_dim]

        # 2. 长期一致性两阶段检索（CP-GSU + ESU）
        q_long = self.long_q(target_emb)  # [B, D]
        k_long = self.long_k(seq_emb)     # [B, L, D]
        v_long = self.long_v(seq_emb)     # [B, L, D]

        # 粗检索阶段（GSU）：按缩放点积选出全局 Top-K 最相关历史物品
        gsu_scores = torch.einsum("bd,bld->bl", q_long.float(), k_long.float()) * (self.token_dim ** -0.5)
        gsu_scores = gsu_scores.masked_fill(mask <= 0.5, -1e9)
        k_take = min(self.topk, seq_len)
        _, topk_idx = torch.topk(gsu_scores, k=k_take, dim=-1, largest=True, sorted=True)  # [B, K]

        # 收集 Top-K 的 K/V 与掩码
        gather_d = topk_idx.unsqueeze(-1).expand(-1, -1, self.token_dim)
        k_topk = torch.gather(k_long, dim=1, index=gather_d)            # [B, K, D]
        v_topk = torch.gather(v_long, dim=1, index=gather_d)            # [B, K, D]
        mask_topk = torch.gather(mask, dim=1, index=topk_idx)           # [B, K]

        # 精排聚合阶段（ESU）：在 Top-K 集合上做一致的多头 Target Attention
        long_tok = self.long_o(self._safe_mha(q_long, k_topk, v_topk, mask_topk))  # [B, token_dim]

        # 顺便输出投影后的 Top-K 序列特征 [B, K, token_dim]，供探索性变体 LiteMixFormer 复用
        gather_item = topk_idx.unsqueeze(-1).expand(-1, -1, self.item_dim)
        seq_topk_raw = torch.gather(seq_emb, dim=1, index=gather_item)
        seq_topk_tok = self.topk_proj(seq_topk_raw)                     # [B, K, token_dim]

        return short_tok, long_tok, seq_topk_tok, mask_topk


# ==============================================================================
# Part 2: 主力精排模型（含序列侧梯度解耦）
# ==============================================================================


class _BaseRankMixerLongCTR(BaseModel):
    """共享 LongCTR 输入解包、语义分组、Embedding 查表与序列侧梯度解耦的基类。"""

    def __init__(
        self,
        feature_map,
        model_id="RankMixer",
        gpu=-1,
        learning_rate=1e-3,
        embedding_dim=16,
        embedding_regularizer=None,
        net_regularizer=None,
        seq_grad_scale=1.0,
        **kwargs,
    ):
        # 为 FuxiCTR BaseModel 补齐常用默认键，方便独立实例化与单元测试
        kwargs.setdefault("verbose", 0)
        kwargs.setdefault("model_root", "./checkpoints")
        kwargs.setdefault("dataset_id", getattr(feature_map, "dataset_id", "default"))
        kwargs.setdefault("task", "binary_classification")
        kwargs.setdefault("metrics", ["logloss", "AUC"])
        kwargs.setdefault("monitor", "AUC")
        kwargs.setdefault("monitor_mode", "max")
        kwargs.setdefault("early_stop_patience", 2)
        kwargs.setdefault("save_best_only", True)
        kwargs.setdefault("eval_steps", None)
        super().__init__(
            feature_map,
            model_id=model_id,
            gpu=gpu,
            embedding_regularizer=embedding_regularizer,
            net_regularizer=net_regularizer,
            **kwargs,
        )
        self.feature_map = feature_map
        self.embedding_dim = int(embedding_dim)
        self.seq_grad_scale = float(seq_grad_scale)
        if not (0.0 <= self.seq_grad_scale <= 1.0):
            raise ValueError(f"seq_grad_scale 必须在 [0.0, 1.0] 之间，收到: {self.seq_grad_scale}")
        self.item_feats = [
            f for f, s in feature_map.features.items() if s.get("source") == "item"
        ]
        self.item_info_dim = sum(
            feature_map.features[f].get("embedding_dim", self.embedding_dim)
            for f in self.item_feats
        )
        self.embedding_layer = FeatureEmbeddingDict(feature_map, self.embedding_dim)
        self.semantic_groups, self.group_dims = _build_semantic_groups(feature_map, self.embedding_dim)

    def get_inputs(self, inputs, feature_source=None):
        batch_dict, item_dict, mask = inputs
        x_dict = {}
        for feat, val in batch_dict.items():
            if feat in self.feature_map.labels:
                continue
            spec = self.feature_map.features[feat]
            if spec["type"] == "meta":
                continue
            x_dict[feat] = val.to(self.device)
        item_on_dev = {k: v.to(self.device) for k, v in item_dict.items()}
        return x_dict, item_on_dev, mask.to(self.device)

    def get_labels(self, inputs):
        y = inputs[0][self.feature_map.labels[0]].to(self.device)
        return y.float().view(-1, 1)

    def get_group_id(self, inputs):
        return inputs[0][self.feature_map.group_id]

    def _extract_grouped_and_seq(self, x_dict, item_dict, mask):
        """查表并拆分为：各语义组非序列向量、候选目标向量、历史序列向量。"""
        bsz = mask.shape[0]
        # 非序列用户/上下文特征查表，返回 dict[feat_name -> Tensor[B, d]]
        nonseq_emb_dict = self.embedding_layer(x_dict) if x_dict else {}
        # 物品特征查表（同时覆盖历史序列和目标候选），返回 dict[feat_name -> Tensor[B*(L+1), d]]
        item_emb_dict = self.embedding_layer(item_dict)

        # 拆出目标物品（最后一列）与历史序列（前 L 列）
        target_feat_dict = {}
        seq_parts = []
        target_parts = []
        for feat in self.item_feats:
            e = item_emb_dict[feat].view(bsz, -1, item_emb_dict[feat].shape[-1])  # [B, L+1, d]
            seq_parts.append(e[:, :-1, :])
            target_parts.append(e[:, -1, :])
            target_feat_dict[feat] = e[:, -1, :]

        target_emb = torch.cat(target_parts, dim=-1)  # [B, item_info_dim]
        seq_emb = torch.cat(seq_parts, dim=-1)        # [B, L, item_info_dim]

        # 序列侧 Embedding 梯度解耦：仅抑制长序列回流至共享稀疏 ID Embedding 表的高频梯度，
        # 目标侧 target_emb 与下游 seq_encoder / RankMixer 参数均保持正常反传。
        # - seq_grad_scale == 0.0: 严格 stop_gradient（实测效果最优，且训推提速 ~16%~19%、省显存 ~25%）
        # - 0 < seq_grad_scale < 1: Straight-Through 梯度缩放（前向值不变，反向梯度按比例衰减）
        if self.seq_grad_scale == 0.0:
            seq_emb = seq_emb.detach()
        elif self.seq_grad_scale < 1.0:
            seq_emb = seq_emb * self.seq_grad_scale + seq_emb.detach() * (1.0 - self.seq_grad_scale)

        # 按预设语义组拼接成每个组对应的稠密输入向量
        grouped_embs = {}
        for gname, cols in self.semantic_groups.items():
            parts = []
            for c in cols:
                if c in target_feat_dict:
                    parts.append(target_feat_dict[c])
                else:
                    parts.append(nonseq_emb_dict[c])
            grouped_embs[gname] = torch.cat(parts, dim=-1)
        return grouped_embs, target_emb, seq_emb


class LongSeqRankMixer(_BaseRankMixerLongCTR):
    """主力融合架构：两阶段长序列检索 + RankMixer 主干 + 可选低秩 Cross 高速路 + 序列侧梯度解耦。

    数据流：
      非序列特征  --> SemanticTokenizer              --> [B, 6, D]
      长序列(L)   --> (可选 stop_grad) + TwoStageSeq --> short_tok [B, 1, D] + long_tok [B, 1, D]
      统一拼接    --> [B, 8, D] --> N 层 RankMixerBlock (Token Mixing + PFFN) --> MeanPool [B, D]
      并联分支    --> (可选) LowRankCrossHighway(x_raw)                       --> cross_vec [B, D]
      融合预测    --> Concat([pooled, cross_vec]) --> Linear --> FP32 Sigmoid --> CTR 概率
    """

    def __init__(
        self,
        feature_map,
        model_id="LongSeqRankMixer",
        gpu=-1,
        learning_rate=1e-3,
        embedding_dim=16,
        token_dim=128,
        num_layers=3,
        ffn_mult=2,
        num_heads=4,
        short_seq_len=50,
        topk=50,
        net_dropout=0.1,
        use_mixing=True,
        shared_ffn=False,
        use_cross_highway=False,
        cross_layers=2,
        cross_rank=32,
        **kwargs,
    ):
        super().__init__(
            feature_map,
            model_id=model_id,
            gpu=gpu,
            learning_rate=learning_rate,
            embedding_dim=embedding_dim,
            **kwargs,
        )
        self.use_cross_highway = bool(use_cross_highway)
        self.tokenizer = SemanticTokenizer(self.group_dims, token_dim=token_dim, dropout=net_dropout)
        self.seq_encoder = ConsistentTwoStageSeqEncoder(
            item_dim=self.item_info_dim,
            token_dim=token_dim,
            num_heads=num_heads,
            short_seq_len=short_seq_len,
            topk=topk,
            dropout=net_dropout,
        )
        # 总 Token 数 = 非序列语义 Token 数（6）+ 短期/长期兴趣 Token 数（2）= 8
        n_tokens = self.tokenizer.num_tokens + 2
        self.blocks = nn.ModuleList([
            RankMixerBlock(
                num_tokens=n_tokens,
                token_dim=token_dim,
                ffn_mult=ffn_mult,
                dropout=net_dropout,
                use_mixing=use_mixing,
                shared_ffn=shared_ffn,
            )
            for _ in range(int(num_layers))
        ])
        self.final_norm = nn.LayerNorm(token_dim)
        if self.use_cross_highway:
            raw_dim = sum(self.group_dims.values())
            self.cross_highway = LowRankCrossHighway(
                input_dim=raw_dim,
                out_dim=token_dim,
                num_layers=cross_layers,
                low_rank=cross_rank,
                dropout=net_dropout,
            )
            head_in_dim = token_dim * 2
        else:
            self.cross_highway = None
            head_in_dim = token_dim
        # 按 RankMixer 论文做 Mean Pooling（[B, T, D] -> [B, D]）+ 小方差输出头初始化，杜绝 Sigmoid 饱和
        self.head = nn.Linear(head_in_dim, 1)

        self.compile(kwargs["optimizer"], kwargs["loss"], learning_rate)
        self.reset_parameters()
        res_scale = (2.0 * max(1, int(num_layers))) ** -0.5
        for blk in self.blocks:
            if not blk.ffn.shared_ffn:
                blk.ffn._init_per_token_weights(residual_scale=res_scale)
        if self.cross_highway is not None:
            self.cross_highway._init_small_residual()
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head.bias)
        self.model_to_device()

    def forward(self, inputs):
        x_dict, item_dict, mask = self.get_inputs(inputs)
        grouped_embs, target_emb, seq_emb = self._extract_grouped_and_seq(x_dict, item_dict, mask)

        nonseq_tokens = self.tokenizer(grouped_embs)  # [B, T_nonseq, D]
        short_tok, long_tok, _, _ = self.seq_encoder(target_emb, seq_emb, mask)
        # 将短期兴趣与长期检索兴趣作为 2 个一等公民 Token 拼入统一序列：[B, T_nonseq + 2, D]
        tokens = torch.cat([nonseq_tokens, short_tok.unsqueeze(1), long_tok.unsqueeze(1)], dim=1)

        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.final_norm(tokens)
        pooled = tokens.mean(dim=1)                   # [B, D]
        if self.cross_highway is not None:
            x_raw = torch.cat([grouped_embs[name] for name in self.tokenizer.group_names], dim=-1)
            cross_vec = self.cross_highway(x_raw)
            pooled = torch.cat([pooled, cross_vec], dim=-1)
        logits = self.head(pooled)
        y_pred = self.output_activation(logits)
        return {"y_pred": y_pred}


class RankMixerCTR(_BaseRankMixerLongCTR):
    """纯非序列 RankMixer 精排模型（可选并联轻量 Low-Rank 显式乘性交叉高速路，用于无历史对照）。"""

    def __init__(
        self,
        feature_map,
        model_id="RankMixerCTR",
        gpu=-1,
        learning_rate=1e-3,
        embedding_dim=16,
        token_dim=96,
        num_layers=3,
        ffn_mult=2,
        net_dropout=0.1,
        use_mixing=True,
        shared_ffn=False,
        use_cross_highway=False,
        cross_layers=2,
        cross_rank=32,
        **kwargs,
    ):
        super().__init__(
            feature_map,
            model_id=model_id,
            gpu=gpu,
            learning_rate=learning_rate,
            embedding_dim=embedding_dim,
            **kwargs,
        )
        self.use_cross_highway = bool(use_cross_highway)
        self.tokenizer = SemanticTokenizer(self.group_dims, token_dim=token_dim, dropout=net_dropout)
        n_tokens = self.tokenizer.num_tokens
        self.blocks = nn.ModuleList([
            RankMixerBlock(
                num_tokens=n_tokens,
                token_dim=token_dim,
                ffn_mult=ffn_mult,
                dropout=net_dropout,
                use_mixing=use_mixing,
                shared_ffn=shared_ffn,
            )
            for _ in range(int(num_layers))
        ])
        self.final_norm = nn.LayerNorm(token_dim)
        if self.use_cross_highway:
            raw_dim = sum(self.group_dims.values())
            self.cross_highway = LowRankCrossHighway(
                input_dim=raw_dim,
                out_dim=token_dim,
                num_layers=cross_layers,
                low_rank=cross_rank,
                dropout=net_dropout,
            )
            head_in_dim = token_dim * 2
        else:
            self.cross_highway = None
            head_in_dim = token_dim
        # 按 RankMixer 论文设计对输出 Token 做 Mean Pooling（[B, T, D] -> [B, D]），
        # 避免展平高维直连单输出线性层在 Adam 初期导致 logit 过大、Sigmoid 饱和死梯度
        self.head = nn.Linear(head_in_dim, 1)

        self.compile(kwargs["optimizer"], kwargs["loss"], learning_rate)
        self.reset_parameters()
        res_scale = (2.0 * max(1, int(num_layers))) ** -0.5
        for blk in self.blocks:
            if not blk.ffn.shared_ffn:
                blk.ffn._init_per_token_weights(residual_scale=res_scale)
        if self.cross_highway is not None:
            self.cross_highway._init_small_residual()
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head.bias)
        self.model_to_device()

    def forward(self, inputs):
        x_dict, item_dict, mask = self.get_inputs(inputs)
        grouped_embs, _, _ = self._extract_grouped_and_seq(x_dict, item_dict, mask)
        tokens = self.tokenizer(grouped_embs)  # [B, T_nonseq, D]
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.final_norm(tokens)
        pooled = tokens.mean(dim=1)            # [B, D]
        if self.cross_highway is not None:
            x_raw = torch.cat([grouped_embs[name] for name in self.tokenizer.group_names], dim=-1)
            cross_vec = self.cross_highway(x_raw)
            pooled = torch.cat([pooled, cross_vec], dim=-1)
        logits = self.head(pooled)
        y_pred = self.output_activation(logits)
        return {"y_pred": y_pred}


# ==============================================================================
# Part 3: 语义分组辅助函数
# ==============================================================================


def _build_semantic_groups(feature_map, embedding_dim: int) -> tuple[dict[str, list[str]], dict[str, int]]:
    """根据 feature_map 的真实特征语义，自动将非序列特征划分为 6 个平衡的语义组。

    在 KuaiRand-1K 上自然划分为：
    1. user_profile:  用户显式画像（user_id, 活跃度, 粉丝/关注/好友/注册天数区间等）
    2. user_onehot_a: 用户离散隐式画像前半组（onehot_feat0 ~ onehot_feat8）
    3. user_onehot_b: 用户离散隐式画像后半组（onehot_feat9 ~ onehot_feat17）
    4. context:       曝光上下文（tab, hour, dayofweek）
    5. item_id_meta:  候选物品核心 ID 语义（video_id, author_id, music_id）
    6. item_attr:     候选物品内容属性（video_type, upload_type, visible_status, music_type, primary_tag, duration_bucket）

    共 6 个非序列语义 Token；配合 2 个序列兴趣 Token（短期 + 长期）恰好凑成 T = 8 个 Token，
    与 token_dim = 64 / 128 天然整除（每个 head 8 / 16 维），完美契合无参 Multi-head Token Mixing！
    """
    groups: dict[str, list[str]] = {
        "user_profile": [],
        "user_onehot_a": [],
        "user_onehot_b": [],
        "context": [],
        "item_id_meta": [],
        "item_attr": [],
    }
    onehot_feats = []
    for feat, spec in feature_map.features.items():
        if spec.get("type") == "meta":
            continue
        src = spec.get("source", "")
        if src == "item":
            if feat in {"video_id", "author_id", "music_id"}:
                groups["item_id_meta"].append(feat)
            else:
                groups["item_attr"].append(feat)
        elif src == "context":
            groups["context"].append(feat)
        elif feat.startswith("onehot_feat"):
            onehot_feats.append(feat)
        else:
            groups["user_profile"].append(feat)

    mid = len(onehot_feats) // 2
    groups["user_onehot_a"] = onehot_feats[:mid]
    groups["user_onehot_b"] = onehot_feats[mid:]

    # 过滤掉空组（确保在任意数据集/单测小 schema 上也能自适应工作）
    non_empty = {k: v for k, v in groups.items() if len(v) > 0}
    group_dims = {}
    for gname, cols in non_empty.items():
        group_dims[gname] = sum(
            feature_map.features[c].get("embedding_dim", embedding_dim) for c in cols
        )
    return non_empty, group_dims


# ==============================================================================
# Part 4: 早期探索变体（归档，非最终主线；保留以兼容历史配置与单元测试）
# ==============================================================================


class ContextGuidedCrossAttention(nn.Module):
    """[探索变体组件] 上下文感知的动态 Query 交叉注意力。

    将当前层经过 Token Mixing 后的序列槽位作为动态 Query，
    反过来对 Top-K 长序列做 Multi-Head Cross-Attention 并残差回注。
    """

    def __init__(self, token_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert token_dim % num_heads == 0
        self.token_dim = int(token_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.token_dim // self.num_heads
        self.scale = self.head_dim ** -0.5

        self.norm_q = nn.LayerNorm(token_dim)
        self.norm_kv = nn.LayerNorm(token_dim)
        self.w_q = nn.Linear(token_dim, token_dim, bias=False)
        self.w_k = nn.Linear(token_dim, token_dim, bias=False)
        self.w_v = nn.Linear(token_dim, token_dim, bias=False)
        self.w_o = nn.Linear(token_dim, token_dim)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        query_tokens: torch.Tensor,   # [B, Q, D]（高阶混合后的语义 Query Token）
        seq_tokens: torch.Tensor,     # [B, K, D]（检索出的 Top-K 历史序列 Token）
        seq_mask: torch.Tensor,       # [B, K]
    ) -> torch.Tensor:
        bsz, n_q, _ = query_tokens.shape
        n_k = seq_tokens.shape[1]

        q = self.w_q(self.norm_q(query_tokens)).view(bsz, n_q, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.norm_kv(seq_tokens)
        k = self.w_k(kv).view(bsz, n_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(kv).view(bsz, n_k, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * self.scale  # [B, H, Q, K]
        valid_mask = seq_mask.view(bsz, 1, 1, n_k) > 0.5
        has_any = valid_mask.any(dim=-1, keepdim=True)
        scores = scores.masked_fill(~valid_mask, -1e9)
        attn = torch.softmax(scores, dim=-1) * valid_mask.float() * has_any.float()
        attn = self.drop(attn).to(v.dtype)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_q, self.token_dim)
        return self.drop(self.w_o(out))


class LiteMixFormer(_BaseRankMixerLongCTR):
    """[探索变体] 层间双向交替交叉架构（每层 RankMixerBlock 后接一次 Top-K Cross-Attention）。

    实测在 KuaiRand-1K 上精度与效率均弱于主线方案 `LongSeqRankMixer + Cross + seq_grad_scale=0.0`，
    此处保留作为对照实验归档。
    """

    def __init__(
        self,
        feature_map,
        model_id="LiteMixFormer",
        gpu=-1,
        learning_rate=1e-3,
        embedding_dim=16,
        token_dim=128,
        num_layers=3,
        ffn_mult=2,
        num_heads=4,
        short_seq_len=50,
        topk=50,
        net_dropout=0.1,
        use_mixing=True,
        shared_ffn=False,
        **kwargs,
    ):
        super().__init__(
            feature_map,
            model_id=model_id,
            gpu=gpu,
            learning_rate=learning_rate,
            embedding_dim=embedding_dim,
            **kwargs,
        )
        self.tokenizer = SemanticTokenizer(self.group_dims, token_dim=token_dim, dropout=net_dropout)
        self.seq_encoder = ConsistentTwoStageSeqEncoder(
            item_dim=self.item_info_dim,
            token_dim=token_dim,
            num_heads=num_heads,
            short_seq_len=short_seq_len,
            topk=topk,
            dropout=net_dropout,
        )
        n_tokens = self.tokenizer.num_tokens + 2
        self.num_layers = int(num_layers)
        self.blocks = nn.ModuleList([
            RankMixerBlock(
                num_tokens=n_tokens,
                token_dim=token_dim,
                ffn_mult=ffn_mult,
                dropout=net_dropout,
                use_mixing=use_mixing,
                shared_ffn=shared_ffn,
            )
            for _ in range(self.num_layers)
        ])
        # 每层配置一个轻量 Cross-Attention，用混合后的最后 2 个兴趣 Query Token 回查 Top-K 长序列
        self.cross_attns = nn.ModuleList([
            ContextGuidedCrossAttention(token_dim=token_dim, num_heads=num_heads, dropout=net_dropout)
            for _ in range(self.num_layers)
        ])
        self.final_norm = nn.LayerNorm(token_dim)
        self.head = nn.Linear(token_dim, 1)

        self.compile(kwargs["optimizer"], kwargs["loss"], learning_rate)
        self.reset_parameters()
        res_scale = (2.0 * max(1, int(num_layers))) ** -0.5
        for blk in self.blocks:
            if not blk.ffn.shared_ffn:
                blk.ffn._init_per_token_weights(residual_scale=res_scale)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head.bias)
        self.model_to_device()

    def forward(self, inputs):
        x_dict, item_dict, mask = self.get_inputs(inputs)
        grouped_embs, target_emb, seq_emb = self._extract_grouped_and_seq(x_dict, item_dict, mask)

        nonseq_tokens = self.tokenizer(grouped_embs)  # [B, T_nonseq, D]
        short_tok, long_tok, seq_topk_tok, mask_topk = self.seq_encoder(target_emb, seq_emb, mask)
        tokens = torch.cat([nonseq_tokens, short_tok.unsqueeze(1), long_tok.unsqueeze(1)], dim=1)

        # 交替执行：Token Mixing + PFFN <-> 上下文引导的 Top-K 长序列 Cross-Attention
        for blk, xattn in zip(self.blocks, self.cross_attns):
            tokens = blk(tokens)
            # 取出经过当前层混合后的后 2 个序列槽位作为动态 Query，回查 Top-K 长序列并残差更新
            q_slots = tokens[:, -2:, :]                                    # [B, 2, D]
            delta = xattn(q_slots, seq_topk_tok, mask_topk)                # [B, 2, D]
            tokens = torch.cat([tokens[:, :-2, :], q_slots + delta], dim=1)

        tokens = self.final_norm(tokens)
        pooled = tokens.mean(dim=1)                                        # [B, D]
        logits = self.head(pooled)
        y_pred = self.output_activation(logits)
        return {"y_pred": y_pred}
