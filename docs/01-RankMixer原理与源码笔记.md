# RankMixer 源码数据流与核心原理笔记（人话速通版）

> 对应源码：[models/rankmixer.py](../models/rankmixer.py) ｜ 对应论文：[RankMixer-2507.15551v3.pdf](papers/RankMixer-2507.15551v3.pdf)
> 阅读建议：先看 **第一、二节** 顺着张量形状把 760 行代码打通，再看 **第三～六节** 吃透面试官必追问的底层原理与实测归因。

---

## 一、全链路数据流总览（从 DataLoader 三元组到点击率 `pCTR`）

以 `LongSeqRankMixer_L500` 为例（`B = 2048`，`L = 500`，`embedding_dim = 16`，`token_dim = 128`，`T = 8`）：

```text
FastLongCTRDataLoader 交付：(batch_dict, item_dict, mask)
   │
   ├─► Step 1: _extract_grouped_and_seq（查 Embedding 表 + 一刀切开历史与目标）
   │      ├─ 非序列 39 列按业务分 6 组 ──► Step 2: SemanticTokenizer ──► nonseq_tokens [B, 6, 128]
   │      └─ target_emb [B, 144] + seq_emb [B, 500, 144] + mask [B, 500]
   │                                    ──► Step 3: ConsistentTwoStageSeqEncoder
   │                                           ├─ 短期分支（最右 50 条）──────► short_tok [B, 1, 128]
   │                                           └─ 长期 TWIN（500→Top50）─────► long_tok  [B, 1, 128]
   │
   ▼  torch.cat 拼成 8 个等维 Token: [B, 8, 128]
Step 4: RankMixerBlock × 3 层（每层：Pre-LN Token Mixing + 残差 → Pre-LN Per-Token FFN + 残差）
   │      （V2 LiteMixFormer 会在每层后，拿后 2 个动态槽位再反查一次 Top-50 历史序列）
   ▼
Step 5: LayerNorm → Mean Pooling [B, 128] → Linear(128→1, std=0.01) → FP32Sigmoid → pCTR [B, 1]
```

---

## 二、逐模块拆解 `models/rankmixer.py`（盯紧形状变化！）

### Step 1：输入解包与语义分组（`L356-L406`, `L474-L505`）
- **查表 & 一刀切开**（[L478-L493](../models/rankmixer.py#L478-L493)）：
  - 对 `item_dict`（展平长度为 `B*(L+1)` 的 9 个视频特征列）一次性查完 Embedding，再 `view(B, L+1, 16)`：
    - `e[:, :-1, :]` → 拼成历史序列 **`seq_emb [B, 500, 144]`**（9 列 × 16 维 = 144）
    - `e[:, -1, :]` → 拼成候选目标 **`target_emb [B, 144]`**
- **39 个非序列字段自动分成 6 个平衡语义组**（[L356-L406](../models/rankmixer.py#L356-L406)）：
  1. `user_profile`（用户显式画像）
  2. `user_onehot_a`（隐式画像 0~8）
  3. `user_onehot_b`（隐式画像 9~17）
  4. `context`（`tab / hour / dayofweek`）
  5. `item_id_meta`（目标 `video_id / author_id / music_id`）
  6. `item_attr`（目标类型 / 主标签 / 时长桶等）
  - 6 组非序列 + 2 个序列兴趣（短期 + 长期）恰好凑成 **`T = 8` 个 Token**，与 `token_dim = 128` 完美整除（`128 / 8 = 16`）！

### Step 2：`SemanticTokenizer`（[L23-L56](../models/rankmixer.py#L23-L56)）
- 用 `nn.ModuleDict` 字典推导式给上面 6 个组各配一个独立的 `Linear(group_dim → 128) + LayerNorm + Dropout`；
- 每组产出 `[B, 128]`，最后 `torch.stack(tokens, dim=1)` 叠成 **`[B, 6, 128]`**。
- **为什么不 1 个字段 = 1 个 Token？** CTR 字段异构且信息密度悬殊（`user_id` 信息极大、二值标志位信息极小），按业务语义打包成少量等维 Token 既降算力又让每个 Token 信息均衡。

### Step 3：`ConsistentTwoStageSeqEncoder`（[L188-L304](../models/rankmixer.py#L188-L304)）
- **短期分支**（[L267-L277](../models/rankmixer.py#L267-L277)）：因为 DataLoader 是左补零，直接切片最右 50 条 `seq_emb[:, -50:, :]` 做多头 Target Attention → `short_tok [B, 128]`。
- **长期分支 · TWIN 一致性两阶段**（[L280-L297](../models/rankmixer.py#L280-L297)）：
  - **CP-GSU 粗检**：算 `q_long` 和 `k_long` 的点积分数，把 `mask == 0` 位置填成 `-1e9`，`torch.topk` 选出最相关的 **Top-50** 下标；
  - **ESU 精排**：用 `torch.gather` 取出这 50 条，**直接复用同一套 `long_q / long_k / long_v` 投影空间**做精确 Multi-Head Attention → `long_tok [B, 128]`。
- **防空历史 `NaN` 数值保护**（[L246-L253](../models/rankmixer.py#L246-L253)）：
  - 全程先 `.float()` 在 FP32 里算 `scores` 和 `softmax`；
  - 用 `has_any = valid_mask.any(dim=-1, keepdim=True)` 乘回注意力权重——新用户整行 `mask` 全 `0` 时严格输出全 `0` 向量，绝不炸 `NaN`。

### Step 4：`RankMixerBlock` 核心交互（[L59-L185](../models/rankmixer.py#L59-L185)，堆叠 3 层）
每层做两步残差更新：`x = x + drop(Mixer(LN(x)))` → `x = x + drop(PFFN(LN(x)))`。

1. **`MultiHeadTokenMixer`（无参行列转置，[L89-L91](../models/rankmixer.py#L89-L91)）**：
   ```python
   # x: [B, T, D] = [B, 8, 128]，令 H = T = 8, head_dim = 16
   x = x.view(bsz, n_tok, self.num_tokens, self.head_dim)  # [B, 8, 8, 16]（每条 Token 切成 8 段）
   x = x.transpose(1, 2).contiguous()                      # [B, 8, 8, 16]（行列转置！第 k 列变第 k 行）
   return x.view(bsz, n_tok, dim)                          # [B, 8, 128]
   ```
   - **直观小例子（`T=3, D=6`）**：原 Token 0=`[u0,u1 | u2,u3 | u4,u5]`、Token 1=`[c0,c1 | c2,c3 | c4,c5]`、Token 2=`[v0,v1 | v2,v3 | v4,v5]` → 转置后新 Token 0=`[u0,u1, c0,c1, v0,v1]`，**零参数、零乘法，每个新 Token 瞬间集齐全部域的碎片！**（必须 `.contiguous()` 把转置后的内存真排齐才能接 `.view`。）

2. **`PerTokenFFN`（`einsum` 并行化，[L148-L152](../models/rankmixer.py#L148-L152)）**：
   ```python
   # 8 个 Token 各配一套独立权重 w1: [T, D, H], w2: [T, H, D]
   # 一次 batched GEMM 并行算完（等价于 for t in range(T): x[:,t,:] @ w1[t]）
   h = torch.einsum("btd,tdh->bth", x, self.w1) + self.b1.unsqueeze(0)
   h = self.dropout(F.gelu(h))
   out = torch.einsum("bth,thd->btd", h, self.w2) + self.b2.unsqueeze(0)
   ```
   - 支持消融开关 `shared_ffn=True`（一键切回标准共享 FFN）。

### Step 5：输出头与防死梯度初始化（[L547-L572](../models/rankmixer.py#L547-L572), [L632-L661](../models/rankmixer.py#L632-L661)）
- 经过 3 层 `RankMixerBlock` 后：`final_norm` → **`tokens.mean(dim=1)`**（`[B, 8, 128] → [B, 128]`）→ `Linear(128, 1)` → **`FP32Sigmoid`**（`[B, 1]`）。
- **排坑记忆**：初版曾把 `[B, 8, 128]` 展平到 1024 维直连 `Linear(1024, 1)`，Adam 第一步就把 logit 推到 `> +17`，Sigmoid 饱和成精确 `1.0` 导致死梯度、`loss` 卡死在 `61.94`。改为原论文 **Mean Pooling + 残差层 `w2` 乘 $1/\sqrt{2L}$ 缩放 + `head` `std=0.01` 初始化** 后，瞬间正常收敛！

### 附：文件里三个注册模型一表分清

| 模型类 | 代码位置 | Token 构成 | 核心特点 |
| --- | :---: | --- | --- |
| **`RankMixerCTR`** | `L508` | 仅 6 个非序列 Token | 纯特征交叉基线（对比 `DCNv2_nohist`，仅 1/3 稠密参数拿全场最高 AUC `0.7848`） |
| **`LongSeqRankMixer` (V1)** | `L575` | 6 非序列 + 2 序列 = 8 Token | 先静态聚出短期/长期兴趣，再拼成 8 Token 统一交互（超 `TWIN_L500` `+4.49‰`） |
| **`LiteMixFormer` (V2)** | `L664` | 8 Token + 每层双向 Cross-Attn | 每层 Mixing 后，拿融合了用户+场景+候选的后 2 个动态槽位反向 `Cross-Attention` 回查 Top-50 长序列 |

---

## 三、深挖原理 1：为什么无参 Multi-head Token Mixing 可以替代 Self-Attention？

### 1. Self-Attention 在 CTR 精排里的三大水土不服
1. **异构语义空间算内积 $QK^\top$ 失灵**：NLP 里所有词共享同一个词向量空间；而 CTR 精排里用户画像、统计值、视频 ID、场景特征分属完全不同的语义空间，强行做点积相似度既难学好，又面临亿级 ID 组合爆炸。
2. **高延迟与 Memory-bound 瓶颈**：$QKV$ 投影 + $O(T^2)$ 注意力矩阵读写开销极大，在精排高 QPS / 低延迟场景下拖垮 GPU 利用率（MFU）。
3. **不需要“动态变长对齐”**：经过 `SemanticTokenizer` 后，Token 数 $T$ 固定且每个槽位语义稳定，无需每次花大代价动态重算 $T \times T$ 相似度表。

### 2. Multi-head Token Mixing 的本质：无损搬运 + 交互后移
$$\big[\mathbf{x}_t^{(1)} \parallel \dots \parallel \mathbf{x}_t^{(H)}\big] = \mathrm{SplitHead}(\mathbf{x}_t), \qquad \mathbf{s}^h = \mathrm{Concat}\big(\mathbf{x}_1^{h}, \mathbf{x}_2^{h}, \dots, \mathbf{x}_T^{h}\big)$$

1. **用无损 Concat 替代有损加权和**：Self-Attention 把异构域 Value 直接加权相加容易互相干扰；Token Mixing 把每个原 Token 的第 $h$ 个切片原封不动并排拼接进新 Token $\mathbf{s}^h$，无损集齐全部特征域情报。
2. **把“学交叉权重”后移给 Per-Token FFN**：$\mathbf{s}^h$ 紧接着送入专属两层 MLP + GELU，直接完成跨特征域的高阶非线性交叉（比单层线性加权的 Attention 表达力更强）。
3. **算力全砸在最划算的大 GEMM 上**：省掉 Attention 的 FLOPs，全投入高并行的 Per-Token FFN，把 GPU MFU 从 `4.47%` 拉到 `44.57%`。
4. **原论文硬数据（Table 3）**：把 Token Mixing 换回 Self-Attention，参数涨 `+16%`、FLOPs 暴涨 `+71.8%`，AUC 反跌 **`-0.03%`**。

---

## 四、深挖原理 2：FFN 的作用是什么？（传统 Transformer vs RankMixer）

| 对比维度 | 传统 Transformer（Shared FFN） | MMoE（多专家） | RankMixer（Per-Token FFN） |
| :--- | :--- | :--- | :--- |
| **输入与参数关系** | **不同**输入，**共享**同一套 FFN | **相同**输入，喂给**不同**专家 | **同时切分输入与参数**（不同 Token 进专属 FFN） |
| **跨 Token 交互位置** | 主要在 Self-Attention 中完成 | 依赖底层共享输入或门控 | Token Mixing 无损拼接 + **PFFN 内完成真正交叉** |
| **FFN 的核心任务** | 单 Token 非线性变换 & 知识记忆 | 多任务/多视角表征解耦 | **跨特征域高阶交叉 + 异构子空间隔离 + 高 MFU 扩容引擎** |
| **参数量与 FLOPs** | 参数与 FLOPs 同步增长 | 多专家全激活时算力线性涨 | 相对共享 FFN **参数增 $T$ 倍、FLOPs 完全不变**；加 Sparse-MoE 后进一步解耦 |

---

## 五、祛魅黑盒：为什么 FFN 能够“储存信息 / 记忆知识”？

> 源自经典可解释性论文 *Transformer Feed-Forward Layers Are Key-Value Memories*（Geva et al., EMNLP 2021）。

写下 FFN 公式（输入 $x \in \mathbb{R}^D$，第一层 $W_1 \in \mathbb{R}^{D \times H}$，第二层 $W_2 \in \mathbb{R}^{H \times D}$，省略偏置）：

$$\mathrm{FFN}(x) = \mathrm{GELU}(x W_1)\, W_2$$

**把矩阵拆成「列」和「行」，黑盒一秒变成透明的 Key-Value 字典！**

1. **把 $W_1$ 按列拆成 $H$ 把“暗号钥匙（Key）”** $k_1, \dots, k_H \in \mathbb{R}^D$：算 $x \cdot k_i$ 再过 `GELU / ReLU`——对不上暗号（$\le 0$）被关掉，对上暗号（$> 0$）亮起大正数匹配度；
2. **把 $W_2$ 按行拆成 $H$ 条“记忆内容（Value）”** $v_1, \dots, v_H \in \mathbb{R}^D$：矩阵乘严格等价于按匹配度把对应记忆加权吐出：

$$\mathrm{FFN}(x) = \sum_{i=1}^{H} \underbrace{\mathrm{GELU}(x \cdot k_i)}_{\text{第 } i \text{ 条规则的激活匹配度}} \cdot \underbrace{v_i}_{\text{第 } i \text{ 条规则存的记忆向量}}$$

- **CTR 精排例子**：$k_{57}$ 学成“同时检测到深夜 + 男生 + 球鞋视频”的暗号，$v_{57}$ 存下“强正向点击信号”向量。
- **为什么扩宽隐层 $H$ 或用 PFFN（扩 $T$ 倍参数）更聪明？** 因为 **$H$（以及 $T \times H$）就是字典里的规则槽位总数**！

---

## 六、面试杀手锏：原论文 Table 2 vs 本项目 KuaiRand-1K 实测对比

| 消融项 | 字节原论文 Table 2（抖音万亿级数据） | **本项目 KuaiRand-1K 实测（928 万数据）** | 面试高分归因 |
| :--- | :---: | :---: | :--- |
| **去掉 Token Mixing** | AUC **`-0.50%`** | Test AUC **`-0.518%`**（GAUC **`-1.13%`**） | **跨数据惊人复现！** 无论万亿还是千万级，无参跨 Token 路由都是核心发动机。 |
| **PFFN → Shared FFN** | AUC **`-0.31%`** | Test AUC **`+0.085%`**（参数 `1.83M → 0.44M`） | **Scaling 边界洞察！** PFFN 把参数放大 $T=8$ 倍：万亿数据上靠 8 倍槽位吃满容量红利；千万级数据上 8 倍参数在长序列下更易过拟合，Shared FFN 反而起到强正则化作用。 |

---

## 七、超参数为什么这么设？（对照 `configs/kuairand_1k/model_config.yaml`）

一句话总纲：**数学整除约束（`T × 16`） + 单卡 24GB 显存甜点 + 10 组模型严格控制变量公平对比**。

| 超参数 | 设置值 | 设计依据（面试直接这么答） |
| --- | :---: | --- |
| **`embedding_dim`** | `16` | ① CTR 有 39 个字段 + 500 条历史（每条 9 维），维数过大（如 128）会导致拼接维度与显存爆炸；② `d=16` 时总 Embedding 已达 **`15.93M`（占总参 ~90%）**，再大极易在 928 万样本上加重 One-Epoch 过拟合；③ 16 是 FuxiCTR 基准默认口径且对齐 3090 Tensor Core，10 组模型统一固定保证公平对比。 |
| **`token_dim`** | `96`（无历史）<br>`128`（长序列） | 无参 `MultiHeadTokenMixer` 硬约束 **`token_dim % T == 0`**，统一设每头 `head_dim = 16`：`RankMixer_nohist`（`T=6`）→ `6×16=96`；`LongSeqRankMixer`（`T=8`）→ `8×16=128`（且能被 `num_heads=4` 整除）。 |
| **`num_layers` / `ffn_mult`** | `3` 层 / `2` 倍 | 深度对齐 `DCNv2`（3 层 Cross + 3 层 MLP）；PFFN 参数已放大 $T=8$ 倍，千万级数据下用 `ffn_mult=2`（而非 NLP 的 4）防过拟合。 |
| **`max_len` / `short` / `topk`** | `500` / `50` / `50` | `50` 对齐短序列 `DIN`，`500→50` 拉开 10 倍序列跨度验证两阶段检索，同时在单卡 3090 上保持 `16k–19.5k/s` 高吞吐。 |
| **`batch_size`** | `4096` / `2048` | 大 batch 稳定 CTR 高噪声梯度并吃满 GPU；`L=500` 时单条带 500 条历史视频，降到 `2048` 稳控 24GB 显存不 OOM。 |
| **`lr` / `emb_reg` / `patience` / `bf16`** | `1e-3` / `1e-5` / `2` / `bf16` | `Adam+1e-3` 经典稳健；`1e-5` 轻度正则稀疏表；`patience=2` 精准卡在 1–2 Epoch 最优峰早停；`bf16` 既提速又防 `TWIN` 的 `-1e9` 掩码在 FP16 下溢出。 |
