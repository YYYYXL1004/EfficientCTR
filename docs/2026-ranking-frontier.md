# 2025–2026 工业 CTR 精排前沿全景与融合架构设计（人话版）

> **这份文档解决两个问题**：
> 1. 帮你在 **2026 年底** 站在搜广推精排的最前沿（不只是停留在 2020 年的 SIM 或 2025 年的 RankMixer），面试被问“你平时看什么新论文、怎么看工业界精排趋势”时，能如数家珍。
> 2. 结合我们在 KuaiRand-1K 上**实机跑出来的真实痛点**，给出最适合写进简历、且能在单卡 3090 上打穿所有基线的 2026 级融合架构：**`UI-CrossMixFormer`**。

---

## 一、2025–2026 工业精排发生了哪 4 次大范式转移？

用一句话概括：**工业界已经从“各自堆孤立小模块（序列塔 + 交叉塔最后 concat）”，全面进化到「统一 Token 架构 + 非对称解耦加速（RLB）+ 显式/隐式融合 + Co-Scaling」**。

### 演进 1：Token Mixing 替代 Self-Attention，拉满 GPU 算力利用率（MFU）
- **RankMixer（字节，CIKM 2025，`arXiv:2507.15551`）**
  - **痛点**：传统精排（DLRM/DCN/DHEN）是从 CPU 时代继承下来的碎片小算子，在 GPU 上是 Memory-bound，MFU 只有 **4.5%**；而直接套 Transformer 的 Self-Attention 在异构推荐特征上点积失灵且显存爆炸。
  - **核心解法**：**Semantic Tokenization**（按语义分组投影成 $T$ 个 Token）+ **无参 Multi-head Token Mixing**（零开销发牌重排）+ **Per-Token FFN**（每个 Token 独立 FFN，配合 `einsum` 单次 batched GEMM 并行），把 MFU 从 4.5% 干到 **45%**，再用 ReLU Routing + DTSI Sparse-MoE 把 Dense 参数扩到 **1B** 而线上延迟不变（14.3ms）。
- **TokenMixer-Large（字节 AML，2026.02）**
  - RankMixer 的直接续作：提出 **Mixing-and-Reverting** 维度对齐、层间残差、辅助稳定损失和 **Sparse Per-Token MoE**，把精排模型在线扩到 **7B（离线 15B）** 参数。

### 演进 2：长序列从“两阶段粗捞”走向“线性端到端 + 请求级共享”
- **LONGER（字节，RecSys 2025，`arXiv:2505.04421`）**：引入 Global Token 稳定注意力、用轻量 InnerTransformer 做 Token Merge 压掉 $O(L^2)$ 复杂度，在超长序列上跑出工业级 Scaling Law。
- **STCA（*Make It Long, Keep It Fast*，字节 WWW 2026，`arXiv:2511.06077`）**：用线性复杂度的 **Stacked Target-to-History Cross-Attention（STCA）** + **Request-Level Batching（RLB）** 把抖音端到端序列干到 **10K** 长度。
- **TWIN-V2（快手，CIKM 2024，`arXiv:2407.16357`）**：离线层次聚类把用户生命周期长达 $10^5\sim10^6$ 条行为压缩成聚类中心，线上做聚类感知 Target Attention。
- **GenLI（阿里，2026.05）**：针对传统 GSU 只能“按当前候选死板捞历史”的局限，用生成式模块提前生成多分布用户潜在兴趣再 $O(1)$ 检索——**这和你的 SID 生成式推荐背景天然呼应！**

### 演进 3：打破“序列塔”与“特征交叉塔”割裂，走向 Unified Co-Scaling（字节 / 腾讯 / 阿里三家齐发力）
- **OneTrans / OneTrans-V2（WWW 2026，`arXiv:2510.26104` / 2026.09）**：用**单一 Transformer** 统一处理行为序列 Token（共享参数）和非序列特征 Token（独立参数），并用跨请求 KV Cache 降延迟。
- **MixFormer / UI-MixFormer（字节，KDD 2026，`arXiv:2602.14110`）**：
  - 指出“堆叠（`STCA → RankMixer`）”或“并联（`STCA ⊕ RankMixer`）”在有限算力下会互相抢预算（**Co-Scaling 困境**）。
  - 核心 Block = **Query Mixer**（Pre-RMSNorm + 无参 HeadMixing + Per-head SwiGLU）→ **Cross-Attention**（把 Query Mixer 产出的**全部 $N$ 个非序列头直接当作 Multi-Head Cross-Attention 的 $N$ 个 Query 头**去查行为序列，且每层有独立 `Per-layer SwiGLUFFN` 精炼序列）→ **Output Fusion**。
- **TokenFormer → TokenFormer V2（腾讯广告 / 微信视频号，2026.04 & 2026.11）**：
  - **TokenFormer（`arXiv:2604.13737`）**：发现把多域非序列特征和行为序列粗暴拼进同一个 Transformer 会触发 **序列崩塌传播（SCP）**——维度病态的非序列特征会把序列特征的表征方差拉塌。提出 **BFTS 注意力（Bottom-Full-Top-Sliding，底层全注意力做广域交互 + 高层收缩滑动窗口控开销）** 与 **NLIR（单侧非线性乘性交互表示）**。
  - **TokenFormer V2（`arXiv:2611.19074`）**：直指统一推荐里的 **「分辨率—复杂度困境」**——对超长历史做全局稠密注意力太贵，粗暴池化/摘要压缩又丢掉细粒度行为证据。提出 **解耦表示分辨率与交互密度**：全程保留每条行为的独立 Token（不池化丢弃），把稠密注意力局限在局部 Group 内，随层数加深做 **分层组合并（Hierarchical Group Merging）**，配合 **NS Fusion + Global Sync** 做轻量跨组通信，最后由 **Full-Resolution Readout** 让候选物料直接 Cross-Attention 检索全部分辨率事件。在 **TAAC 2026** 基准登顶且 **FLOPs 减少 5.1 倍**，微信视频号广告十亿参数线上 **GMV +2.33%**！
- **RankUp（腾讯广告，2026）**：专门剖析 RankMixer / MetaFormer 扩参时出现的 **有效秩崩塌（Effective Rank Collapse）** 问题，通过随机排列切分、多 Embedding 范式与全局 Token 维持深层高秩表征，全量落地微信视频号 / 公众号 / 朋友圈（GMV +2.12%～+4.81%）。
- **EST（阿里妈妈，KDD 2026）**：同样反对早期有损压缩长序列，用 **轻量交叉注意力（LCA）+ 内容稀疏注意力（CSA）** 在原始序列上统一建模并跑出幂律 Scaling（淘宝展示广告 RPM +3.27%、CTR +1.22%）。
- **HELIX（TikTok 电商，2026.08）& ReST（2026.09）& UI-MixFormer（KDD 2026 Section 3.4）**：
  - **2026 年最硬核的共同工程共识——解决“计算不对称”**：线上精排一次请求要拿 **1 个用户的历史**去同时打分 **500 个候选商品**！如果用户和候选一进第一层就混在一起算，500 个候选就得把用户历史重复算 500 遍！
  - **统一解法（单向掩码解耦 + Request-Level Batching）**：把头拆成 **用户头 $N_U$** 和 **物品头 $N_I$**，在 `HeadMixing` 中用掩码矩阵 $\mathcal{M}$ 彻底屏蔽 `Item → User` 的信息回流（只允许 `User/Seq → Item` 单向流动）。于是**用户侧 Token Mixing + 长序列编码 + 序列投影在整个请求内只算 1 次并跨 500 个候选复用**，实测提速 **30%～34% 且 AUC 几乎无损**！

### 演进 4：显式乘性交叉与 Token Mixing 的强强联合（中小规模数据破局关键！）
- **UniDot（TAAC × KDD Cup 2026 工业赛道亚军，2026.08）**：
  - 深刻指出：**FM 的 Embedding 内积** 和 **Attention 的 Q·K 点积** 本质是同一种点积交互原语。
  - 在并行的 **Token-Mixing 总线** + **序列检索总线** 之外，专门加了一条显式 **「FM / 乘性交叉高速路（FM Highway）」** 直连分类头——既保住了 Token Mixing 的高吞吐和强隐式表达，又在千万级/稀疏特征场景下拿回了显式乘性交叉的超强泛化力！

---

## 二、2026 主流前沿架构一图速查（面试直接按这张表对比）

| 论文 | 年份 / 机构 | 核心解决什么痛点 | 核心机制 | 计算/延迟或业务亮点 |
| --- | --- | --- | --- | --- |
| **RankMixer** | 2025 / 字节 | 精排 GPU 利用率（MFU）低、难扩参 | 无参 Multi-head Token Mixing + Per-Token FFN | 融合 batched GEMM，MFU 4.5%→45% |
| **TokenMixer-Large** | 2026 / 字节 | RankMixer 扩到 10B 级的维度与梯度稳定性 | Mixing-and-Reverting + Sparse Per-Token MoE | 稀疏激活控推理算力 |
| **MixFormer / UI-MixFormer** | 2026 / 字节 | 序列与非序列 Co-Scaling 抢算力 + 浅层融合 | Query Mixer 全头直接做 Cross-Attn + Per-layer SwiGLU | **用户-物品单向掩码解耦（RLB 提速 34%）** |
| **TokenFormer** | 2026.04 / 腾讯广告 | 多域特征与序列硬拼引发序列崩塌传播（SCP） | BFTS 注意力（底全顶滑）+ NLIR 非线性乘性表示 | 微信视频号广告显著涨 AUC |
| **TokenFormer V2** | 2026.11 / 腾讯广告 | 超长历史的“分辨率—复杂度困境” | 保留全分辨率 Token + 局部分组 + 分层合并 + 全分辨率读出 | **TAAC 2026 最优且省 5.1× FLOPs；视频号 GMV +2.33%** |
| **RankUp** | 2026 / 腾讯广告 | 精排扩参时的有效秩崩塌（Embedding Collapse） | 随机排列切分 + 多 Embedding + 全局 Token 保高秩 | 落地视频号/朋友圈/公众号，GMV +2.12%～4.81% |
| **OneTrans / EST** | 2026 / 阿里等 | 早期压缩丢信息、序列与非序列割裂 | 单一 Transformer 统一异构 Token / LCA + CSA 稀疏注意力 | 跨请求 KV Cache；淘宝广告 RPM +3.27% |
| **InterFormer / WHALE** | 2025–2026 / Meta | 非序列塔（Wukong）与序列塔（HSTU）单向割裂 | 双向交错信息流 / 逐层融合 Wukong 与 HSTU（RecSys'26） | Meta 广告全量部署，配套 ULTRA-HSTU 稀疏加速 |
| **MTGR** | 2025 / 美团 | 多业务生成式推荐扩参与 QPS 约束、跷跷板效应 | 工业级统一生成式推荐与精排架构 | 美团多业务高 QPS 线上落地 |
| **TWIN-V2 / OneRec** | 2024–2025 / 快手 | 生命周期十万级行为建模 & 漏斗级联目标割裂 | 离线层次聚类检索 / 端到端生成式推荐 | 打破传统召回-精排割裂 |
| **HELIX / ReST** | 2026 / TikTok 等 | 混合污染 + 1 用户对多候选计算不对称 | 严格单向信息流（纯净序列状态 → 候选 Token） | Compute-once, Decode-many-times |
| **UniDot** | 2026 / TAAC×KDD Cup | 纯 Token Mixing 缺显式低阶乘性交互 | 并行 Mixing 总线 + 序列总线 + **显式 FM Highway** | 稀疏精排小/中规模数据泛化极强 |

---

## 三、结合本项目 10 组实测的 2026 级延伸方案：`UI-CrossMixFormer`（后续进阶备选）

### 1. 我们在 KuaiRand-1K（928 万训练样本）全量实测看到了什么？
- 无历史对照组里，**`RankMixer_nohist`** 以仅 **1/3 稠密参数**（`0.73M vs 2.33M`）拿下全场最优 **Test AUC `0.7848` / GAUC `0.6737` / LogLoss `0.5355`**，全面超过 `DCNv2_nohist`（`0.7837`）；
- 同等 `L=500 → Top-50` 长序列基准下，**`LongSeqRankMixer_L500`**（`0.7815`）已显著击败 `TWIN_L500`（`0.7770`，**`+4.49‰`**）、`SIM_L500`（`0.7809`）和 `DIN_L50`（`0.7809`）；
- 消融证实移除 Token Mixing 导致 Test AUC 骤降 **`-5.18‰`**（GAUC **`-11.29‰`**），同时对照实验定位了在千万级冷启动数据上**长序列反传共享 `video_id` Embedding 加重 One-Epoch Overfitting** 的真实根因。
- *(注：当前已完成的 10 组实验已足够日常实习投递；下方 `UI-CrossMixFormer` 仅作为面试聊“如果给你更多时间你会怎么继续改进”的加分设计思路，**未实现前绝不写进简历成果**。)*

### 2. `UI-CrossMixFormer` 四大融合模块（每块都有 2026 论文背书）

1. **Pre-RMSNorm + 解耦 Query Mixer（源自 MixFormer KDD'26 + HELIX 2026.08）**
   - 把非序列语义头拆为 **用户-场景头（$N_U = 4$）** 和 **候选物品头（$N_I = 4$）**；
   - 在无参 `HeadMixing` 上施加单向解耦掩码 $\mathcal{M}$：允许 `User → Item` 单向交互，禁止 `Item` 信息污染 `User` 头；
   - FFN 升级为基于 `torch.einsum` 并行化的 **Per-Head SwiGLUFFN**。
2. **TWIN 粗检 + MixFormer 全头交替 Cross-Attention（源自 TWIN + MixFormer KDD'26）**
   - 先用一致性 GSU 从 `L=500/1000` 极速筛出 `Top-50` 行为，并**对长序列侧增加 Embedding 梯度缩放 / 序列 Feature Dropout** 专门抑制长序列过拟合；
   - Query Mixer 输出的**全部 8 个高阶头直接作为 Cross-Attention 的 8 个头**（其中 4 个用户头查序列的结果可跨候选复用！），每层配有独立的序列 SwiGLU 精炼，再接 Per-Head SwiGLU Output Fusion。
3. **显式乘性交叉高速路（源自 UniDot 2026.08 + DCNv2）**
   - 并联一条轻量 **低秩显式乘性交叉高速路（Low-Rank CrossNet / FM Highway）**，把 Token Mixing 的高 MFU 语义交互与显式乘性交互的强泛化力合二为一，目标在 KuaiRand-1K 上全面反超 `DCNv2_nohist`、`DIN`、`SIM`、`TWIN`、`RankMixer`。
4. **3090 真实 Request-Level Batching（RLB）推理加速实测**
   - 专门编写 `scripts/benchmark_latency.py`，在 RTX 3090 上模拟真实线上精排请求（**1 个用户 × 128 / 256 / 512 个候选视频**），对比「未解耦 MixFormer」与「`UI-CrossMixFormer`（开启用户侧与序列侧请求级缓存复用）」的真实 P50/P95 时延，用硬核实测数据收官！

---

## 四、已下载至 `docs/papers/` 的推荐精读清单（按优先级排序）

> 建议阅读顺序：**先看图和第 3 节方法公式，不要从头逐字翻译全文！**

1. **必看核心（与代码 1:1 对照）**：
   - `RankMixer-2507.15551v3.pdf`（重点看 Fig. 1 与 3.1–3.3 节）
   - `MixFormer-2602.14110v2.pdf`（重点看 Fig. 1、Fig. 2 与 3.2–3.4 节）
2. **经典基线速览（看懂摘要 + 1 个核心公式即可）**：
   - `DCNv2-2008.13535.pdf`
   - `DIN-1706.06978.pdf`
   - `SIM-2006.05639.pdf`
   - `TWIN-2302.02352.pdf`
3. **2025–2026 前沿拓宽视野（看摘要 + 结构图，供面试吹水加分）**：
   - `LONGER-2505.04421.pdf`、`OneTrans-2510.26104.pdf`、`STCA-2511.06077.pdf`、`TokenMixer-Large-2602.06563.pdf`、`UniDot-2608.16797.pdf`、`ReST-2609.01240.pdf`、`HELIX-2609.37183.pdf`
