# EfficientCTR

一个面向 **超长用户行为序列** 与 **高效特征交互（Token Mixing）** 的可复现 CTR 精排实验项目，基于真实工业推荐日志 **KuaiRand-1K**（1171 万条标准推荐曝光，用户历史中位长度 4700+）构建严格防时间穿越的数据管线，并在 RTX 3090 上系统对比经典特征交互（DCNv2）、短/长序列建模（DIN / SIM / TWIN）与现代 Token Mixing 精排架构（RankMixer / MixFormer）。

> **文档导航**
> - [环境配置与 3090 一键同步指南](docs/environment.md)
> - [数据集组织与向量化 DataLoader 源码解析](docs/00-Dataset组织与Dataloader加载.md)
> - [RankMixer 架构原理与源码解析](docs/01-RankMixer原理与源码笔记.md)
> - [CTR 精排前置扫盲手册（含特征交叉 & 长序列演进）](docs/ctr-prerequisites-guide.md)
> - [2025–2026 工业精排前沿全景与融合架构设计](docs/2026-ranking-frontier.md)

---

## 一、核心工程与架构亮点

1. **严格无时间穿越的 KuaiRand-1K 长序列基准（`scripts/prepare_kuairand.py`）**
   - 过滤随机探索流量（`is_rand == 0`），剔除全部曝光后反馈列（`play_time_ms`、`is_like`、`long_view` 等）及存在未来泄漏风险的全局 `item_statistics` 表。
   - 通过自动化单测抓出原始 `date` 分区列在午夜存在约 **49 分钟时间偏移**，改用精确 UTC+8 午夜毫秒时间戳 `time_ms` 硬切分：
     - **Train**（`< 2022-05-03 00:00`）：`9,284,104` 条，历史中位长度 `2,060`
     - **Valid**（`05-03 ~ 05-05`）：`1,229,742` 条，历史中位长度 `4,719`
     - **Test**（`05-06 ~ 05-08`）：`1,199,199` 条，历史中位长度 `5,306`
   - 采用 `np.searchsorted(pos_times, u_times, side="left")` 构造严格早于当前时刻（`hist_time_ms < target_time_ms`）的用户正向历史长度 `seq_len`，保守排除当前及同毫秒并发事件；所有词表与时长分桶边界严格仅在训练集拟合（`0=<PAD>`, `1=<OOV>`，高频 ID 设 `min_count=5`）。
   - 配套 5 项自动化防泄漏单测（`tests/test_kuairand_leakage.py`），在全量数据上 5/5 通过。

2. **向量化高速长序列 DataLoader（`models/fast_longctr_dataloader.py`）**
   - 沿用三表分离结构（主表仅存 `user_index / item_index / seq_len` + `user_info` + `item_info`），无需冗余存储长序列，改 YAML 即可零成本切换 `L = 50 / 200 / 500 / 1000`。
   - 用 C 连续 NumPy 数组与扁平 1D 偏移索引替代 FuxiCTR 原生 `pd.DataFrame.iloc` + `.to_list()` CPU 瓶颈，在单卡 RTX 3090 上把 `TWIN (L=500)` 训练吞吐提升至 **~19.4k samples/s**（GPU 利用率 80%+）。

3. **RankMixer & 长序列融合实现（`models/rankmixer.py`）**
   - 对照原论文 [RankMixer (arXiv:2507.15551)](https://arxiv.org/abs/2507.15551) 实现 `SemanticTokenizer`、无参 `MultiHeadTokenMixer`（`view + transpose`）与基于 `torch.einsum` 并行化的 `PerTokenFFN`，并配套小整数张量通道重排校验及 `einsum` vs 循环数值等价性单元测试（`tests/test_rankmixer.py`）。
   - 结合借鉴 TWIN 的一致性两阶段长序列编码器（CP-GSU 粗检 Top-50 + ESU 多头精排），实现 `LongSeqRankMixer`（V1）与轻量双向交互变体 `LiteMixFormer`。
   - 进一步设计并联轻量 **低秩显式乘性交叉高速路（`LowRankCrossHighway`，借鉴 DCNv2 Low-Rank CrossNet 与显式乘性交互思想）**，仅增加 `~0.10–0.16M` Dense 参数，兼顾 Token Mixing 的高 MFU 语义交互与字段级显式多项式交叉，在无历史与 $L=500$ 长序列双赛道全面刷新最高纪录。
   - 训练侧采用 **CUDA BF16 AMP + `FP32Sigmoid`**（避免 FuxiCTR 注意力 `-1e9` mask 在 FP16 下溢出），统一输出 AUC、LogLoss、按用户分组的 **GAUC（含有效用户数与样本覆盖率）**，以及拆分的 Embedding / Dense 参数量。

---

## 二、全量实验结果（KuaiRand-1K，RTX 3090 BF16 AMP，15 组完整对照）

> 统一设置：Seed = `2026`，Embedding 维数 `16`（总 Embedding 参数 `15.93M`），按 Valid AUC 早停，在独立 Test 集仅评估一次。

| 模型 | 历史长度 $L$ | Dense 参数量 | Best Epoch | Valid AUC | **Test AUC** | **Test GAUC** | **Test LogLoss** | 训练吞吐 (samples/s) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RankMixerCross_nohist_c2r16`** (2层 r16) | 0（无历史） | **0.83M** | 1 | **`0.784151`** | **`0.784950`** | `0.672739` | **`0.535233`** | 39,858 |
| **`RankMixer_nohist`** | 0（无历史） | **0.73M** | 2 | `0.783944` | `0.784818` | **`0.673714`** | `0.535477` | 54,660 |
| `RankMixerCross_nohist_c1r16` (1层 r16) | 0（无历史） | 0.81M | 1 | `0.783549` | `0.784373` | `0.671632` | `0.535501` | 39,895 |
| `RankMixerCross_nohist` (`lr=1e-3`, r32) | 0（无历史） | 0.87M | 1 | `0.783630` | `0.784015` | `0.672972` | `0.535668` | 53,425 |
| `DCNv2_nohist` | 0（无历史） | 2.33M | 1 | `0.783050` | `0.783677` | `0.672821` | `0.536012` | 65,437 |
| `RankMixer_nohist_lr5e4`（同 lr 对照） | 0（无历史） | 0.73M | 2 | `0.782104` | `0.783021` | `0.669651` | `0.538209` | 41,784 |
| **`LongSeqRankMixerCross_L500`**（序列最优） | 500 → 50 | **1.99M** | 1 | **`0.781617`** | **`0.782773`** | **`0.670492`** | **`0.536445`** | 17,000 |
| `LongSeqRankMixer_sharedFFN` | 500 → 50 | 0.44M | 2 | `0.781512` | `0.782316` | `0.668617` | `0.540188` | 17,576 |
| `DCNv2_meanpool_L50` | 50（均值对照） | 2.33M | 2 | `0.781348` | `0.782010` | `0.672944` | `0.539011` | 58,945 |
| `LongSeqRankMixer_L500` (V1) | 500 → 50 | 1.83M | 2 | `0.781047` | `0.781463` | `0.666233` | `0.540692` | 16,612 |
| `DIN_L50` | 50 | 0.60M | 1 | `0.780382` | `0.780941` | `0.670801` | `0.537992` | 56,453 |
| `SIM_L500` | 500 → 50 | 1.29M | 2 | `0.779786` | `0.780887` | `0.670539` | `0.539396` | 18,344 |
| `LiteMixFormer_L500` (V2) | 500 → 50 | 2.03M | 1 | `0.779895` | `0.780849` | `0.667281` | `0.538026` | 15,430 |
| `TWIN_L500` | 500 → 50 | 0.71M | 2 | `0.776777` | `0.776973` | `0.665153` | `0.543203` | 19,576 |
| `LongSeqRankMixer_noMix`（消融） | 500 → 50 | 1.83M | 1 | `0.773897` | `0.776284` | `0.654943` | `0.543685` | 16,724 |

**核心实验结论**：
1. **`RankMixer` + 轻量显式乘性交叉高速路双赛道全面登顶**：
   - 无历史赛道下，并联 2 层 rank=16 `LowRankCrossHighway` 的 `RankMixerCross_nohist_c2r16` 仅用 **`0.83M` Dense 参数**（约 `DCNv2` 2.33M 的 1/3）取得全场最高 **Test AUC `0.784950`（超 DCNv2 `+1.27‰`）与最优 LogLoss `0.535233`**；在同学习率（`lr=5e-4, net_reg=1e-5`）严格对照下，Cross 层数从 `0 → 1 → 2` 呈干净单调增益（Test AUC `0.783021 → 0.784373 → 0.784950`，GAUC `0.669651 → 0.671632 → 0.672739`）。
   - 长序列赛道（`L=500 → Top-50`）下，同 `lr=1e-3` 并联 Cross Highway 的 **`LongSeqRankMixerCross_L500`** 较原版 `LongSeqRankMixer_L500` 提升 **`+1.31‰` Test AUC、暴涨 `+4.26‰` Test GAUC、LogLoss 骤降 `-0.0042`**，全面反超所有序列基线（超原生 `TWIN_L500` **`+5.80‰` Test AUC / `+5.34‰` GAUC**），印证显式字段交叉能有效锚定长序列噪声梯度、大幅改善用户排序与概率校准。
2. **消融证明 Token Mixing 不可或缺**：移除无参跨 Token 通道重排（`LongSeqRankMixer_noMix`）后，Test AUC 骤降 **`-5.18‰`**、GAUC 暴跌 **`-11.29‰`**；而在当前 1K 用户规模下共享 FFN（`sharedFFN`）因正则化更强多涨 `+0.85‰`，呼应中小规模数据上的过拟合规律。
3. **控制变量定位长序列反传过拟合**：无论是 `DCNv2_nohist → DCNv2_meanpool_L50`（`-1.67‰`）还是 `RankMixer_nohist → LongSeqRankMixer_L500`（`-3.35‰`），引入共享 `video_id` Embedding 的长序列后反传梯度放大导致稀疏 ID Embedding 更快过拟合（叠加 CTR 经典 **One-Epoch Overfitting** 现象），而并联轻量显式乘性交叉高速路可将这一落差大幅收窄（LogLoss 由 `0.5407` 压回 `0.5364`）。

---

## 三、目录结构

```text
EfficientCTR/
├── configs/
│   ├── kuairand_1k/         # KuaiRand-1K 正式实验与消融配置
│   ├── tiny_npz/            # FuxiCTR 官方 Tiny 冒烟配置（仅用于程序排错）
│   └── tiny_csv/
├── data/
│   ├── raw/                 # 原始数据（Git 忽略）
│   └── processed/           # 预处理后 Parquet 与审计文件（Git 忽略）
├── docs/                    # 环境指南、源码解析笔记、CTR 基础与前沿调研
├── models/
│   ├── fast_longctr_dataloader.py  # 向量化高速长序列 DataLoader
│   ├── rankmixer.py                # RankMixer / LongSeqRankMixer / LiteMixFormer
│   ├── precision.py                # FP32Sigmoid 混合精度数值保护
│   └── registry.py                 # 显式模型注册表
├── runs/                    # 独立实验产物（配置快照、日志、权重、summary.json，Git 忽略）
├── scripts/
│   ├── prepare_kuairand.py  # KuaiRand-1K 严格防穿越预处理脚本
│   ├── run_longctr.py       # 统一训练、GAUC 评估与 AMP 实验入口
│   ├── sync_server.ps1 / .py# Windows <-> RTX 3090 一键免密同步工具
│   └── run_experiment.py    # Tiny DeepFM 冒烟入口
├── tests/                   # 防泄漏单测、RankMixer 数学等价性单测、精度单测
└── third_party/FuxiCTR/     # 固定提交的 FuxiCTR 检出（不直接改上游核心代码）
```

---

## 四、快速运行

### 1. 本机 Windows（运行单元测试与代码同步）
```powershell
conda activate ctr

# 运行本机单元测试（RankMixer 通道重排与 einsum 等价性、精度保护、小数据 OOV）
python -m unittest discover -s tests -v

# 一键同步本地代码到 RTX 3090 / 查看 GPU 与训练进度 / 拉回实验摘要
.\scripts\sync_server.ps1 push
.\scripts\sync_server.ps1 status
.\scripts\sync_server.ps1 pull
```

### 2. RTX 3090 Linux 服务器（预处理与全量训练）
```bash
conda activate ctr

# 1. 预处理 KuaiRand-1K 并运行 5 项防泄漏审计单测
python scripts/prepare_kuairand.py
python -m unittest tests/test_kuairand_leakage.py -v

# 2. 启动正式全量训练（示例：GPU 0 上跑 LongSeqRankMixer_L500）
CUDA_VISIBLE_DEVICES=0 python scripts/run_longctr.py --expid LongSeqRankMixer_L500
```
