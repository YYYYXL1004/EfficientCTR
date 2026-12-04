# 搜广推 CTR 精排前置扫盲手册（给做过 SID 生成式推荐的你）

> **怎么用这份文档？**
> - 你已经懂 **Transformer、Embedding、Attention、SID 生成式推荐**，所以这份文档跳过基础深度学习废话，专门用**大白话 + 最少必要公式 + 面试官最爱追问的点**，把你没看过的前置经典论文（LR/FM/DeepFM/DCNv2/DIN/DIEN/SIM/TWIN/RankMixer/MixFormer）一次性打通。
> - 遇到面试官追问“你为什么选这个模型、和 xxx 比有什么区别”，直接翻这里对应小节就行。

---

## 第 0 节：从你熟悉的 SID 生成式推荐，一眼看懂 CTR 精排

### 1. 整个工业推荐漏斗里，你在哪里？

```text
千万级视频池
   │
   ├─ 召回（Recall）：挑出几千个候选   <── 双塔 / 协同过滤 / 你熟悉的 SID 生成式推荐（TIGER / OneRec）
   ├─ 粗排（Pre-Rank）：筛到几百个     <── 轻量双塔 / 小型交互模型
   ├─ 精排（Ranking / CTR）：核心打分  <── ★ 本项目主战场（DCNv2 / DIN / SIM / TWIN / RankMixer / MixFormer）
   └─ 重排（Re-Rank）：多样性/生态打散  <── DPP / Listwise Transformer
```

- **SID 生成式推荐 vs CTR 精排的核心区别**：
  - **SID 生成式推荐**：输入用户历史物品的 Semantic ID 序列，让 Transformer 自回归生成“下一个可能喜欢的物品 SID”。
  - **CTR 精排**：候选集已经给你摆好了（比如 500 个视频），精排模型要同时吃下**几十个高度异构的字段**（用户画像 + 候选视频属性 + 当前曝光场景 + 用户历史点击长序列），给每个候选精准吐出一个 **0～1 的点击概率 $\hat{y}$**，最后按 `pCTR × 出价/业务价值` 排序。

### 2. 精排 10 年演进，全围着“两条主线 + 一个融合趋势”转

1. **主线 A（多域特征交叉）**：几十个不同字段（如 `男性 × 深夜 × 球鞋视频`）怎么高效组合？
   `LR → FM → DeepFM → DCN → DCNv2 → RankMixer`
2. **主线 B（用户行为序列）**：怎么把用户历史点过的 50～10000 条视频，针对当前候选提炼出此刻的兴趣？
   `MeanPool → DIN → DIEN → SIM → TWIN`
3. **2025–2026 融合与 Scaling 趋势**：打破“序列塔 + 特征交叉塔各自算完最后粗暴 concat”的割裂，且让精排也能像大模型一样**堆参数就能持续涨点（Scaling Law）** → `Wukong / HSTU / RankMixer / MixFormer`（也是咱们 `LongSeqRankMixer` 与 `LiteMixFormer` 的发力点）。

---

## 第 1 节：主线 A —— 特征交叉演进（LR → FM → DeepFM → DCNv2 → RankMixer）

### 1.1 LR 与 FM（Factorization Machines，2010）

先把公式里的符号落到一条真实样本上，一秒就看懂！

**举个具体例子**：假设某次曝光的样本是「**男生 + 看到球鞋视频**」。在传统 CTR 模型里，先把所有离散特征做 One-Hot 编码，拼成一条 `0/1` 向量 $x$：
- $x_1 = 1$（命中“性别=男”），$x_2 = 0$（没命中“性别=女”）
- $x_3 = 1$（命中“类目=球鞋”），$x_4 = 0$（没命中“类目=美妆”）
- 也就是说，**$x_i$ 就是第 $i$ 个特征有没有出现**（出现就是 `1`，没出现就是 `0`；如果是数值特征就是具体数值）。

---

- **1. LR（逻辑回归）在干啥？为什么不够用？**
  $$\hat{y} = \sigma\left(w_0 + \sum_{i=1}^{F} w_i x_i\right)$$
  把每个符号翻译成人话：
  - **$w_0$（全局底分 / 偏置）**：不管谁看什么视频，平台大盘的基础点击倾向（比如大盘点击率偏低，$w_0$ 就是一个负数底分）。
  - **$w_i$（单个特征的加分/扣分）**：第 $i$ 个特征自己的权重，比如 $w_1$ 是“男生”的基础分，$w_3$ 是“球鞋”的基础分。
  - **$\sigma(\cdot)$（Sigmoid）**：把最后加出来的总分压到 `0～1` 之间变成点击概率。
  - **带进上面例子算一下**：只有 $x_1=1, x_3=1$ 生效，所以总分就是 $w_0 + w_1 + w_3$。
  - **LR 的致命痛点**：它只是把单个特征的分数**简单相加**，**完全不懂特征组合（1+1>2 的化学反应）**！如果想知道“男生 × 球鞋”的专属加分，必须硬加一个二阶组合项 $w_{ij} x_i x_j$（只有 $x_i=1$ 且 $x_j=1$ **同时出现**时才加上组合分 $w_{ij}$）。
  - **为什么不能直接硬学 $w_{ij}$？** 假设有 10 万个特征，两两组合的 $w_{ij}$ 高达 **50 亿个**！而且绝大部分组合（比如“用户张三 × 球鞋 B”）在训练集里**一次都没同时出现过（$x_i x_j$ 永远是 0）**，梯度永远为 0，对应的 $w_{ij}$ 根本学不出来！

- **2. FM 的天才解法：$\langle v_i, v_j \rangle x_i x_j$ 到底在干啥？**
  $$\hat{y}_{\text{FM}} = w_0 + \sum_{i=1}^{F} w_i x_i + \sum_{i=1}^{F}\sum_{j=i+1}^{F} \langle v_i, v_j \rangle x_i x_j$$
  FM 不再给每对特征硬背一个孤立的标量 $w_{ij}$，而是**给每个特征 $i$ 分配一个 $D$ 维隐向量 $v_i \in \mathbb{R}^D$**（其实就是今天深度学习里的 **Embedding**！），把原本的组合分 $w_{ij}$ 替换成两个向量的内积 $\langle v_i, v_j \rangle$：
  - **$x_i x_j$ 是“开关”**：只有特征 $i$ 和特征 $j$ **同时命中**（如“男生”$x_1=1$ 且“球鞋”$x_3=1$）时，$x_1 x_3 = 1$ 开关闭合；只要有一个没命中，乘积就是 `0`，直接跳过。
  - **$\langle v_i, v_j \rangle$ 是“化学反应分”**：两个特征向量 $v_i$ 和 $v_j$ 的点积（方向越接近、点积越大，代表这两个特征越搭）。
  - **为什么这样就能解“训练集没同时出现过”的死局？**
    哪怕训练集里“**用户张三**”和“**球鞋 B**”从来没同框过，但只要张三点过篮球（$v_{\text{张三}}$ 被拉向了体育方向），球鞋 B 被其他篮球迷点过（$v_{\text{球鞋B}}$ 也被拉向了体育方向），到了预测时两人第一次见面，开关 $x_i x_j = 1$ 闭合，一算点积 $\langle v_{\text{张三}}, v_{\text{球鞋B}} \rangle$ 照样能给出高分！

- **3. 【面试手撕必考】FM 二阶项怎么从 $O(F^2 D)$ 化简到 $O(FD)$？**
  先弄清符号：$v_i = (v_{i,1}, v_{i,2}, \dots, v_{i,D})$ 是第 $i$ 个特征的 $D$ 维向量，**$v_{i,k}$ 就是向量 $v_i$ 的第 $k$ 个分量（一个普通实数）**。所以内积展开是 $\langle v_i, v_j \rangle = \sum_{k=1}^{D} v_{i,k} v_{j,k}$。

  **4 步推导（一步不跳，看清 $j$ 怎么消失的）**：
  1. **展开内积，把维度求和 $\sum_{k=1}^{D}$ 提到最外层**：
     $$\sum_{i=1}^{F}\sum_{j=i+1}^{F} \langle v_i, v_j \rangle x_i x_j = \sum_{k=1}^{D} \left( \sum_{i=1}^{F}\sum_{j=i+1}^{F} (v_{i,k} x_i)(v_{j,k} x_j) \right)$$
  2. **换元**：固定某一维 $k$，记 $a_i = v_{i,k} x_i$（普通实数），括号里就是在算所有两两乘积之和 $a_1 a_2 + a_1 a_3 + \dots + a_{F-1} a_F$。
  3. **套初中完全平方公式，彻底消掉 $j$**：
     因为 $(a_1 + \dots + a_F)^2 = (a_1^2 + \dots + a_F^2) + 2\sum_{i<j} a_i a_j$，移项除以 2 得：
     $$\sum_{i=1}^{F}\sum_{j=i+1}^{F} a_i a_j = \frac{1}{2} \left[ \left(\sum_{i=1}^{F} a_i\right)^2 - \sum_{i=1}^{F} a_i^2 \right]$$
     （注意右边**只剩单层循环 $i$，$j$ 已经完全被“先求和再平方”吞掉了**！）
  4. **把 $a_i = v_{i,k} x_i$ 代回，并对 $k=1 \dots D$ 求和**：
     $$\sum_{i=1}^{F}\sum_{j=i+1}^{F} \langle v_i, v_j \rangle x_i x_j = \frac{1}{2} \sum_{k=1}^{D} \left[ \left(\sum_{i=1}^{F} v_{i,k} x_i\right)^2 - \sum_{i=1}^{F} v_{i,k}^2 x_i^2 \right]$$

  - **复杂度怎么一眼看出来？（数循环层数）**：
    - **化简前 $O(F^2 D)$**：3 层循环——枚举 $i$（$F$ 次）× 枚举 $j$（约 $F/2$ 次）× 算 $D$ 维点积（$D$ 次乘法）$\Rightarrow \frac{F(F-1)}{2} \cdot D = O(F^2 D)$。
    - **化简后 $O(FD)$**：没有 $j$ 了，只剩 2 层循环——枚举维度 $k$（$D$ 次）× 扫一遍特征 $i$ 算“和的平方”与“平方的和”（$2F$ 次）$\Rightarrow O(FD)$。
  - **3 行手算验证**：设 3 个命中的特征（$x_1=x_2=x_3=1$）向量分别为 `v1=(1,2), v2=(3,4), v3=(1,0)`（这里 $F=3, D=2$，例如 $v_{1,1}=1, v_{1,2}=2$）：
    - 暴力两两内积：`v1·v2=11, v1·v3=1, v2·v3=3`，总和 = **`15`**。
    - 化简公式：先按维求和 `v1+v2+v3=(5,6)`，各维平方相加 `25+36=61`；各自平方再加 `(1+4)+(9+16)+(1+0)=31`；`(61-31)/2` = **`15`**！
  - **PyTorch 3 行手撕 FM 二阶层**（`.sum(dim=k)` = 压扁第 `k` 维求和，`dim=1` 对应 $\sum_{i=1}^{F}$，`dim=-1` 对应 $\sum_{k=1}^{D}$）：
    ```python
    # x_emb: [B, F, D]（每个样本 F 个命中特征的 D 维向量，例如 [1, 3, 2]）
    sum_sq = x_emb.sum(dim=1).pow(2)                           # 沿 F 维竖着求和再平方 -> [B, D]
    sq_sum = x_emb.pow(2).sum(dim=1)                           # 先平方再沿 F 维求和   -> [B, D]
    fm_2nd = 0.5 * (sum_sq - sq_sum).sum(dim=-1, keepdim=True) # 减完除2，沿 D 维求和  -> [B, 1]
    ```
    > **⚠️ 为什么必须加 `keepdim=True`？** 不加的话形状会变成一维 `[B]`；后面和 MLP 输出 `[B, 1]` 相加时，PyTorch 会静默触发广播 `[B, 1] + [B] -> [B, B]`（不报错但算成一个 `2048×2048` 的错误大矩阵！）。

---

### 1.2 DeepFM（华为，IJCAI 2017）

- **解决什么问题**：FM 只能显式算到 **2 阶交叉**（两两相乘），学不了 3 阶及更复杂的非线性关系；Google 的 **Wide & Deep（2016）** 虽然把 Wide 侧（LR + 手工交叉，负责“记忆”高频强规则）和 Deep 侧（Embedding + MLP，负责“泛化”未见组合）并联了，但 Wide 侧依然要人工拼交叉特征。
- **做法（两条路共用同一份 Embedding）**：
  所有特征先查表得到同一份 Embedding `[B, F, D]`，然后兵分两路，最后把两路各自的打分 `[B, 1]` 直接相加过 Sigmoid：
  ```text
                       ┌──► FM 侧（一阶线性 + 2阶内积）──────► y_FM  [B, 1] ──┐
  特征 Embedding [B,F,D]                                                       ├──► 相加 + Sigmoid ──► pCTR
                       └──► 展平 [B, F*D] ──► 多层 MLP ──────► y_MLP [B, 1] ──┘
  ```
  $$\hat{y} = \sigma\left( y_{\text{FM}} + y_{\text{MLP}} \right)$$
  - **显式 vs 隐式交叉的区别**：FM 直接拿向量相乘算 2 阶叫**显式交叉**（白纸黑字乘出来）；MLP 靠非线性激活函数多层叠加去“硬凑”高阶关系叫**隐式交叉**。
  - **多层 MLP 的 PyTorch 标准写法**（注意：必须夹非线性激活函数 `ReLU/GELU`，否则多层纯 `Linear` 乘起来等价于单层线性层；最后输出层不加激活和 Dropout）：
    ```python
    # 输入展平向量 [B, F*D] -> 输出标量 logit [B, 1]
    mlp = nn.Sequential(
        nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(256, 128),    nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(128, 1),      # 输出层直出 logit [B, 1]，和 y_FM 相加后再统一过 Sigmoid
    )
    ```
- **遗留痛点**：显式交互依然止步于 **2 阶**，3 阶以上全指望普通 MLP 瞎摸索。

---

### 1.3 DCN & DCNv2（Deep & Cross Network，Google，WWW 2021）—— 工业界常青树基线

- **先认全名**：**DCN = Deep & Cross Network**，由两条分支组成：
  - **Cross 分支（简称 CrossNet）**：由多层 **Cross Layer** 叠成，专门负责显式算“特征 × 特征”高阶乘积（就是下面要讲的主角，用来替代 DeepFM 里只能算到 2 阶的 FM）；
  - **Deep 分支**：就是普通的**多层 MLP**，负责隐式非线性拟合。
- **CrossNet 到底想干什么？（一句话核心目的）**
  我们想让模型自动算出 **2 阶、3 阶、4 阶特征乘积**（如 `男生 × 球鞋`、`男生 × 球鞋 × 深夜`）。但普通 MLP 只有线性加法 + ReLU，**没有“特征 × 特征”的乘法操作**，硬凑乘法效率极低。
  所以 DCN 设计了专门做特征相乘的 **Cross Layer**，把 $L$ 层 Cross Layer 叠起来就成了 **CrossNet**：**每过 1 层，就把上一层结果再乘一次最原始的输入向量 $x_0$**（1 阶 × 1 阶 = 2 阶；2 阶 × 1 阶 = 3 阶；叠 $L$ 层自动得到最高 **$L+1$ 阶**！）。

- **先看 DCNv2（2021）公式，拿具体数字手算一遍就秒懂**：
  $$x_{l+1} = x_0 \odot (W_l x_l + b_l) + x_l$$
  其中 $x_0$ 是所有特征 Embedding 拼成的原始长向量（如咱们 KuaiRand 上 `39 × 16 = 624` 维），$\odot$ 是两个等长向量**逐元素对应相乘**。

  **假设只有 2 个特征 $x_0 = \begin{bmatrix} a \\ b \end{bmatrix}$，偏置 $b_0 = 0$，权阵 $W_0 = \begin{bmatrix} 2 & 3 \\ 4 & 5 \end{bmatrix}$，手算第 1 层（$l=0$）**：
  1. **括号里 `W_0 x_0`（普通 `nn.Linear`，先把 $a, b$ 线性混合）**：
     $$W_0 x_0 = \begin{bmatrix} 2 & 3 \\ 4 & 5 \end{bmatrix} \begin{bmatrix} a \\ b \end{bmatrix} = \begin{bmatrix} 2a + 3b \\ 4a + 5b \end{bmatrix}$$
  2. **再和 $x_0$ 逐元素相乘（第一行乘 $a$，第二行乘 $b$）**：
     $$x_0 \odot (W_0 x_0) = \begin{bmatrix} a \\ b \end{bmatrix} \odot \begin{bmatrix} 2a + 3b \\ 4a + 5b \end{bmatrix} = \begin{bmatrix} 2a^2 + 3ab \\ 4ab + 5b^2 \end{bmatrix}$$
     → **`a²`、`ab`、`b²` 这些 2 阶交叉项直接被乘出来了！** 矩阵 $W_0$ 里的 `2, 3, 4, 5` 就是网络自动学出来的交叉权重。
  3. **加上残差 $+ x_0$**：$x_1 = \begin{bmatrix} 2a^2 + 3ab + a \\ 4ab + 5b^2 + b \end{bmatrix}$，既留住 1 阶原特征，又拿到全部 2 阶交叉！
  4. **第 2 层（$l=1$）再乘一次 $x_0$**：原本的 2 阶项（如 $ab$）再乘上 $a$ 或 $b$，立刻诞生 **$a^2b, ab^2, a^3, b^3$（全部 3 阶交叉项）**，依此类推！

  - **PyTorch 3 行手撕 DCNv2 单层 Cross Layer**：
    ```python
    # x0, xl: [B, D]（x0 始终是最原始的第 0 层输入，xl 是上一层输出）
    # self.linear = nn.Linear(D, D)  # 对应 W_l @ x_l + b_l
    x_next = x0 * self.linear(xl) + xl  # 逐元素相乘 + 残差 -> [B, D]
    ```

- **回头对比：为什么 DCN v1（2017）表达能力太弱？**
  DCN v1 用的是小向量 $w_l \in \mathbb{R}^D$ 而不是矩阵 $W_l$：$x_{l+1} = x_0 \cdot (x_l^\top w_l) + b_l + x_l$。
  套用上面例子，设 $w_0 = \begin{bmatrix} 2 \\ 3 \end{bmatrix}$，那么 $x_0^\top w_0 = 2a + 3b$ 算出来只是 **1 个数字**，拿它乘 $x_0$ 得 $\begin{bmatrix} a(2a+3b) \\ b(2a+3b) \end{bmatrix}$——**第一行和第二行被迫共用同一套系数 `(2, 3)`**！相当于整层只能把 $x_0$ 整体缩放一个常数倍（连向量方向都变不了）；DCNv2 换成方阵 $W_l$ 后，每一行都有自己独立的混合系数（如 `(2,3)` 和 `(4,5)`），表达能力暴涨。
- **完整的 DCNv2 怎么和 MLP 组合？（Parallel 并联 vs Stacked 串联）**
  和 DeepFM 一样，完整 DCNv2 不会只用 CrossNet，而是把 **CrossNet（擅长显式高阶相乘）** 和 **MLP（擅长隐式非线性拟合）** 搭在一起用，有两种搭法：
  ```text
  并联（Parallel，效果最稳，咱们项目用的就是它）：      串联（Stacked）：
        ┌──► CrossNet ──┐
  x_0 ──┤               ├──► concat ──► Linear ──► pCTR   x_0 ──► CrossNet ──► MLP ──► Linear ──► pCTR
        └──►   MLP    ──┘
  ```
- **CrossNet-Mix 是在干啥？（低秩压缩 + 多专家 MoE，和 LoRA 一个思路！）**
  - **痛点**：如果总特征维度 $D = 1000$，单层方阵 $W_l$（`1000 × 1000`）就有 **100 万**个参数，太重了！
  - **第 1 步（低秩分解降参，就是 LoRA 的数学本质）**：把大矩阵 $W_l$ 拆成两个瘦矩阵相乘 $U_l V_l^\top$——先把 `1000` 维压到 `r=64` 维，再映回 `1000` 维，单分支参数从 `100 万` 直接砍到 `1000×64×2 = 12.8 万`（省了近 **90%**！）。
  - **第 2 步（MoE 多专家混合）**：用省出的预算同时养 $K = 4$ 个独立的低秩小专家，再配一个极小的门控路由器 `gate`，根据当前样本动态决定“给 4 个专家各分配多少权重”再加权求和。
  - **完整可运行 PyTorch 代码（顺手看懂 `bias=False` 与 `nn.ModuleList`）**：
    ```python
    class CrossNetMixLayer(nn.Module):
        def __init__(self, dim: int = 1000, rank: int = 64, num_experts: int = 4):
            super().__init__()
            # 用 nn.ModuleList 装 4 个独立的低秩小专家（不能用普通 Python list，否则 PyTorch 扫不到参数、不会训练！）
            self.experts = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(dim, rank, bias=False),  # 压缩：1000 -> 64（bias=False 表示只做纯矩阵乘 Wx，不要偏置 +b）
                    nn.ReLU(),                         # 非线性激活（对应论文里中间小变换）
                    nn.Linear(rank, dim, bias=False),  # 还原：64 -> 1000
                )
                for _ in range(num_experts)
            ])
            self.gate = nn.Linear(dim, num_experts)    # 门控路由器：给 4 个专家打分
            self.bias = nn.Parameter(torch.zeros(dim)) # 这一层统一共用一个偏置 b_l

        def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
            # 1. 门控算出 4 个加起来等于 1 的权重 -> [B, 4]（例如样本0权重: [0.6, 0.1, 0.25, 0.05]）
            gates = torch.softmax(self.gate(xl), dim=-1)
            # 2. 4 个低秩专家各自算一遍交叉结果，每个输出形状 [B, D]
            expert_outs = [x0 * (exp(xl) + self.bias) for exp in self.experts]
            # 3. 按门控权重加权求和（gates[:, k:k+1] 保持 [B, 1] 形状，防广播出错！）+ 残差 xl
            mixed = sum(gates[:, k : k + 1] * expert_outs[k] for k in range(len(self.experts)))
            return mixed + xl
    ```
  - **两个小语法顺手记住**：
    - **`bias=False` 是啥？** `nn.Linear` 默认算 $Wx + b$（`bias=True`）；设 `bias=False` 就是**去掉偏置 `+b`，只做纯矩阵乘 $Wx$**。在低秩分解 $U(V^\top x)$ 里（以及 LoRA、Attention QKV 投影里）外层已有统一偏置或马上接归一化，中间加偏置多余，所以关掉。
    - **Dense MoE vs Sparse MoE**：上面 4 个专家每次**全算**再加权叫 **Dense MoE**（DCNv2、MMoE）；如果养 64 个专家但门控只挑分数最高的 **Top-2** 去算、其余 62 个跳过，就叫 **Sparse MoE**（DeepSeek、字节 RankMixer 原论文——总参数超大，但推理只花 2 个专家的算力）。
- **为什么 DCNv2 强，但 2025 年还要换 RankMixer？**
  - DCNv2 在中小规模下极能打（咱们 3090 实测它不用历史都能拿到 `0.7837` AUC！）；
  - 但它每层都死绑原始 $x_0$ 做大矩阵投影，**想学大模型那样往深/往宽堆参数（Scaling Up）时收益很快见顶，而且硬件算力利用率（MFU）不如类 Transformer 的 Token 架构**。

---

### 1.4 RankMixer（字节跳动，arXiv:2507.15551）—— 2025 精排 Scaling 明星架构

- **先说大白话：RankMixer 到底想干什么？**
  它和 DeepFM、DCNv2 **干的是完全同一件事**——吃进用户、场景、视频、历史等几十个特征，让它们充分交叉，最后吐出点击率。
  只是它换了一套更像大模型的思路（**专为 CTR 精排定制的“极速版 Transformer”**）：
  - **为啥不直接照搬 NLP 的标准 Transformer？** 两个水土不服：
    1. **Self-Attention 太慢**：如果 39 个特征当成 39 个词，每层算 $39 \times 39$ 注意力延迟太高，线上精排扛不住；
    2. **所有 Token 共用一套 FFN 不合理**：NLP 里每个位置都是“词”，共用 FFN 没问题；但 CTR 里第 0 组是用户画像、第 3 组是曝光时间、第 4 组是视频 ID，性质天差地别，共用一套 FFN 就像让数学老师同时教语文和体育，互相掣肘！

- **用一个 4 包小例子，4 步看懂 RankMixer 完整在干啥！**
  ```text
  39 个原始零碎特征
    │  ① SemanticTokenizer（按主题打包成 8 个等长信息包）
    ▼
  [B, 8, 128] ──► 重复 N=3 层 RankMixerBlock：
                   ┌─► ② Token Mixing（零成本“发牌换情报”，替代 Self-Attention）
                   └─► ③ Per-Token FFN（每个包配独立 MLP，把换来的情报揉在一起做深度交叉）
    │  ④ tokens.mean(dim=1) 聚合成 [B, 128] ──► Linear(128, 1) + Sigmoid ──► pCTR
    ▼
  ```

  1. **第一步：Semantic Tokenization（按主题打包成等长“信息包”）**
     不把 39 个零碎特征各自当 Token，而是按业务主题打包成 $T$ 个大小完全一样的向量包（咱们 KuaiRand 打包成：6 个非序列主题包 + 2 个历史兴趣包 = **`T = 8` 个包，每个包 `D = 128` 维**，拼成 `[B, 8, 128]`）。每组内部拼接后过独立 `Linear + LayerNorm`。

  2. **第二步：Multi-head Token Mixing（零成本“发牌换情报”，干掉 Self-Attention！）**
     打包完后，这几个包还是各待各的、互相不认识。为了方便肉眼看懂，假设只有 **4 个包、每个包长度 4**：
     - 旧包 0（用户）= `[u0, u1, u2, u3]`
     - 旧包 1（场景）= `[c0, c1, c2, c3]`
     - 旧包 2（视频）= `[v0, v1, v2, v3]`
     - 旧包 3（历史）= `[h0, h1, h2, h3]`

     怎么让它们零成本交换情报？**切段 + 转置（就像把 4 叠牌切开发给 4 个人）**：
     - 新包 0 收走大家第 0 位：**`[u0, c0, v0, h0]`**
     - 新包 1 收走大家第 1 位：**`[u1, c1, v1, h1]`**
     - 新包 2 收走大家第 2 位：**`[u2, c2, v2, h2]`**
     - 新包 3 收走大家第 3 位：**`[u3, c3, v3, h3]`**

     **0 个参数、0 次乘法**，仅仅重排了一下内存位置，现在**每一个新包里都同时装齐了「用户 + 场景 + 视频 + 历史」四方情报！** 代码**只有 3 行**（令头数 $H = T$，要求 $D$ 能被 $T$ 整除）：
     ```python
     # x: [B, T, D] -> 把每条包切成 T 段 -> 交换“第几个包”和“第几段” -> 拼回 [B, T, D]
     x = x.view(B, T, T, D // T)        # [B, T, H, d_h]
     x = x.transpose(1, 2).contiguous() # [B, H, T, d_h]
     x = x.view(B, T, D)                # [B, T, D]
     ```

  3. **第三步：Per-Token FFN（每个包配专属 MLP，真正做特征化学反应！）**
     刚才“发牌”只是把 `[u0, c0, v0, h0]` 拼进了同一个包里，**还没做乘加非线性交叉**！紧接着把每个新包送进它**自己专属的两层 MLP（`Linear → GELU → Linear`）**：
     - 在 `FFN_0` 里，矩阵乘法 + GELU 就会把 `u0`（用户）、`c0`（场景）、`v0`（视频）、`h0`（历史）彻底揉在一起算出高阶特征交叉；
     - 8 个包拥有 **8 套互不共享的独立权重** `W1[0..7], W2[0..7]`（形状 `[T, D, H]` 和 `[T, H, D]`），各自学各自负责的交叉视角，不会互相掣肘。
     - **工程必考点——看懂 `torch.einsum("btd,tdh->bth", x, W1)`**：
       4 个字母分别代表 `b`=Batch、`t`=第几个包（0..7）、`d`=输入维（128）、`h`=隐藏维（256）。规则：**箭头右边保留 `b, t, h`，公共字母 `d` 消掉** = 对每个样本 `b` 的第 `t` 个包，专门用它专属的权重矩阵 `W1[t]` 做矩阵乘，**一次 GPU 批量大矩阵乘并行算完 8 套 MLP**，绝不用 Python `for t in range(8)` 把 GPU 拖慢！
     - **追问：PFFN 参数量变 $T$ 倍怎么控制？** ① 靠语义分组把 $T$ 压成小常数（8～16）；② 字节原论文进一步在 PFFN 里引入 **Sparse MoE**（增大容量但不涨推理计算量）。

  4. **第四步：叠层 + Mean Pooling 输出打分**
     把「② 发牌换情报 + ③ 专属 MLP 加工」（带残差和 LayerNorm）重复堆 3 层，所有信息充分交互完后，沿包维度求平均 `tokens.mean(dim=1)` 得到 `[B, 128]`，再过 `Linear(128, 1) + Sigmoid` 输出最终点击率！

- **一句话串联四代特征交叉**：FM 算 2 阶点积 → DCNv2 拿整条长向量反复乘 $x_0$ → RankMixer 打包成 8 个 Token，用**「零参发牌换情报 + 专属 MLP 深度加工」**，又快又能像大模型一样堆层涨点（实测仅用 DCNv2 的 **1/3 稠密参数**就拿了全场最高 AUC `0.7848`！）。

---

## 第 2 节：主线 B —— 用户行为序列建模演进（MeanPool → DIN → DIEN → SIM → TWIN）

### 2.1 为什么不能把历史视频 Embedding 直接求平均（Mean Pooling）？
- 假设用户历史上看过 **篮球鞋、单反相机、美食、猫** 4 个视频。
- 如果直接平均池化成一个固定向量，无论当前候选广告是“耐克球鞋”还是“索尼镜头”，模型看到的用户兴趣都是同一坨“四不像均值向量”，真正相关的历史信号被无关历史冲淡了！

### 2.2 DIN（Deep Interest Network，阿里 KDD 2018）
- **核心直觉（Target-aware Attention，看菜下碟）**：拿当前候选视频 $q$（形状 `[B, D]`），去和历史序列里的每一条视频 $h_i$（形状 `[B, L, D]`）逐个算相关性打分 $a_i$，再加权求和得到“针对当前候选的动态兴趣向量”：

  $$u_{\text{hist}} = \sum_{i=1}^{L} a(q, h_i) \cdot h_i$$

  （候选是“篮球鞋”时，历史里的“鞋”权重 `0.9`、“猫/美食”权重 `0.02`，精准激活相关历史！）
- **【面试高频冷知识】DIN 的 Attention 和 Transformer Self-Attention 有哪 3 个区别？**
  1. **打分方式不同**：Transformer 用缩放点积 $q^\top k / \sqrt{d}$；原版 DIN 把 $[q,\; h_i,\; q - h_i,\; q \odot h_i]$ 四部分拼接（翻译成人话：**各自长啥样 + 两者的差异 + 哪些维度同时点亮**）送进一个小 MLP（激活函数用 **Dice**，一种按批次均值方差自适应调整拐点的 PReLU）算出标量权重 $a_i$。
  2. **故意不做 Softmax 归一化！**
     - **举个具体例子秒懂**：用户 A 历史看过 **20 双球鞋**，用户 B 只看过 **1 双球鞋**。
     - 如果加了 Softmax（权重强行加起来等于 1），A 的 20 双鞋每双分 `0.05`，B 的 1 双鞋分 `1.0`，加权求和后两人的兴趣向量模长一模一样，**模型完全看不出 A 比 B 痴迷得多**！
     - 去掉 Softmax，A 的兴趣向量模长就是 B 的 20 倍，保留了**绝对兴趣强度**！（工程实践里也有开 softmax 训练更稳的变体，如 FuxiCTR 里的 `din_use_softmax` 开关。）
  3. **复杂度瓶颈**：历史只有 50 条时很香；拉长到 1000～10000 条时，每条候选都要把 1000 条历史拼成 4 倍维度过 MLP，线上推理延迟直接爆炸！

### 2.3 DIEN（Deep Interest Evolution Network，阿里 AAAI 2019）
- **1 分钟记住它干了啥（防面试官顺嘴问）**：
  - DIN 把历史当成“无序袋子”（没管先后顺序），DIEN 认为用户兴趣是**随时间演化的**（上个月迷露营、这周刚买完帐篷转去迷摄影）。
  - **两层结构**：
    - 底层 **GRU + Auxiliary Loss（辅助损失）**：按时间顺序扫过历史抽出隐状态，并用第 $t$ 步隐状态去预测第 $t+1$ 步“真点击视频 vs 随机负样本”，强迫 GRU 每一步都学出靠谱的兴趣表征；
    - 顶层 **AUGRU**：把 DIN 算出的相关性权重 $a_i$ 乘进 GRU 的更新门 $u_t$（$\tilde{u}_t = a_t \cdot u_t$）——和当前候选相关的历史推动兴趣演化，无关历史更新门趋近 0 直接跳过！
  - **为什么现在工业界超长序列很少直接用 DIEN？** 因为 GRU 必须**串行一步步算**（算完第 $t$ 步才能算第 $t+1$ 步），吃不满 GPU 并行算力，序列一长就太慢！

### 2.4 SIM（Search-based Interest Model，阿里 CIKM 2020）
- **核心破局**：超长序列（$L = 1000 \sim 10000$）不能全塞给精排 Attention，拆成 **短期分支（最近 50 条直接算）+ 长期两阶段（先粗捞、再精算）**：
  - **GSU（General Search Unit，第一阶段粗捞）**：极速从 1000+ 条历史里筛出最相关的 **Top-50 条**。
    - *Hard Search*：直接按类目/品牌倒排索引捞（极快，但死板——候选是“键盘”就只捞键盘，捞不到“鼠标/电竞椅”这种跨类目强相关历史）。
    - *Soft Search*：用轻量向量内积（离线索引或辅助任务学出的向量）算相似度捞 Top-50。
  - **ESU（Exact Search Unit，第二阶段精算）**：只对捞出的 Top-50 条做精细 Multi-Head Target Attention，把精排算力牢牢锁死在 50 条！
- **【面试 100% 必问痛点】SIM 的致命缺陷是什么？**
  - **GSU（粗捞）和 ESU（精算）目标不一致！** GSU 用类目规则或另一套独立滞后的向量捞出 50 条，到了 ESU 精排打分时可能一大半根本不相关——**第一步捞歪了，第二步 Attention 再高级也救不回来**。

### 2.5 TWIN（TWo-stage Interest Network，快手 KDD 2023）
- **核心破局**：快手专门为了干掉 SIM 的“两阶段不一致”提出 **CP-GSU（Consistency-Preserved GSU）**！
  - **核心思想一句话**：**让 GSU（粗捞 Top-50）和 ESU（精细 Attention）共享完全同一套 Target Attention 投影参数和打分公式！**
  - **怎么既共享参数又跑得快？** 把历史特征拆成**固有特征**（视频 ID、作者、标签——只跟视频本身有关，可提前压缩降维算超快内积）和**交叉特征**（行为距今时间差、播放时长等，需在线算）。GSU 用压缩后的高效内积瞬间筛出 Top-50，ESU 直接复用同一套参数算完精确权重。
  - **对应咱们项目代码**：[rankmixer.py#L188-L304](../models/rankmixer.py#L188-L304) 的 `ConsistentTwoStageSeqEncoder` 正是这个思路——GSU 粗筛和 ESU 精算共享同一对 `long_q / long_k` 投影矩阵！

---

## 第 3 节：2025–2026 前沿趋势（把你的 SID 生成式背景和精排串起来！）

面试官如果看你简历上有 **CAGRec（ACM MM 多模态生成式推荐）** + **EfficientCTR**，常会追问：“你怎么看现在搜广推模型架构的融合趋势？” 记住下面 3 个关键词，就能聊出大厂前沿视角：

1. **MixFormer（字节，arXiv:2602.14110）—— 打破序列塔与特征交叉塔的割裂**
   - 传统做法（包括咱们 V1 `LongSeqRankMixer`）都是“先拿静态候选视频去历史里抠出一个兴趣向量，再和非序列特征拼一起做交叉”。痛点在于：**抠历史的时候，模型根本不知道当前场景和用户画像的高阶交叉语境！**（比如“同一条旅游视频，用户周末在家刷 vs 工作日午休刷，应该关注的历史兴趣不同”。）
   - MixFormer 让非序列特征经 Token Mixing 后生成**上下文感知的动态 Query**，在多层里和行为序列**交替做 Cross-Attention**——先理解当前高阶语境，再回头细看历史，再混合更新（这就是咱们 V2 `LiteMixFormer` 的灵感来源）。
2. **Wukong（Meta，ICML 2024）—— 证明传统精排也能跑出 Scaling Law**
   - 堆叠 `Factorization Machine Block (FMB) + Linear Compression Block (LCB)`，像大模型一样不断加深加宽 Dense 骨干，离线和线上指标随算力持续单调上涨，拉开了精排 Scaling Law 的大幕。
3. **HSTU（Meta，ICML 2024）& OneRec（快手，2025）—— 生成式与排序的统一**
   - 把推荐里的点击、浏览、广告特征全部编码成统一的超长事件 Token 序列，用改造后的高效 Attention（HSTU 去掉 softmax 改 pointwise SiLU）统一做召回与排序；这和你做过的 **CAGRec 生成式推荐** 殊途同归——**工业界正在从“碎片化多塔小模型”走向“统一 Token 化 + 高 MFU 算力可扩展（Scaling）架构”！**

---

## 第 4 节：CTR 精排三大基础必考点（防面试官突然抽查）

### 4.1 三个核心指标：AUC、GAUC、LogLoss
| 指标 | 人话含义 | 关注点 | 常见坑与直白例子 |
| --- | --- | --- | --- |
| **AUC** | 随机抽 1 个点击样本和 1 个未点击样本，模型给正样本打分更高的概率 | 全局排序能力（只看相对大小，不怕整体打分偏高或偏低） | **易被用户活跃度偏置刷虚高！** 例：用户 A 是点赞狂魔（全点），模型给他全打 `0.9`；用户 B 从不点（全不点），模型给他全打 `0.1`。哪怕对两人各自的排序全错了，全局 AUC 照样接近 `1.0`！ |
| **GAUC** | **先按每个用户单独算 AUC**，再按用户曝光数加权平均 | 真正衡量“对**同一个用户**，喜欢的有没有排在前面” | **全正或全负用户 AUC 无定义会被跳过**，所以必须同时报告**有效用户数和样本覆盖率**！ |
| **LogLoss** | 二元交叉熵 $-\frac{1}{N}\sum [y\log\hat{y}+(1-y)\log(1-\hat{y})]$ | **概率准不准（校准度）**——广告计费 `eCPM = pCTR × bid`，概率估偏 2 倍直接亏钱！ | 如果 AUC 涨了但 LogLoss 变差，说明排序变好了但模型**过度自信（预测概率过于贴近 0/1）**，常见于过拟合。 |

### 4.2 工业 CTR 著名的「One-Epoch Overfitting 现象」（Zhang et al., 2022）
- **现象**（咱们在 3090 上跑 `DCNv2_nohist` 和 `DIN_L50` 亲眼复现了！）：模型训练 **第 1 个 Epoch** 验证集 AUC 最高，第 2 个 Epoch 开始训练 Loss 暴跌、但验证集 AUC 立刻开始掉！
- **根因**：CTR 模型 **90%+ 的参数都在稀疏 ID Embedding 表里**（比如咱们 `15.9M` Embedding 参数 vs 仅 `0.6M~2.3M` Dense 参数）。低频 `video_id` / `author_id` 在第 1 轮把噪声背下来之后，第 2 轮再看一遍就直接严重过拟合！
- **工业界常见缓解手段**：① 工业流式数据通常只训 1 轮（Online Learning）；② 离线多轮实验时加大 `embedding_regularizer`、对 Embedding 和 Dense 分设不同学习率、加 Feature/ID Dropout、过滤低频 ID 进 `<OOV>`（咱们已设 `min_count=5`）。

### 4.3 算力效率的底层认知（面试杀手锏）
- **为什么参数少、FLOPs 低，在 GPU 上推理反而可能更慢？**
  - **大白话比喻**：GPU 算力像 **“100 个顶级大厨”**（3090 FP16/BF16 有 142 TFLOPS），显存带宽像 **“只有 1 个小传菜口”**（936 GB/s）。
  - 像碎片化小 MLP、大量 `concat`/`slice`、Python `for` 循环逐 Token 算，属于 **Memory-bound（访存瓶颈）**——100 个大厨 90% 时间都在干等小窗口递菜，算力利用率（**MFU**）极低。
  - 而 RankMixer 的无参重排 + `einsum` batched GEMM 相当于一次性拉来一整车菜做大矩阵乘（**Compute-bound**），真正吃满 GPU Tensor Core！
- **为什么必须把 Embedding 参数量 和 Dense 参数量 分开报？**
  - Embedding 虽占 90% 参数，但前向时每条样本只查几十行（极少量查表，几乎不占计算 FLOPs）；决定线上推理延迟（P95）和 GPU 计算瓶颈的是 **Dense 骨干参数量 + 序列长度 $L$**！
