# KuaiRand-1K 数据集组织与 DataLoader 数据流（人话速通版）

> 对应源码：[prepare_kuairand.py](../scripts/prepare_kuairand.py)（离线造三张表）→ [fast_longctr_dataloader.py](../models/fast_longctr_dataloader.py)（训练实时拼 Batch）→ [rankmixer.py](../models/rankmixer.py)（模型解包）。

---

## 一、为什么要拆成三张表？

KuaiRand-1K 有 **1,171 万条**标准曝光，用户历史中位长度 **4,700+**。如果把每条曝光的 500 个历史视频和 9 维视频属性直接写进主表，光硬盘和内存就会膨胀几百倍。

因此预处理把数据拆成**三张 Parquet 表**（所有特征已用**仅训练集词表**编成整数 ID：`0 = <PAD>`，`1 = <OOV>`，`>=2 = 正常词`），**改历史长度 `L = 50 / 500 / 1000` 零成本，不用重新预处理**：

| 表名 | 真实规模 | 一行代表什么 | 存了什么列 |
| --- | --- | --- | --- |
| **1. 主曝光表**<br>`train / valid / test.parquet` | Train `9,284,104 × 36`<br>Valid `1,229,742 × 36`<br>Test `1,199,199 × 36` | **1 次推荐曝光**<br>（不存历史，不存视频属性） | ① **3 个查表指针（meta，不进模型，专门为DataLoader当数组下标用）**：`user_index`, `item_index`, `seq_len`<br>② **标签与时间**：`is_click`, `time_ms`, `date`<br>③ **场景特征（3 列）**：`tab`, `hour`, `dayofweek`<br>④ **用户画像（27 列）**：`user_id`, 活跃度, `onehot_feat0..17` 等 |
| **2. 用户历史表**<br>`user_info.parquet` | `1,000 × 3`<br>（行号 = `user_index`） | **1 个用户的全部点击史** | `user_index`、`full_item_seq`（按时间递增的所有点击历史 `item_index`）、`full_time_seq`（历史点击序列对应的时间戳，仅用于防泄漏审计） 、DataLoader 启动时会把这 1000 条变长 list 拍平成一条 1D 连续数组 seq_flat + 起始偏移 seq_offsets|
| **3. 视频字典表**<br>`item_info.parquet` | `(1+N_videos) 4,369,954 × 10`<br>（行号 = **`item_index`** ） | **1 个视频的静态属性**<br>（**第 0 行全为 0 = `<PAD>`**,训练时如果某用户历史不够长，序列左侧补了 0，直接拿 0 去查表 3，出来的 9 个视频特征天然全是 0，正好命中 Embedding 表的 padding_idx=0） | `item_index` + **9 维视频特征**：`video_id`, `author_id`, `video_type`, `upload_type`, `visible_status`, `music_id`, `music_type`, `primary_tag`, `duration_bucket` |

> **关键防穿越**：主表里的 `seq_len` 由 `np.searchsorted(pos_times, u_times, side="left")` 算出，数学保证历史里只包含**严格早于当前毫秒（`hist_t < target_t`）** 的点击。

---

## 二、拿 2 条真实 KuaiRand-1K 样本，走通完整数据流

下面直接取 `train.parquet` 里**两条真实样本**组成一个迷你 Batch（为方便肉眼看全，取 `B = 2, L = 5`；实际训练是 `B = 2048, L = 500`）：

- **样本 0（短历史，需左补零）**：`user_index = 4`, `item_index = 709520`, `seq_len = 3`, `is_click = 1`, `time_ms = 1649371524310`
- **样本 1（超长历史，需截断）**：`user_index = 0`, `item_index = 1393142`, `seq_len = 601`, `is_click = 0`, `time_ms = 1651321932267`

```text
主表 (idx=[s0, s1]) ──► batch_dict (用户+场景标量 + 标签)
        │
        ├─ user_index + seq_len ──► 查 user_info (seq_flat + seq_offsets) ──► 历史序列 [B, L] + mask [B, L]
        │                                                                            │
        └─ item_index ────────────────────────────────────────────► 拼到最后一列 ──► [B, L+1] ──► 查 item_info ──► item_dict
```

### Step 1：启动时常驻内存（只做一次）
- **主表 / 视频表**：所有需要的列全部转为 C 连续 NumPy 数组（干掉 pandas `iloc` 慢瓶颈）。
  - **长什么样？** 不是二维大表，而是按列拆开的 **1D 数组字典**（如 `item_cols["video_id"]` 是一条长度 437 万的 `int64` 直线数组，物理内存头尾紧挨、无指针跳转，查 `table[flat_items]` 直接 C 层按 `首地址 + idx*8` 取值，再由 `torch.from_numpy` **零拷贝**变 Tensor）。
  
  ```python
        # 视频表 self.item_cols（9 个键，每个都是长度 437 万的 1D int64 数组）
        self.item_cols = {
            "video_id":    array([0, 124,   1, ..., 308941, ...], dtype=int64),  # 连续 35MB 内存
            "author_id":   array([0,  58, 901, ...,  56774, ...], dtype=int64),  # 连续 35MB 内存
            "primary_tag": array([0,  19,   5, ...,     11, ...], dtype=int64),
            # ... 共 9 列
        }
        # 主表 self.cols 同理：30 多个键，每条都是长度 928 万的 1D 连续数组

        # 取的时候循环拉开 9 个抽屉（fast_longctr_dataloader.py 第 143-144 行）：
        for col, table in self.item_cols.items():
            # col   = "video_id"（字符串）
            # table = 那条长度 437 万的 NumPy 数组
            item_dict[col] = torch.from_numpy(table[flat_items])
  ```
  - **为什么 `pandas iloc` 慢？** 当 `BS=2048、L=500` 时单 batch 要查 `102.6 万` 个视频；原版 `DataFrame.iloc + to_list()` 每个 batch 都要重建百万级 `Index` 和临时 `DataFrame`，再拆箱成百万个 Python `int` 对象（每个占 28 字节），CPU 耗时几百毫秒导致 3090 干等；换成连续 NumPy 后查表降到几毫秒，GPU 吃满到 **19.5k samples/s**。
  - **疑问 1：`self.item_cols` 不是字典吗？NumPy 数组是啥？**
    `self.item_cols` 是外层的 Python 字典（`dict[str, np.ndarray]`，好比 9 个贴着列名标签的抽屉），**抽屉里每个 value 才是 NumPy 数组**。NumPy 数组（`np.ndarray`）本质上是套了 Python 外壳的 **C/C++ 原生定长数组**（类似 `int64_t arr[4369954]`），整条数组同类型、内存连续，做 `table[flat_items]` 索引直接跑 C 代码，比存指针的 Python `list` 快一个量级。
  - **疑问 2：`torch.from_numpy(...)` 是啥操作？**
    给 NumPy 数组直接套一个 PyTorch `Tensor` 外壳，**不复制任何数据（零拷贝），两者共享同一块物理内存**；相比之下 `torch.tensor(arr)` 会重新申请内存把数据全抄一遍。在 `BS=2048、L=500` 时 9 列共 ~74MB，`from_numpy` 每个 batch 直接省掉 74MB 无意义拷贝（注意共享内存意味着原地修改一边会影响另一边，而这里 `table[flat_items]` 本身已是当前 batch 的新数组，不会污染原表 `table`）。
- **用户历史表**：把 1,000 条变长列表拍平成一条 1D 数组 `seq_flat` + 前缀和偏移 `seq_offsets`（[fast_longctr_dataloader.py#L86-L96](../models/fast_longctr_dataloader.py#L86-L96)）。
  - **为什么拍平？** 1,000 个用户每人点击长度不等（有的几百、有的上万），塞不进规整的二维数组，用 `list[list]` 又慢；干脆把所有人的历史**首尾相连拼成一条 1D 连续大数组 `seq_flat`**，再算一个**前缀和数组 `seq_offsets`** 记下每个用户的起点门牌号（和算法题里的前缀和 / 邻接表 CSR 一个套路）：

  ```python
  # 1) 启动时构建 seq_offsets 和 seq_flat（只做一次）
  # 假设前 3 个用户历史长度 lengths = [1543, 820, 3100, ...]
  lengths = np.array([len(s) for s in seqs], dtype=np.int64)
  offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
  np.cumsum(lengths, out=offsets[1:])   # 前缀和 => [0, 1543, 2363, 5463, ...]

  # 开一条总长为 offsets[-1] 的 1D 连续数组，按区间依次把每个用户的历史填进去
  seq_flat = np.empty(int(offsets[-1]), dtype=np.int64)
  for u, s in enumerate(seqs):
      seq_flat[offsets[u] : offsets[u + 1]] = s   # 用户 u 的全部历史就在这段连续区间里

  # 2) 训练时查用户 u 的最近 take 条历史（fast_longctr_dataloader.py 第 125-133 行）
  base  = int(seq_offsets[u])           # 查门牌号：用户 u 的第 0 条历史在 seq_flat 的哪里
  take  = min(sl, L)                    # 实际要截几条（sl < L 就全取，sl >= L 就截最近 L 条）
  start = base + sl - take              # 切片左边界（如 sl=601, L=5 -> base + 596）
  # 直接在 1D 连续数组上切片，填到 batch_seqs[i] 最右侧，左侧自然留 0（左补零）
  batch_seqs[i, L - take :] = seq_flat[start : base + sl]
  ```

  - 套到我们两条真实样本上：
    - `user_index = 4`（总长 4,052，开头 `[438052, 652035, 3283314, 709520, ...]`）：`base = seq_offsets[4]`，`sl = 3, L = 5` → 切 `seq_flat[base : base+3]`，填进 `batch_seqs[0, 2:]`；
    - `user_index = 0`（总长 1,543，第 597~603 项 `[..., 1506725, 1810252, 2044333, 2596642, 4093743, 2619102]`）：`base = seq_offsets[0] = 0`，`sl = 601, L = 5` → 切 `seq_flat[596 : 601]`，填满 `batch_seqs[1, 0:]`。

### Step 2：切片构造历史序列 `[B, L]` 与 `mask [B, L]`（左补零）
规则：`take = min(seq_len, L)`，取 `[seq_len - take : seq_len]` 放到最右侧，左侧空位填 `0`（[fast_longctr_dataloader.py#L121-L133](../models/fast_longctr_dataloader.py#L121-L133)）：

- **样本 0（`seq_len = 3 < L = 5`）**：
  - 注意看！样本 0 自己点击了 `709520`（它正好在 `full_item_seq[3]`），但因为 `seq_len = 3`，切片只取 `[0:3]`，**严格把 `709520` 自己挡在门外**，绝不泄漏！
  - 左侧补 2 个 `0`，得：`[0, 0, 438052, 652035, 3283314]`
  - `mask[0]`：`[0.0, 0.0, 1.0, 1.0, 1.0]`
- **样本 1（`seq_len = 601 > L = 5`）**：
  - 截断只保留最近 5 条 `[596:601]`，得：`[1506725, 1810252, 2044333, 2596642, 4093743]`（后面的 `2619102` 发生在未来，不看）
  - `mask[1]`：`[1.0, 1.0, 1.0, 1.0, 1.0]`

### Step 3：把目标候选拼到最后一列 `[B, L+1]`，一次性查 `item_info`
将历史 `[B, 5]` 和目标候选 `item_index = [709520, 1393142]` 拼成 `[B, 6]` 后展平成一维 `flat_items`（长度 `12`）：

```python
all_items = [
  [0,       0,       438052,  652035,  3283314,  709520 ],  # 样本0: 前5个历史 + 最后1个目标
  [1506725, 1810252, 2044333, 2596642, 4093743,  1393142],  # 样本1: 前5个历史 + 最后1个目标
]
```

然后对 9 个视频字段分别做一次 NumPy 下标索引 `item_cols[feat][flat_items]`，直接查出每个视频的真实编码特征：

| `item_index` | 角色 | `video_id` | `author_id` | `primary_tag` | `duration_bucket` | 说明 |
| :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `0` | 样本 0 补零位 | **`0`** | **`0`** | **`0`** | **`0`** | 命中第 0 行 `<PAD>`，无需 `if` 特判 |
| `438052` | 样本 0 历史 | `1`（OOV） | `21453` | `27` | `9` | 训练集出现 `<5` 次进 OOV，但作者/标签仍有效 |
| `652035` | 样本 0 历史 | `308941` | `56774` | `11` | `15` | 高频视频，拥有独立 `video_id` Embedding |
| `709520` | 样本 0 **目标** | `1`（OOV） | `9197` | `2` | `16` | 放在序列最后一列 |

### Step 4：最终交付给 GPU 模型的三元组 `(batch_dict, item_dict, mask)`

```python
batch_dict = {
    "user_id":   Tensor([336, 371]),     # [B]  用户/场景共 30 个特征列
    "tab":       Tensor([2, 2]),         # [B]
    "hour":      Tensor([20, 3]),        # [B]
    "is_click":  Tensor([1.0, 0.0]),     # [B]  标签
    # ... 以及 user_index / item_index / seq_len（标为 meta，模型自动跳过）
}
item_dict = {
    "video_id":        Tensor([0, 0, 1, 308941, 1, 1,  ..., 1]),  # [B*(L+1)] = [12]
    "author_id":       Tensor([0, 0, 21453, 56774, 61133, 9197, ..., 4683]),
    # ... 共 9 个视频特征列，形状全是 [B*(L+1)]
}
mask = Tensor([
    [0., 0., 1., 1., 1.],   # [B, L] = [2, 5]
    [1., 1., 1., 1., 1.],
])
```

- **三元组怎么造出来的？**（[fast_longctr_dataloader.py#L101-L146](../models/fast_longctr_dataloader.py#L101-L146)）
  1. `batch_dict`：遍历主表各列，按本批行号 `idx` 切片 `arr[idx]` 再 `torch.from_numpy` 放进字典；
  2. `mask`：由历史序列矩阵 `batch_seqs`（`[B, L]`）一行生成：`torch.from_numpy((batch_seqs > 0).astype(np.float32))`，真历史为 `1.0`、左补零位为 `0.0`；
  3. `item_dict`：把 `[B, L]` 历史与 `[B]` 目标拼成 `[B, L+1]` 展平为 `flat_items`，再对 `item_cols` 9 列依次查表并 `torch.from_numpy`。
- **疑问 3：`Tensor([2, 2])` 就是长度为 2 的数组吗？为什么都要转成 `Tensor`？**
  对！这里举例 `B = 2`（2 条样本的 `tab` 编码刚好都是 `2`），所以是长度为 2 的 1D 张量；真实 3090 训练 `B = 2048` 时长度就是 `2048`。必须转成 PyTorch `Tensor` 有三个原因：① `nn.Embedding / nn.Linear` 等算子只认 `Tensor`；② 只有 `Tensor` 能通过 `.to(device)` 搬进 GPU 显存（配合 `pin_memory=True` 加速传输），NumPy 只能在 CPU 算；③ 反向传播自动求导（Autograd）需要 `Tensor` 维护计算图。
- **疑问 4：`mask` 对应什么？有什么用？**（[rankmixer.py#L248-L287](../models/rankmixer.py#L248-L287)）
  `mask` 与历史序列 `[B, L]` 一一对应，用来标出“真历史 (`1.0`) vs 左补零占位 (`0.0`)”，有三个救命作用：① **Attention 防干扰**：把 `mask == 0` 位置分数填成 `-1e9`，经过 `softmax` 后权重严格归零（否则 `e^0 = 1`，假 `0` 会抢走注意力权重）；② **GSU Top-K 粗检防误选**：不让补零位混进前 50；③ **空历史防 `NaN`**：对全 0 mask 的新用户再乘 `has_any`，安全输出全 0 兴趣向量，绝不炸 `NaN`。

**模型收到后怎么拆？**（[rankmixer.py#L480-L493](../models/rankmixer.py#L480-L493)）
对 `item_dict` 一次性做完 Embedding 查表，再 `view(B, L+1, d)`，一刀切两半：
- `e[:, :-1, :]` → 形状 `[B, L, d]`：**历史行为序列**（右侧最近，直接切片 `[:, -50:, :]` 就是短期兴趣）
- `e[:, -1, :]` → 形状 `[B, d]`：**当前候选目标视频**

---

## 三、3 个值得面试顺口一提的工程巧思

1. **`item_info` 第 0 行全填 0**：左补零的 `0` 直接当下标去查表，出来的 9 维特征天然全 0、自动对齐 Embedding 的 `padding_idx=0`，零分支开销。
2. **`seq_flat + seq_offsets` 拍平存储**：消除 Python list/object array 的逐条拆箱开销，配合 C 连续 NumPy 数组，单卡 3090 上 `L=500` 训练吞吐达 **19.5k samples/s**。
3. **历史与目标拼成 `[B, L+1]` 统一查表**：减少一次 Embedding Kernel 启动，且天然保证历史视频和目标视频共用同一套特征空间（满足 TWIN 一致性前提）。
