"""面向 LongCTR Parquet 数据集的向量化高速 DataLoader（消除 pandas CPU 瓶颈）。

【为什么重写上游 FuxiCTR 的 LongCTRDataLoader？】
FuxiCTR 原版 BatchCollator 在每个 batch 都会执行：
    `self.item_info.iloc[batch_items]` + `.to_list()`
当 batch_size=2048、序列长度 max_len=500 时，单个 batch 需要查表约 102 万次，
pandas 的 Python 层索引会彻底卡死 CPU，导致 RTX 3090 长期空转。

【本实现的核心优化】
1. 启动时将主表、item_info、user 正样本历史序列全部加载为 C 连续 NumPy 数组。
2. 所有用户的历史序列拍平为一条 1D int64 数组 + `seq_offsets` 偏移索引，切片零对象开销。
3. 严格采用左补零（pre-padding），保证最近行为在右侧，与 SIM / TWIN 短期兴趣切片对齐。
4. 返回完全兼容 FuxiCTR LongCTR 模型与自定义 RankMixer 模型的 `(batch_dict, item_dict, mask)`。
"""
from pathlib import Path
import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset, DataLoader


class FastLongCTRDataset(Dataset):
    """将主曝光表的所有需要列常驻为连续 NumPy 数组，__getitem__ 只返回行下标。"""

    def __init__(self, parquet_path: str | Path, feature_map, max_samples: int | None = None):
        df = pl.read_parquet(parquet_path)
        if max_samples is not None and max_samples < len(df):
            df = df.head(max_samples)

        self.num_samples = len(df)
        self.cols: dict[str, np.ndarray] = {}
        wanted = set(feature_map.features.keys()) | set(feature_map.labels) | {
            "user_index",
            "item_index",
            "seq_len",
        }
        for col in df.columns:
            if col in wanted:
                arr = df[col].to_numpy()
                if col in feature_map.labels:
                    self.cols[col] = np.ascontiguousarray(arr, dtype=np.float32)
                else:
                    self.cols[col] = np.ascontiguousarray(arr, dtype=np.int64)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> int:
        # 仅返回整数下标；真正的批量切片在 collate_fn 中一次性向量化完成
        return idx


class FastBatchCollator:
    """向量化批量切片 + 连续内存物品/序列查表器。"""

    def __init__(
        self,
        dataset: FastLongCTRDataset,
        feature_map,
        user_info_path: str | Path,
        item_info_path: str | Path,
        max_len: int = 50,
        use_history: bool = True,
    ):
        self.dataset_cols = dataset.cols
        # 固定至少长度 1，避免全空历史 batch 导致上层 topk / attention 报错
        self.max_len = max(1, int(max_len))
        self.use_history = bool(use_history)

        # 加载物品静态特征表，校验 item_index 严格为 0..N-1（第 0 行为全零 <PAD> 行）
        item_df = pl.read_parquet(item_info_path).sort("item_index")
        expected_idx = np.arange(len(item_df), dtype=np.int64)
        actual_idx = item_df["item_index"].to_numpy()
        if not np.array_equal(actual_idx, expected_idx):
            raise ValueError("item_info.parquet 的 item_index 必须为连续整数 0..N-1")

        self.item_cols: dict[str, np.ndarray] = {}
        for feat, spec in feature_map.features.items():
            if spec.get("source") == "item" and feat in item_df.columns:
                self.item_cols[feat] = np.ascontiguousarray(
                    item_df[feat].to_numpy(), dtype=np.int64
                )

        # 将所有用户的正样本历史序列拍平为 1D 连续数组 + 偏移量数组，避免 Python object array 开销
        if self.use_history:
            user_df = pl.read_parquet(user_info_path).sort("user_index")
            seqs = user_df["full_item_seq"].to_list()
            lengths = np.array([len(s) for s in seqs], dtype=np.int64)
            offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
            np.cumsum(lengths, out=offsets[1:])
            flat = np.empty(int(offsets[-1]), dtype=np.int64)
            for i, s in enumerate(seqs):
                if s:
                    flat[offsets[i] : offsets[i + 1]] = s
            self.seq_flat = flat
            self.seq_offsets = offsets
        else:
            self.seq_flat = None
            self.seq_offsets = None

    def __call__(self, indices):
        idx = np.asarray(indices, dtype=np.int64)
        bsz = len(idx)

        # 1. 取出当前 batch 的用户/上下文标量特征与标签
        batch_dict: dict[str, torch.Tensor] = {}
        for col, arr in self.dataset_cols.items():
            batch_dict[col] = torch.from_numpy(arr[idx])

        item_indices = self.dataset_cols["item_index"][idx]  # 形状: [B]

        # 2. 构造历史行为序列索引 [B, L] 和掩码 mask [B, L]（1 表示有效历史，0 表示 padding）
        if not self.use_history:
            # 纯非序列基线（如 DCNv2_nohist）：传入长度为 1 的全零掩码占位
            batch_seqs = np.zeros((bsz, 1), dtype=np.int64)
            mask = torch.zeros((bsz, 1), dtype=torch.float32)
        else:
            user_indices = self.dataset_cols["user_index"][idx]
            seq_lens = self.dataset_cols["seq_len"][idx]
            L = self.max_len
            # 左补零（pre-padding）：最近点击放在最右侧，兼容 SIM / TWIN 的短期兴趣切片
            batch_seqs = np.zeros((bsz, L), dtype=np.int64)
            offsets = self.seq_offsets
            flat = self.seq_flat
            for i in range(bsz):
                sl = int(seq_lens[i])
                if sl <= 0:
                    continue
                base = int(offsets[user_indices[i]])
                take = sl if sl < L else L
                start = base + sl - take
                batch_seqs[i, L - take :] = flat[start : base + sl]
            mask = torch.from_numpy((batch_seqs > 0).astype(np.float32))

        # 3. 将历史序列与候选目标物品拼接在最后一列：[B, L + 1] -> 展平为 [B * (L + 1)]
        #    这样模型只需查一次 Embedding 表，再按 [:, :-1]（历史）和 [:, -1]（候选）拆分
        all_items = np.empty((bsz, batch_seqs.shape[1] + 1), dtype=np.int64)
        all_items[:, :-1] = batch_seqs
        all_items[:, -1] = item_indices
        flat_items = all_items.reshape(-1)

        item_dict: dict[str, torch.Tensor] = {}
        for col, table in self.item_cols.items():
            item_dict[col] = torch.from_numpy(table[flat_items])

        return batch_dict, item_dict, mask


def build_longctr_loader(
    parquet_path: str | Path,
    user_info_path: str | Path,
    item_info_path: str | Path,
    feature_map,
    batch_size: int = 2048,
    shuffle: bool = False,
    num_workers: int = 4,
    max_len: int = 50,
    use_history: bool = True,
    pin_memory: bool = True,
    max_samples: int | None = None,
) -> DataLoader:
    """构建支持多进程预取与锁页内存的高速 LongCTR DataLoader。"""
    dataset = FastLongCTRDataset(parquet_path, feature_map, max_samples=max_samples)
    collator = FastBatchCollator(
        dataset=dataset,
        feature_map=feature_map,
        user_info_path=user_info_path,
        item_info_path=item_info_path,
        max_len=max_len,
        use_history=use_history,
    )
    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
    loader.num_samples = len(dataset)
    loader.num_batches = len(loader)
    return loader
