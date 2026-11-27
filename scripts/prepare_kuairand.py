"""KuaiRand-1K 数据预处理脚本：把原始快手日志清洗成可以直接喂给长序列 CTR 模型的格式。

【这段代码到底在干嘛？用人话总结成 5 步】
1. 筛数据：只留正常推荐流（is_rand == 0），扔掉快手故意随机乱塞的视频（is_rand == 1），
   因为随机视频和正常推荐的点击率分布完全不同，混在一起会干扰精排学习。
2. 按真实毫秒时间切分 Train / Valid / Test：
   为什么不用原始的 `date` 日期列切分？因为实测发现日志在午夜有约 49 分钟的落盘延迟，
   导致标着 5 月 2 号的日志里混进了 5 月 3 号凌晨的数据（训练集偷看了验证集未来！）。
   所以改用精确毫秒时间戳 `time_ms` 一刀切死：
     - 训练集（Train）：2022-05-03 00:00:00 之前
     - 验证集（Valid）：2022-05-03 00:00:00 ~ 2022-05-06 00:00:00
     - 测试集（Test） ：2022-05-06 00:00:00 之后
3. 给每个用户建“历史点赞/点击清单”，保证绝不偷看未来：
   - 把每个用户点击过的视频按时间从早到晚排好，存进 `user_info.parquet`。
   - 对每一条曝光，用二分查找算出“在这条曝光发生之前（严格早于，不含同一毫秒），
     用户一共点过多少个视频”，记为 `seq_len`。这样训练时只取前 `seq_len` 个，
     绝不会把当前视频或未来的视频混进历史里。
4. 只用训练集建词表（把字符串/大ID转成 0,1,2... 的整数编号）：
   - 为什么只用训练集统计？为了不提前偷看验证集/测试集里的新视频分布。
   - 编号 0 固定给 `<PAD>`（历史不够长时拿 0 补齐）。
   - 编号 1 固定给 `<OOV>`（训练集里没见过的新视频，或者只出现过 1~4 次的超冷门视频，
     统统归到 1 号，既防过拟合又省显存）。
   - 注意区分两个编号：`item_index` 只是商品表的“行号/页码”（用来查表，不进模型算 Embedding）；
     `video_id` 才是真正进模型查 Embedding 的视频 ID 特征。
5. 扔掉所有“曝光之后才知道的作弊列”：
   - 像播放时长（play_time_ms）、是否点赞（is_like）都是用户看完之后才产生的，
     系统决定要不要推荐的那一瞬间根本拿不到，放进输入就是考试偷看答案（标签泄漏）。
   - 同理，原始数据集里的 `item_statistics` 表统计了全时段热门度，也直接弃用。
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import polars as pl


# 用 UTC+8 午夜精确毫秒数做切分点（替代有 49 分钟跨天偏移的 date 列）：
#   训练集: time_ms <  2022-05-03 00:00:00+08:00 (1651507200000)
#   验证集: [2022-05-03 00:00:00+08:00, 2022-05-06 00:00:00+08:00)
#   测试集: time_ms >= 2022-05-06 00:00:00+08:00 (1651766400000)
TRAIN_END_TIME_MS = 1651507200000  # 不含边界
VALID_END_TIME_MS = 1651766400000  # 不含边界

# 严禁放进模型输入的“曝光后事后反馈列”
# 线上打分时用户还没看到视频，根本不可能知道点没点赞、看了几秒；放进去就是标签泄漏
# 工业界对这些列的合理用法:
# ① 当多目标学习（MTL）的额外标签（同时预测点击率、点赞率、完播率），而不是输入；
# ② 如果发生在过去的某次历史行为里，可以作为未来曝光的历史特征（比如“用户昨天点赞过的视频”），但绝不能作为当前这条曝光的输入。
FORBIDDEN_FEEDBACK_COLS = {
    "is_like",
    "is_follow",
    "is_comment",
    "is_forward",
    "is_hate",
    "long_view",
    "play_time_ms",
    "profile_stay_time",
    "comment_stay_time",
    "is_profile_enter",
    "is_rand",
}

# 用户画像特征（27 列：用户 ID、活跃度、粉丝数区间、以及快手脱敏的 18 个离散画像列）
USER_CAT_COLS = [
    "user_id",
    "user_active_degree",
    "is_lowactive_period",
    "is_live_streamer",
    "is_video_author",
    "follow_user_num_range",
    "fans_user_num_range",
    "friend_user_num_range",
    "register_days_range",
    "onehot_feat0",
    "onehot_feat1",
    "onehot_feat2",
    "onehot_feat3",
    "onehot_feat4",
    "onehot_feat5",
    "onehot_feat6",
    "onehot_feat7",
    "onehot_feat8",
    "onehot_feat9",
    "onehot_feat10",
    "onehot_feat11",
    "onehot_feat12",
    "onehot_feat13",
    "onehot_feat14",
    "onehot_feat15",
    "onehot_feat16",
    "onehot_feat17",
]

# 视频静态特征（9 列：视频发布时就固定的属性，不包含事后播放/点赞统计）
ITEM_RAW_CAT_COLS = [
    "video_id",
    "author_id",
    "video_type",
    "upload_type",
    "visible_status",
    "music_id",
    "music_type",
    "primary_tag",
    "duration_bucket",   # 视频时长分桶
]

# 这 3 列取值特别多（几十万到几百万个不同 ID），在训练集出现少于 5 次的归为 <OOV>（1 号）
HIGH_CARD_COLS = {"video_id", "author_id", "music_id"}
# 曝光发生那一刻就能知道的场景特征（在哪个页面 tab、几点钟、星期几）
CONTEXT_CAT_COLS = ["tab", "hour", "dayofweek"]


def sha256_file(path: Path) -> str:
    """给原始文件算一个指纹（SHA-256），确认每次实验用的是同一份原数据。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_vocab(series: pl.Series, min_count: int = 1) -> dict[str, int]:
    """用训练集建词表：把字符串取值映射成整数编号。

    编号规则：
      0 -> <PAD>（占位补齐用）
      1 -> <OOV>（没见过的新取值，或者出现次数 < min_count 的冷门取值）
      2, 3, 4... -> 正常高频取值（按出现次数从高到低编号）
    """
    vc = (
        series.cast(pl.Utf8)
        .fill_null("__NULL__")
        .value_counts(sort=True)
    )
    # Polars 的 value_counts 返回两列：[原列名, "count"]
    val_col, cnt_col = vc.columns[0], vc.columns[1]
    filtered = vc.filter(pl.col(cnt_col) >= min_count)
    keys = filtered[val_col].to_list()
    return {k: idx + 2 for idx, k in enumerate(keys)}


def map_with_vocab(series: pl.Series, vocab: dict[str, int]) -> np.ndarray:
    """用建好的词表把整列翻译成整数编号；词表里查不到的统一变成 1（<OOV>）。"""
    s = series.cast(pl.Utf8).fill_null("__NULL__")
    mapped = s.replace_strict(vocab, default=1, return_dtype=pl.Int32)
    return mapped.to_numpy()


def compute_duration_buckets(
    raw_duration: pl.Series,
    edges: np.ndarray,
) -> pl.Series:
    """把连续的视频时长（比如 15.3 秒）按训练集切好的分界点，分进 20 个离散桶里。"""
    vals = raw_duration.cast(pl.Float64, strict=False).to_numpy()
    buckets = np.zeros(len(vals), dtype=np.int32)
    valid = np.isfinite(vals) & (vals >= 0)
    # 0 号桶表示时长缺失或异常，1..20 号桶表示从短到长的时长区间
    buckets[valid] = np.searchsorted(edges, vals[valid], side="right") + 1
    return pl.Series("duration_bucket", buckets.astype(str))


def build_kuairand_1k(
    raw_dir: Path,
    out_dir: Path,
    min_high_card_count: int = 5,
    train_end_time_ms: int = TRAIN_END_TIME_MS,
    valid_end_time_ms: int = VALID_END_TIME_MS,
    tab_filter: str | None = None,
) -> dict:
    """主流程：读原表 -> 建行号索引 -> 仅在训练集建词表 -> 造防穿越历史 -> 输出三张表和审计报告。"""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    events_path = raw_dir / "events.parquet"
    users_path = raw_dir / "users.parquet"
    items_path = raw_dir / "items.parquet"

    print(f"[1/6] 正在从 {raw_dir} 加载 KuaiRand-1K 原始 Parquet 表 ...")
    # 只挑出曝光前合法可用的 7 列 + 标签 is_click，同时扔掉 is_rand == 1 的随机流量
    events = (
        pl.scan_parquet(events_path)
        .filter(pl.col("is_rand").cast(pl.Utf8) == "0")
        .select([
            pl.col("user_id").cast(pl.Utf8),
            pl.col("video_id").cast(pl.Utf8),
            pl.col("date").cast(pl.Int32),
            pl.col("hourmin").cast(pl.Int32),
            pl.col("time_ms").cast(pl.Int64),
            pl.col("tab").cast(pl.Utf8),
            pl.col("is_click").cast(pl.Int8),
        ])
    )
    if tab_filter is not None:
        events = events.filter(pl.col("tab") == str(tab_filter))
    events = events.collect()

    n_total = len(events)
    print(f"    已加载标准推荐流曝光样本: {n_total:,} 条 ({time.time() - t0:.1f}s)")

    # 从时间里拆出“几点钟（0~23）”和“星期几（1~7）”作为场景特征
    events = events.with_columns([
        (pl.col("hourmin") // 100).cast(pl.Utf8).alias("hour"),
        pl.col("date")
        .cast(pl.Utf8)
        .str.strptime(pl.Date, "%Y%m%d")
        .dt.weekday()
        .cast(pl.Utf8)
        .alias("dayofweek"),
    ])

    # 按用户和时间排好序，保证每次跑脚本生成的编号和顺序 100% 一致
    events = events.sort(["user_id", "time_ms", "video_id"])

    # 给用户编“行号” user_index (0..999)，给视频编“行号” item_index (1..437万，0 号留给空位 <PAD>)
    # 注意：这俩只是查数组用的行号，不会直接喂给模型当特征
    print("[2/6] 正在构建 user_index 与 item_index 查表行号 ...")
    users_df = pl.read_parquet(users_path).select(
        [pl.col(c).cast(pl.Utf8).fill_null("__NULL__") for c in USER_CAT_COLS]
    )
    unique_users = sorted(events["user_id"].unique().to_list())
    user_to_idx = {u: i for i, u in enumerate(unique_users)}

    # 只保留曝光里实际出现过的视频，节省内存
    unique_videos = sorted(events["video_id"].unique().to_list())
    video_to_item_idx = {v: i + 1 for i, v in enumerate(unique_videos)}  # 0 留给 <PAD>

    events = events.with_columns([
        pl.col("user_id").replace_strict(user_to_idx, return_dtype=pl.Int32).alias("user_index"),
        pl.col("video_id").replace_strict(video_to_item_idx, return_dtype=pl.Int32).alias("item_index"),
    ])

    # 读取视频本身的基本属性（作者、类型、音乐、时长、标签），不读可能泄漏未来的统计表
    items_raw = pl.read_parquet(items_path).select([
        pl.col("video_id").cast(pl.Utf8),
        pl.col("author_id").cast(pl.Utf8).fill_null("__NULL__"),
        pl.col("video_type").cast(pl.Utf8).fill_null("__NULL__"),
        pl.col("upload_type").cast(pl.Utf8).fill_null("__NULL__"),
        pl.col("visible_status").cast(pl.Utf8).fill_null("__NULL__"),
        pl.col("video_duration").cast(pl.Utf8),
        pl.col("music_id").cast(pl.Utf8).fill_null("__NULL__"),
        pl.col("music_type").cast(pl.Utf8).fill_null("__NULL__"),
        pl.col("tag").cast(pl.Utf8).fill_null("__NULL__"),
    ]).unique(subset=["video_id"], keep="first")

    # 一个视频可能有多个标签（如 "12,35,7"），取第一个作为主类目标签 primary_tag
    items_raw = items_raw.with_columns(
        pl.col("tag").str.split(",").list.first().fill_null("__NULL__").alias("primary_tag")
    ).drop("tag")

    # 按 item_index = 1..N_videos 的顺序把视频属性对齐排好
    item_skeleton = pl.DataFrame({
        "item_index": np.arange(1, len(unique_videos) + 1, dtype=np.int32),
        "video_id": unique_videos,
    })
    items_aligned = item_skeleton.join(items_raw, on="video_id", how="left")

    # ===== 关键防泄漏步骤：只用训练集数据来算“时长分桶边界”和“全部特征词表” =====
    print("[3/6] 正在仅用训练集统计词表与时长分桶边界 ...")
    train_mask = events["time_ms"] < train_end_time_ms
    train_events = events.filter(train_mask)
    train_item_indices = train_events["item_index"].to_numpy()

    # 只拿训练集里曝光过的视频时长，按 5%, 10%, ..., 95% 分位数切出 20 个时长桶
    all_dur = items_aligned["video_duration"].cast(pl.Float64, strict=False).to_numpy()
    train_dur = all_dur[train_item_indices - 1]
    train_dur_valid = train_dur[np.isfinite(train_dur) & (train_dur >= 0)]
    dur_edges = np.quantile(train_dur_valid, np.linspace(0.05, 0.95, 19))
    dur_edges = np.unique(dur_edges)

    items_aligned = items_aligned.with_columns(
        compute_duration_buckets(items_aligned["video_duration"], dur_edges)
    ).drop("video_duration")

    # 按 user_index = 0..999 对齐用户静态画像
    user_skeleton = pl.DataFrame({
        "user_index": np.arange(len(unique_users), dtype=np.int32),
        "user_id": unique_users,
    })
    users_aligned = user_skeleton.join(users_df, on="user_id", how="left")

    vocabs: dict[str, dict[str, int]] = {}
    vocab_sizes: dict[str, int] = {}

    # 1) 场景特征词表（只在训练集统计）
    for col in CONTEXT_CAT_COLS:
        v = fit_vocab(train_events[col], min_count=1)
        vocabs[col] = v
        vocab_sizes[col] = len(v) + 2  # +2 是把 0(<PAD>) 和 1(<OOV>) 算进去

    # 2) 用户特征词表（只在训练集统计）
    train_user_indices = train_events["user_index"].to_numpy()
    for col in USER_CAT_COLS:
        col_vals = users_aligned[col].cast(pl.Utf8).fill_null("__NULL__").to_numpy()
        train_col_series = pl.Series(col, col_vals[train_user_indices])
        v = fit_vocab(train_col_series, min_count=1)
        vocabs[col] = v
        vocab_sizes[col] = len(v) + 2

    # 3) 视频特征词表（只在训练集统计；video_id/author_id/music_id 出现少于 5 次的进 <OOV>）
    for col in ITEM_RAW_CAT_COLS:
        col_vals = items_aligned[col].cast(pl.Utf8).fill_null("__NULL__").to_numpy()
        train_col_series = pl.Series(col, col_vals[train_item_indices - 1])
        mc = min_high_card_count if col in HIGH_CARD_COLS else 1
        v = fit_vocab(train_col_series, min_count=mc)
        vocabs[col] = v
        vocab_sizes[col] = len(v) + 2

    print("    各字段词表大小:", vocab_sizes)

    # 生成 item_info.parquet：第 0 行全填 0（代表“空视频 <PAD>”），第 1~N 行是所有视频编码后的特征
    print("[4/6] 正在生成 item_info 查表文件与每个用户的历史点击清单 ...")
    item_encoded_cols: dict[str, np.ndarray] = {
        "item_index": np.arange(0, len(unique_videos) + 1, dtype=np.int32)
    }
    for col in ITEM_RAW_CAT_COLS:
        enc = map_with_vocab(items_aligned[col], vocabs[col])
        padded = np.zeros(len(unique_videos) + 1, dtype=np.int32)
        padded[1:] = enc
        item_encoded_cols[col] = padded
    item_info_df = pl.DataFrame(item_encoded_cols)
    item_info_df.write_parquet(out_dir / "item_info.parquet")

    # 编码用户静态特征，方便后面按 user_index 直接贴回主表
    user_encoded_cols: dict[str, np.ndarray] = {}
    for col in USER_CAT_COLS:
        user_encoded_cols[col] = map_with_vocab(users_aligned[col], vocabs[col])

    # ===== 核心防穿越历史构造 =====
    # 先把全部曝光按 (用户行号, 毫秒时间) 排好序，让同一个用户的记录紧挨在一起且按时间递增
    events = events.sort(["user_index", "time_ms", "item_index"])
    u_arr = events["user_index"].to_numpy()
    i_arr = events["item_index"].to_numpy()
    t_arr = events["time_ms"].to_numpy()
    y_arr = events["is_click"].to_numpy()

    n_users = len(unique_users)
    full_item_seqs: list[list[int]] = []
    full_time_seqs: list[list[int]] = []
    seq_lens = np.zeros(len(events), dtype=np.int32)

    # 找到每个用户在排序数组中的起始位置和结束位置，逐个用户处理
    boundaries = np.searchsorted(u_arr, np.arange(n_users + 1))
    for uid in range(n_users):
        start, end = int(boundaries[uid]), int(boundaries[uid + 1])
        u_items = i_arr[start:end]
        u_times = t_arr[start:end]
        u_clicks = y_arr[start:end]

        # 只把用户真正点过（is_click == 1）的视频记进该用户的历史清单
        pos_mask = u_clicks == 1
        pos_items = u_items[pos_mask]
        pos_times = u_times[pos_mask]

        # 用二分查找算出：在每条曝光发生的那个毫秒之前（严格小于 <），用户点过几个视频
        # side='left' 保证：当前这条视频本身、以及同一毫秒的并发视频，绝对不会被算进历史里！
        u_seq_lens = np.searchsorted(pos_times, u_times, side="left").astype(np.int32)
        seq_lens[start:end] = u_seq_lens

        full_item_seqs.append(pos_items.tolist())
        full_time_seqs.append(pos_times.tolist())

    # 存成 user_info.parquet（同时存下 full_time_seq，方便后面单元测试核查绝无时间穿越）
    user_info_df = pl.DataFrame({
        "user_index": np.arange(n_users, dtype=np.int32),
        "full_item_seq": full_item_seqs,
        "full_time_seq": full_time_seqs,
    })
    user_info_df.write_parquet(out_dir / "user_info.parquet")

    # 组装主表并按精确毫秒边界切出 train / valid / test 三个文件
    print("[5/6] 正在写出 train / valid / test Parquet 文件 ...")
    enc_data: dict[str, np.ndarray] = {
        "user_index": u_arr.astype(np.int32),
        "item_index": i_arr.astype(np.int32),
        "seq_len": seq_lens,
        "time_ms": t_arr.astype(np.int64),
        "date": events["date"].to_numpy().astype(np.int32),
        "is_click": y_arr.astype(np.int8),
    }
    for col in CONTEXT_CAT_COLS:
        enc_data[col] = map_with_vocab(events[col], vocabs[col])
    for col in USER_CAT_COLS:
        enc_data[col] = user_encoded_cols[col][u_arr]

    full_enc_df = pl.DataFrame(enc_data)
    train_df = full_enc_df.filter(pl.col("time_ms") < train_end_time_ms)
    valid_df = full_enc_df.filter(
        (pl.col("time_ms") >= train_end_time_ms) & (pl.col("time_ms") < valid_end_time_ms)
    )
    test_df = full_enc_df.filter(pl.col("time_ms") >= valid_end_time_ms)

    train_df.write_parquet(out_dir / "train.parquet")
    valid_df.write_parquet(out_dir / "valid.parquet")
    test_df.write_parquet(out_dir / "test.parquet")

    # 生成 FuxiCTR 需要的特征说明书 feature_map.json，告诉模型每个字段的词表大小和归属
    print("[6/6] 正在写出 feature_map.json 与数据审计报告 audit.json ...")
    features_list = []
    # 1) 用户特征和场景特征（存在主表 train/valid/test.parquet 里）
    for col in USER_CAT_COLS:
        features_list.append({
            col: {
                "source": "user",
                "type": "categorical",
                "vocab_size": int(vocab_sizes[col]),
                "padding_idx": 0,
                "oov_idx": 1,
            }
        })
    for col in CONTEXT_CAT_COLS:
        features_list.append({
            col: {
                "source": "context",
                "type": "categorical",
                "vocab_size": int(vocab_sizes[col]),
                "padding_idx": 0,
                "oov_idx": 1,
            }
        })
    # 2) 查表用的行号和长度（标成 meta，模型看到 meta 就会跳过，绝不给它们建 Embedding 表）
    for meta_col in ["user_index", "item_index", "seq_len"]:
        features_list.append({
            meta_col: {
                "source": "meta",
                "type": "meta",
                "dtype": "int",
            }
        })
    # 3) 视频特征（存在 item_info.parquet 里，候选视频和历史序列里的视频共用同一张 Embedding 表）
    for col in ITEM_RAW_CAT_COLS:
        features_list.append({
            col: {
                "source": "item",
                "type": "categorical",
                "vocab_size": int(vocab_sizes[col]),
                "padding_idx": 0,
                "oov_idx": 1,
            }
        })

    feature_map_json = {
        "dataset_id": out_dir.name,
        "num_fields": len(USER_CAT_COLS) + len(CONTEXT_CAT_COLS) + len(ITEM_RAW_CAT_COLS),
        "total_features": sum(vocab_sizes.values()),
        "input_length": len(USER_CAT_COLS) + len(CONTEXT_CAT_COLS) + len(ITEM_RAW_CAT_COLS),
        "labels": ["is_click"],
        "features": features_list,
    }
    (out_dir / "feature_map.json").write_text(
        json.dumps(feature_map_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    def split_stats(df: pl.DataFrame) -> dict:
        sl = df["seq_len"].to_numpy()
        return {
            "rows": int(len(df)),
            "positive_rate": float(df["is_click"].mean()),
            "unique_users": int(df["user_index"].n_unique()),
            "unique_items": int(df["item_index"].n_unique()),
            "min_date": int(df["date"].min()),
            "max_date": int(df["date"].max()),
            "min_time_ms": int(df["time_ms"].min()),
            "max_time_ms": int(df["time_ms"].max()),
            "empty_seq_rate": float((sl == 0).mean()),
            "seq_len_p50": float(np.percentile(sl, 50)),
            "seq_len_p90": float(np.percentile(sl, 90)),
            "seq_len_max": int(sl.max()),
        }

    # 顺便统计各推荐页面（tab）的流量和点击率，方便面试讲清数据口径
    tab_ctr = (
        events.group_by("tab")
        .agg([
            pl.len().alias("count"),
            pl.col("is_click").mean().alias("ctr"),
        ])
        .sort("count", descending=True)
        .head(10)
        .to_dicts()
    )

    audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": "KuaiRand-1K (valeriol29/KuaiRand-Star/1k parquet mirror of official KuaiRand-1K)",
        "filter": {"is_rand": "0", "tab_filter": tab_filter},
        "excluded_feedback_cols": sorted(FORBIDDEN_FEEDBACK_COLS),
        "excluded_tables": ["item_statistics.parquet (存在潜在未来全局热度泄漏风险)"],
        "split_protocol": {
            "split_key": "time_ms（UTC+8 精确午夜边界，消除原始 date 列约 49 分钟分区偏移）",
            "train_end_time_ms_exclusive": train_end_time_ms,
            "valid_end_time_ms_exclusive": valid_end_time_ms,
            "history_rule": "严格早于曝光时刻的正样本点击（searchsorted side='left'，保证 hist_time_ms < target_time_ms）",
            "vocab_rule": f"仅训练集拟合；高基数 ID {sorted(HIGH_CARD_COLS)} 设 min_count={min_high_card_count}；0=PAD, 1=OOV",
        },
        "duration_quantile_edges": [float(x) for x in dur_edges],
        "vocab_sizes": vocab_sizes,
        "splits": {
            "train": split_stats(train_df),
            "valid": split_stats(valid_df),
            "test": split_stats(test_df),
        },
        "top_tabs_ctr": tab_ctr,
        "elapsed_seconds": round(time.time() - t0, 2),
        "raw_sha256": {
            "events.parquet": sha256_file(events_path),
            "items.parquet": sha256_file(items_path),
            "users.parquet": sha256_file(users_path),
        },
    }
    (out_dir / "audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"预处理完成，耗时 {audit['elapsed_seconds']}s！结果已保存至 {out_dir}")
    print(json.dumps(audit["splits"], indent=2))
    return audit


def main():
    parser = argparse.ArgumentParser(description="将 KuaiRand-1K 预处理为严格防穿越的 LongCTR 格式")
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw/kuairand_1k"))
    parser.add_argument("--out_dir", type=Path, default=Path("data/processed/kuairand_1k"))
    parser.add_argument("--min_high_card_count", type=int, default=5)
    parser.add_argument("--train_end_time_ms", type=int, default=TRAIN_END_TIME_MS)
    parser.add_argument("--valid_end_time_ms", type=int, default=VALID_END_TIME_MS)
    parser.add_argument("--tab_filter", type=str, default=None)
    args = parser.parse_args()
    build_kuairand_1k(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        min_high_card_count=args.min_high_card_count,
        train_end_time_ms=args.train_end_time_ms,
        valid_end_time_ms=args.valid_end_time_ms,
        tab_filter=args.tab_filter,
    )


if __name__ == "__main__":
    main()
