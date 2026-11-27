"""KuaiRand-1K 预处理产物的数据协议与防泄漏自动化单元测试。"""
import json
import os
from pathlib import Path
import unittest

import numpy as np
import polars as pl


DATA_DIR = Path(os.environ.get("KUAIRAND_PROCESSED_DIR", "data/processed/kuairand_1k"))

# 绝不允许出现在特征表中的曝光后事后反馈字段
FORBIDDEN_COLS = {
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


@unittest.skipUnless(
    (DATA_DIR / "audit.json").is_file(),
    f"未在 {DATA_DIR} 找到预处理产物，请先运行 scripts/prepare_kuairand.py。",
)
class TestKuaiRandLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = json.loads((DATA_DIR / "audit.json").read_text(encoding="utf-8"))
        cls.fmap = json.loads((DATA_DIR / "feature_map.json").read_text(encoding="utf-8"))
        cls.user_info = pl.read_parquet(DATA_DIR / "user_info.parquet")
        cls.item_info = pl.read_parquet(DATA_DIR / "item_info.parquet")
        cls.splits = {
            name: pl.read_parquet(DATA_DIR / f"{name}.parquet")
            for name in ("train", "valid", "test")
        }

    def test_no_forbidden_feedback_columns(self):
        """校验 feature_map 与三个切分表中均不包含任何事后反馈列。"""
        feat_names = set()
        for entry in self.fmap["features"]:
            feat_names.update(entry.keys())
        self.assertTrue(feat_names.isdisjoint(FORBIDDEN_COLS))
        for name, df in self.splits.items():
            self.assertTrue(
                set(df.columns).isdisjoint(FORBIDDEN_COLS),
                f"{name} 切分包含禁止的事后反馈列",
            )

    def test_chronological_splits_non_overlapping(self):
        """校验 train < valid < test 的毫秒时间戳严格单调无重叠（消除午夜分区偏移）。"""
        tr_max_t = int(self.splits["train"]["time_ms"].max())
        va_min_t = int(self.splits["valid"]["time_ms"].min())
        va_max_t = int(self.splits["valid"]["time_ms"].max())
        te_min_t = int(self.splits["test"]["time_ms"].min())
        self.assertLess(tr_max_t, va_min_t)
        self.assertLess(va_max_t, te_min_t)

    def test_item_padding_row_zero_invariant(self):
        """校验 item_info 第 0 行（<PAD> 占位行）全部字段严格为 0。"""
        row0 = self.item_info.row(0)
        self.assertTrue(all(v == 0 for v in row0), f"item_info 第 0 行必须全为 0，实际为 {row0}")

    def test_strict_no_time_travel_in_user_histories(self):
        """随机抽样 6 万条曝光，逐条校验用户历史最后一条时间戳严格小于曝光时刻 time_ms。"""
        user_times = [np.asarray(seq, dtype=np.int64) for seq in self.user_info["full_time_seq"].to_list()]
        # 校验每名用户的历史时间戳序列单调非递减
        for uid, tseq in enumerate(user_times):
            if len(tseq) > 1:
                self.assertTrue(np.all(tseq[:-1] <= tseq[1:]), f"用户 {uid} 历史序列未按时间排序")

        rng = np.random.default_rng(42)
        for name, df in self.splits.items():
            n = len(df)
            idx = rng.choice(n, size=min(20000, n), replace=False)
            sub = df[idx]
            u_arr = sub["user_index"].to_numpy()
            s_arr = sub["seq_len"].to_numpy()
            t_arr = sub["time_ms"].to_numpy()
            for u, sl, ts in zip(u_arr, s_arr, t_arr):
                tseq = user_times[int(u)]
                self.assertLessEqual(int(sl), len(tseq))
                if sl > 0:
                    # 纳入历史的最后一次点击必须严格早于当前曝光时刻
                    self.assertLess(
                        int(tseq[sl - 1]),
                        int(ts),
                        f"{name} 发现时间穿越: hist_t={tseq[sl - 1]} >= target_t={ts}",
                    )
                if sl < len(tseq):
                    # 紧随其后被排除的点击必须 >= 当前曝光时刻（确认未漏掉更早的历史）
                    self.assertGreaterEqual(
                        int(tseq[sl]),
                        int(ts),
                        f"{name} 历史截断不完整: next_t={tseq[sl]} < target_t={ts}",
                    )

    def test_vocab_bounds_and_oov_exists_in_valid_test(self):
        """校验编码 ID 未越界，且验证集存在映射到 <OOV>（索引 1）的冷启动视频。"""
        feat_specs = {}
        for entry in self.fmap["features"]:
            feat_specs.update(entry)

        for col, spec in feat_specs.items():
            if spec.get("type") != "categorical":
                continue
            vsize = spec["vocab_size"]
            if spec["source"] == "item":
                mx = int(self.item_info[col].max())
                mn = int(self.item_info[col].min())
            else:
                mx = max(int(df[col].max()) for df in self.splits.values())
                mn = min(int(df[col].min()) for df in self.splits.values())
            self.assertGreaterEqual(mn, 0, f"{col} 出现负编码")
            self.assertLess(mx, vsize, f"{col} 最大编码 {mx} >= vocab_size {vsize}")

        # 验证冷启动视频在 valid 中确实产生非零 OOV 比例
        vid_enc = self.item_info["video_id"].to_numpy()
        valid_vids = vid_enc[self.splits["valid"]["item_index"].to_numpy()]
        oov_rate = float((valid_vids == 1).mean())
        self.assertGreater(oov_rate, 0.0, "验证集预期存在冷启动视频映射至 OOV(1)")


if __name__ == "__main__":
    unittest.main()
