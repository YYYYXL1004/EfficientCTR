"""RankMixer 与 LiteMixFormer 核心模块单元测试（数学等价性、形状、梯度与空历史稳定性）。"""
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party" / "FuxiCTR"
sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(ROOT))

from fuxictr.features import FeatureMap
from models.rankmixer import (
    LiteMixFormer,
    LongSeqRankMixer,
    LowRankCrossHighway,
    MultiHeadTokenMixer,
    PerTokenFFN,
    RankMixerCTR,
)


def _make_dummy_feature_map() -> FeatureMap:
    """构造与 KuaiRand-1K 语义分组结构一致的极简 FeatureMap，用于 CPU 毫秒级单测。"""
    fmap = FeatureMap(dataset_id="dummy_kuairand", data_dir=".")
    fmap.labels = ["is_click"]
    fmap.group_id = "user_index"
    specs = {
        "user_id": {"source": "user", "type": "categorical", "vocab_size": 20, "padding_idx": 0},
        "onehot_feat0": {"source": "user", "type": "categorical", "vocab_size": 8, "padding_idx": 0},
        "onehot_feat1": {"source": "user", "type": "categorical", "vocab_size": 8, "padding_idx": 0},
        "tab": {"source": "context", "type": "categorical", "vocab_size": 6, "padding_idx": 0},
        "user_index": {"source": "meta", "type": "meta", "dtype": "int"},
        "item_index": {"source": "meta", "type": "meta", "dtype": "int"},
        "seq_len": {"source": "meta", "type": "meta", "dtype": "int"},
        "video_id": {"source": "item", "type": "categorical", "vocab_size": 50, "padding_idx": 0},
        "primary_tag": {"source": "item", "type": "categorical", "vocab_size": 15, "padding_idx": 0},
    }
    fmap.features = specs
    fmap.num_fields = 6
    fmap.total_features = sum(s.get("vocab_size", 0) for s in specs.values())
    fmap.input_length = 6
    return fmap


def _make_dummy_batch(bsz: int = 4, seq_len: int = 12, empty_history: bool = False):
    """构造与 FastLongCTRDataLoader 完全一致的 (batch_dict, item_dict, mask) 测试批次。"""
    torch.manual_seed(42)
    batch_dict = {
        "user_id": torch.randint(1, 20, (bsz,)),
        "onehot_feat0": torch.randint(1, 8, (bsz,)),
        "onehot_feat1": torch.randint(1, 8, (bsz,)),
        "tab": torch.randint(1, 6, (bsz,)),
        "user_index": torch.arange(bsz),
        "item_index": torch.randint(1, 50, (bsz,)),
        "seq_len": torch.zeros(bsz, dtype=torch.long) if empty_history else torch.full((bsz,), seq_len),
        "is_click": torch.randint(0, 2, (bsz,)).float(),
    }
    n_items = bsz * (seq_len + 1)
    item_dict = {
        "video_id": torch.randint(1, 50, (n_items,)),
        "primary_tag": torch.randint(1, 15, (n_items,)),
    }
    if empty_history:
        mask = torch.zeros((bsz, seq_len), dtype=torch.float32)
    else:
        mask = torch.ones((bsz, seq_len), dtype=torch.float32)
        mask[0, :4] = 0.0  # 模拟左补零（pre-padding）
    return batch_dict, item_dict, mask


class TestRankMixerModules(unittest.TestCase):
    def test_multihead_token_mixer_exact_permutation(self):
        """用小整数张量严格验证无参 Token Mixing 的通道重排语义。"""
        # B=1, T=4, D=8 (每头 2 维): 原 token t 的第 h 个 head 值为 (t*10 + h)
        mixer = MultiHeadTokenMixer(num_tokens=4, token_dim=8, use_mixing=True)
        x = torch.zeros(1, 4, 8)
        for t in range(4):
            for h in range(4):
                x[0, t, 2 * h : 2 * h + 2] = t * 10 + h

        y = mixer(x)
        self.assertEqual(tuple(y.shape), (1, 4, 8))
        # 新 token h 必须依次拼接原 token 0,1,2,3 的第 h 个 head
        for h in range(4):
            expected = torch.tensor([0 * 10 + h, 0 * 10 + h, 10 + h, 10 + h, 20 + h, 20 + h, 30 + h, 30 + h], dtype=torch.float32)
            self.assertTrue(torch.equal(y[0, h], expected), f"新 token {h} 重排不匹配: {y[0, h]} vs {expected}")

    def test_per_token_ffn_einsum_matches_loop(self):
        """验证 einsum 并行 PerTokenFFN 与逐 Token 独立 Linear 循环在数值上逐位等价。"""
        torch.manual_seed(7)
        bsz, n_tok, dim = 5, 8, 16
        pffn = PerTokenFFN(num_tokens=n_tok, token_dim=dim, ffn_mult=2, dropout=0.0, shared_ffn=False)
        pffn.eval()
        x = torch.randn(bsz, n_tok, dim)

        out_einsum = pffn(x)
        # 逐 Token 手工前向对比
        out_loop = []
        for t in range(n_tok):
            xt = x[:, t, :]  # [B, D]
            ht = torch.nn.functional.gelu(xt @ pffn.w1[t] + pffn.b1[t])
            yt = ht @ pffn.w2[t] + pffn.b2[t]
            out_loop.append(yt)
        out_loop = torch.stack(out_loop, dim=1)
        self.assertTrue(torch.allclose(out_einsum, out_loop, rtol=1e-5, atol=1e-6))

    def test_low_rank_cross_highway_exact_formula(self):
        """验证 LowRankCrossHighway 严格满足 x_{l+1} = x_0 * (U_l(V_l(x_l)) + b_l) + x_l。"""
        torch.manual_seed(11)
        cross = LowRankCrossHighway(input_dim=12, out_dim=8, num_layers=2, low_rank=4, dropout=0.0)
        cross.eval()
        x_raw = torch.randn(3, 12)
        out = cross(x_raw)

        x0 = cross.in_norm(x_raw)
        xl = x0
        for l in range(2):
            xl = x0 * (xl @ cross.v_layers[l].weight.t() @ cross.u_layers[l].weight.t() + cross.u_layers[l].bias) + xl
        expected = cross.proj(xl)
        self.assertEqual(tuple(out.shape), (3, 8))
        self.assertTrue(torch.allclose(out, expected, rtol=1e-5, atol=1e-6))

    def test_seq_grad_decoupling_blocks_history_only_item_grad(self):
        """验证 seq_grad_scale=0.0 时仅阻断历史序列对共享物品 Embedding 表的梯度，主塔与序列编码器仍正常更新。"""
        fmap = _make_dummy_feature_map()
        model = LongSeqRankMixer(
            fmap,
            optimizer="adam",
            loss="binary_crossentropy",
            learning_rate=1e-3,
            embedding_dim=8,
            token_dim=32,
            num_layers=1,
            ffn_mult=2,
            num_heads=4,
            short_seq_len=4,
            topk=4,
            net_dropout=0.0,
            use_cross_highway=True,
            cross_layers=1,
            cross_rank=8,
            seq_grad_scale=0.0,
            gpu=-1,
        )
        batch = _make_dummy_batch(bsz=2, seq_len=6, empty_history=False)
        # 历史全用 video_id=10，目标全用 video_id=20，彻底隔离两者在共享表中的行号
        vid = batch[1]["video_id"].view(2, 7)
        vid[:, :-1] = 10
        vid[:, -1] = 20
        batch[1]["video_id"] = vid.reshape(-1)

        out = model(batch)
        loss = model.compute_loss(out, model.get_labels(batch))
        loss.backward()

        vid_weight = model.embedding_layer.embedding_layers["video_id"].weight
        self.assertIsNotNone(vid_weight.grad)
        # 仅出现在历史里的 id=10 必须严格 0 梯度；出现在目标里的 id=20 必须有非零梯度
        self.assertEqual(torch.count_nonzero(vid_weight.grad[10]).item(), 0)
        self.assertGreater(torch.count_nonzero(vid_weight.grad[20]).item(), 0)
        # 序列编码器自身参数必须正常收到梯度
        seq_grads = [p.grad for p in model.seq_encoder.parameters() if p.grad is not None]
        self.assertTrue(any(torch.count_nonzero(g).item() > 0 for g in seq_grads))

    def test_end_to_end_models_forward_backward_and_empty_history(self):
        """验证 RankMixerCTR / LongSeqRankMixer / LiteMixFormer 的前反向、非零梯度及全空历史零 NaN。"""
        fmap = _make_dummy_feature_map()
        common = dict(
            optimizer="adam",
            loss="binary_crossentropy",
            learning_rate=1e-3,
            embedding_dim=8,
            num_layers=2,
            ffn_mult=2,
            net_dropout=0.0,
            gpu=-1,
        )
        cases = [
            (RankMixerCTR, {**common, "token_dim": 24}),  # 6 非序列组整除 24
            (RankMixerCTR, {**common, "token_dim": 24, "use_cross_highway": True, "cross_layers": 2, "cross_rank": 8}),
            (LongSeqRankMixer, {**common, "token_dim": 32, "num_heads": 4, "short_seq_len": 6, "topk": 6}),
            (LongSeqRankMixer, {**common, "token_dim": 32, "num_heads": 4, "short_seq_len": 6, "topk": 6, "use_cross_highway": True, "cross_layers": 2, "cross_rank": 8}),
            (LiteMixFormer, {**common, "token_dim": 32, "num_heads": 4, "short_seq_len": 6, "topk": 6}),
        ]

        for cls, cfg in cases:
            with self.subTest(model=cls.__name__):
                model = cls(fmap, **cfg)
                # 1) 正常带历史批次：检查输出形状、有限损失与非零梯度
                batch = _make_dummy_batch(bsz=4, seq_len=12, empty_history=False)
                out = model(batch)
                y_pred = out["y_pred"]
                self.assertEqual(tuple(y_pred.shape), (4, 1))
                self.assertTrue(torch.isfinite(y_pred).all())
                loss = model.compute_loss(out, model.get_labels(batch))
                loss.backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertTrue(len(grads) > 0 and all(torch.isfinite(g).all() for g in grads))
                self.assertTrue(any(torch.count_nonzero(g).item() > 0 for g in grads))

                # 2) 全空历史批次（mask 全 0）：必须严格无 NaN
                model.eval()
                empty_batch = _make_dummy_batch(bsz=4, seq_len=12, empty_history=True)
                with torch.no_grad():
                    empty_pred = model(empty_batch)["y_pred"]
                self.assertTrue(torch.isfinite(empty_pred).all(), f"{cls.__name__} 空历史输出出现 NaN/Inf")


if __name__ == "__main__":
    unittest.main()
