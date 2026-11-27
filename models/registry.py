"""项目显式模型注册表：统一管理已接入的经典精排、长序列精排与自研 Token Mixing 模型。"""
from importlib import import_module

MODEL_CLASSES = {
    # 阶段 0：冒烟测试基线
    "DeepFM": ("model_zoo.DeepFM.DeepFM_torch.src", "DeepFM"),
    # 阶段 1：FuxiCTR LongCTR 经典特征交互与长序列基线
    "LongDCNv2": ("model_zoo.LongCTR.DCNv2.DCNv2", "DCNv2"),
    "LongDIN": ("model_zoo.LongCTR.DIN.DIN", "DIN"),
    "LongSIM": ("model_zoo.LongCTR.SIM.SIM", "SIM"),
    "LongTWIN": ("model_zoo.LongCTR.TWIN.TWIN", "TWIN"),
    # 阶段 2/3：自研 RankMixer 与长序列双向融合（轻量 MixFormer）
    "RankMixerCTR": ("models.rankmixer", "RankMixerCTR"),
    "LongSeqRankMixer": ("models.rankmixer", "LongSeqRankMixer"),
    "LiteMixFormer": ("models.rankmixer", "LiteMixFormer"),
}


def model_class(name):
    if name not in MODEL_CLASSES:
        raise ValueError(f"模型 {name!r} 尚未注册；当前可用: {sorted(MODEL_CLASSES)}")
    module_name, class_name = MODEL_CLASSES[name]
    return getattr(import_module(module_name), class_name)
