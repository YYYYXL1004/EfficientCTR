"""Precision utilities used by the optional CUDA training adapter."""
import torch


class FP32Sigmoid(torch.nn.Module):
    """Evaluate sigmoid in float32 so probability-space BCE backward is safe."""
    def forward(self, logits):
        return torch.sigmoid(logits.float())
