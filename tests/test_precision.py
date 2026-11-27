"""CPU numerical guard; real CUDA autocast still needs a GPU test."""
import unittest

import torch

from models.precision import FP32Sigmoid


class PrecisionTests(unittest.TestCase):
    def test_sigmoid_and_binary_loss_keep_extreme_gradients_finite(self):
        logits = torch.tensor([[-12.0], [12.0]], dtype=torch.float16, requires_grad=True)
        targets = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
        probabilities = FP32Sigmoid()(logits)
        self.assertEqual(probabilities.dtype, torch.float32)
        loss = torch.nn.functional.binary_cross_entropy(probabilities, targets)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().min().item(), 0.1)


if __name__ == "__main__":
    unittest.main()
