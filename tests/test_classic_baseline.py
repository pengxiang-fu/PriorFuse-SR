import sys
from pathlib import Path
import unittest
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from priorfuse.classic_baseline import VDSR


class ClassicBaselineTests(unittest.TestCase):
    def test_image_residual_identity_and_rectangular_shape(self):
        model=VDSR()
        nn.init.zeros_(model.residual[-1].weight)
        image=torch.rand(2,1,17,23)
        torch.testing.assert_close(model(image),image,rtol=0,atol=0)

    def test_20_layers_all_receive_gradients(self):
        torch.set_num_threads(1)
        model=VDSR();convs=[m for m in model.modules() if isinstance(m,nn.Conv2d)]
        self.assertEqual(len(convs),20)
        self.assertTrue(all(m.bias is None for m in convs))
        pred=model(torch.rand(1,1,24,24));pred.square().mean().backward()
        self.assertTrue(all(m.weight.grad is not None and torch.isfinite(m.weight.grad).all()
                            and m.weight.grad.abs().sum()>0 for m in convs))
        self.assertEqual(sum(p.numel() for p in model.parameters()),664704)


if __name__=='__main__':unittest.main()
