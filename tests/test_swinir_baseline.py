import json
import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from priorfuse.swinir import build_swinir,source_paths
from priorfuse.swinir_compat import DropPath


class SwinIRTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(2026)

    def test_upstream_model_source_only_changes_dependency_import(self):
        paths=source_paths()
        original=paths['official'].read_text()
        expected=original.replace('from timm.models.layers import DropPath, to_2tuple, trunc_normal_',
                                  'from priorfuse.swinir_compat import DropPath, to_2tuple, trunc_normal_')
        self.assertEqual(paths['adapted'].read_text(),expected)
        self.assertIn('Apache License',paths['license'].read_text())

    def test_padding_train_gradients_and_checkpoint_roundtrip(self):
        root=Path(__file__).resolve().parents[1]
        config=json.loads((root/'configs/baselines.json').read_text())['swinir']['model']
        config.update(img_size=16,embed_dim=24,depths=[2,2],num_heads=[3,3])
        model=build_swinir(config)
        x=torch.rand(2,1,15,19);target=torch.rand_like(x)
        y=model(x);self.assertEqual(y.shape,x.shape)
        (y-target).abs().mean().backward()
        for module in [model.conv_first,*model.layers,model.conv_after_body,model.conv_last]:
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None),0)
        clone=build_swinir(config);clone.load_state_dict(model.state_dict());model.eval();clone.eval()
        torch.testing.assert_close(model(x),clone(x),rtol=0,atol=0)
        with torch.no_grad():model.conv_last.weight.zero_();model.conv_last.bias.zero_()
        torch.testing.assert_close(model(x),x,rtol=0,atol=0)

    def test_stochastic_depth_per_sample_and_disabled_in_eval(self):
        module=DropPath(.5);x=torch.ones(64,8,8)
        out=module(x)
        self.assertTrue(set(out.unique().tolist()).issubset({0.,2.}))
        self.assertTrue((out==out[:,:1,:1]).all())
        module.eval();torch.testing.assert_close(module(x),x,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
