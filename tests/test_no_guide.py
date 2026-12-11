import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from priorfuse.model import PriorFuseSR
from priorfuse.variants import build_model


def config():
    return {'model':dict(dim=8,heads=2,window=4,encoder_depths=[2],decoder_depths=[2],codebook_size=16,vq_chunk=17,channel_normalization='cosine_softmax'),
            'variant':dict(version=7,mode='no_guide')}


class NoGuideTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(2026)

    def test_same_parameters_HR_forward_and_strict_initialization(self):
        cfg=config();base=PriorFuseSR(cfg['model']).set_stage(1).eval();ab=build_model(cfg).set_stage(1).eval()
        ab.load_state_dict(base.state_dict(),strict=True)
        self.assertEqual(sum(p.numel() for p in base.parameters()),sum(p.numel() for p in ab.parameters()))
        x=torch.rand(2,1,16,20);torch.testing.assert_close(base(x)[0],ab(x)[0],rtol=0,atol=0)

    def test_stage2_equals_zero_prior_and_ignores_codebook_values(self):
        cfg=config();base=PriorFuseSR(cfg['model']).set_stage(2).eval();ab=build_model(cfg).set_stage(2).eval();ab.load_state_dict(base.state_dict())
        x=torch.rand(1,1,16,20)
        hook=base.quantizer.register_forward_hook(lambda mod,args,out:(torch.zeros_like(out[0]),out[1],out[2]))
        torch.testing.assert_close(base(x)[0],ab(x)[0],rtol=0,atol=0);hook.remove()
        before=ab(x)[0].detach()
        with torch.no_grad():ab.quantizer.embedding.weight.normal_(0,100)
        torch.testing.assert_close(ab(x)[0],before,rtol=0,atol=0)

    def test_trainable_backbone_receives_gradients_codebook_frozen(self):
        ab=build_model(config()).set_stage(2)
        x=torch.rand(2,1,16,20);target=torch.rand_like(x)
        (ab(x)[0]-target).abs().mean().backward()
        for name in ('sfe','encoder','fusion','decoder','reconstruct'):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in getattr(ab,name).parameters() if p.grad is not None),0)
        self.assertFalse(ab.quantizer.embedding.weight.requires_grad)
        self.assertIsNone(ab.quantizer.embedding.weight.grad)


if __name__=='__main__':unittest.main()
