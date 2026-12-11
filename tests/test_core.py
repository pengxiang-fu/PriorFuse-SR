"""Physics, gradient routing, leakage, and deterministic resume checks."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.nn import functional as F
from cpnet.model import CPNet, VectorQuantizer, CCAFM, WindowMSA, partition, reverse
from cpnet.data import central_mask, kspace_degrade, IXISlices, StepSampler
from cpnet.io import save_checkpoint

torch.set_num_threads(1)


def tiny_config():
    return dict(dim=8, heads=2, window=4, encoder_depths=[2], decoder_depths=[2],
                codebook_size=16, vq_chunk=7, channel_normalization='cosine_softmax')


class FourierTests(unittest.TestCase):
    def test_grid_bandwidth_and_constant_gain(self):
        x = np.full((32, 40), .37, np.float32)
        for scale in (2, 4):
            y = kspace_degrade(x, scale)
            self.assertEqual(y.shape, x.shape)
            np.testing.assert_allclose(y, x, atol=1e-7)
            self.assertEqual(central_mask(x.shape, scale).sum(), x.size / scale ** 2)

    def test_known_low_and_high_sinusoids(self):
        t = np.arange(32)[None, :]
        low = np.broadcast_to(np.cos(2 * np.pi * t / 32), (32, 32)).astype(np.float32)
        high = np.broadcast_to(np.cos(2 * np.pi * 12 * t / 32), (32, 32)).astype(np.float32)
        np.testing.assert_allclose(kspace_degrade(low, 4, 'real'), low, atol=1e-6)
        np.testing.assert_allclose(kspace_degrade(high, 4, 'real'), 0, atol=1e-6)

    def test_full_slice_degradation_precedes_crop(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            x = np.random.default_rng(17).random((1, 32, 32), dtype=np.float32)
            np.save(p / 'subject.npy', x)
            (p / 'manifest.json').write_text(json.dumps({'subjects': [
                {'id': 'fixture', 'split': 'train', 'slices': [0], 'cache': str(p / 'subject.npy')}]}))
            ds = IXISlices(p / 'manifest.json', 'train', scale=4, patch=16, seed=23)
            a = ds[(0, 11)]
            rng = np.random.default_rng(np.random.SeedSequence([23, 11]))
            y, z = rng.integers(17), rng.integers(17)
            np.testing.assert_allclose(a['lr'][0].numpy(), kspace_degrade(x[0], 4)[y:y+16, z:z+16])
            self.assertGreater(np.max(np.abs(a['lr'][0].numpy() - kspace_degrade(a['hr'][0].numpy(), 4))), .001)


class QuantizerTests(unittest.TestCase):
    def test_nearest_neighbor_and_chunk_invariance(self):
        torch.manual_seed(2)
        vq = VectorQuantizer(17, 8, chunk=3)
        z = torch.randn(2, 8, 4, 4)
        q, _, stats = vq(z, False)
        x = z.permute(0, 2, 3, 1).reshape(-1, 8)
        expected = torch.cdist(x, vq.embedding.weight).argmin(-1)
        self.assertTrue(torch.equal(stats['indices'].flatten(), expected))
        vq.chunk = 10000
        q2, _, stats2 = vq(z, False)
        self.assertTrue(torch.equal(q, q2))

    def test_printed_beta_gradient_placement(self):
        vq = VectorQuantizer(1, 2, beta=.25)
        with torch.no_grad():
            vq.embedding.weight[:] = torch.tensor([[.2, -.3]])
        z = torch.tensor([[[[.7]], [[.4]]]], requires_grad=True)
        _, loss, _ = vq(z)
        loss.backward()
        delta = z.detach().flatten() - vq.embedding.weight.detach().flatten()
        torch.testing.assert_close(z.grad.flatten(), delta)  # 2/numel = 1
        torch.testing.assert_close(vq.embedding.weight.grad.flatten(), -.25 * delta)

    def test_straight_through_identity_gradient(self):
        vq = VectorQuantizer(16, 4)
        z = torch.randn(1, 4, 4, 4, requires_grad=True)
        q, _, _ = vq(z)
        q.sum().backward()
        torch.testing.assert_close(z.grad, torch.ones_like(z))
        self.assertIsNone(vq.embedding.weight.grad)


class ArchitectureTests(unittest.TestCase):
    def test_stage1_cannot_bypass_codebook(self):
        m = CPNet(tiny_config()).set_stage(1).eval()
        with torch.no_grad():
            m.quantizer.embedding.weight.fill_(.05)
            a = m(torch.zeros(1, 1, 16, 16))[0]
            b = m(torch.randn(1, 1, 16, 16))[0]
        torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-7)

    def test_stage2_encoder_fusion_decoder_learn_prior_stays_fixed(self):
        torch.manual_seed(12)
        m = CPNet(tiny_config()).set_stage(2)
        old = m.quantizer.embedding.weight.detach().clone()
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=2e-4)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            x = torch.rand(2, 1, 16, 16)
            y, loss, _ = m(x)
            (F.l1_loss(y, x) + loss).backward()
            for name in ('encoder', 'fusion', 'decoder'):
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in getattr(m, name).parameters() if p.grad is not None), 0)
            opt.step()
        self.assertTrue(torch.equal(old, m.quantizer.embedding.weight))
        self.assertIsNone(m.quantizer.embedding.weight.grad)

    def test_irregular_size_and_both_attention_variants(self):
        for mode in ('none', 'cosine_softmax'):
            c = tiny_config()
            c['channel_normalization'] = mode
            m = CPNet(c)
            for stage in (1, 2):
                m.set_stage(stage)
                y = m(torch.rand(1, 1, 13, 19))[0]
                self.assertEqual(tuple(y.shape), (1, 1, 13, 19))
                self.assertTrue(torch.isfinite(y).all())

    def test_stable_ccafm_invariant_to_spatial_repetition(self):
        # Pointwise inputs repeated spatially should not multiply attention gain.
        m = CCAFM(8, normalization='cosine_softmax')
        z, p = torch.randn(1, 8, 4, 4), torch.randn(1, 8, 4, 4)
        a = m(z, p)
        b = m(z.repeat(1, 1, 2, 2), p.repeat(1, 1, 2, 2))
        torch.testing.assert_close(b, a.repeat(1, 1, 2, 2), atol=1e-6, rtol=1e-5)

    def test_sdpa_matches_explicit_window_attention(self):
        torch.manual_seed(19)
        m = WindowMSA(8, 2, window=4, shift=2)
        x = torch.randn(2, 8, 8, 8)
        with torch.no_grad():
            got = m(x)
            t = torch.roll(m.norm(x.permute(0, 2, 3, 1)), (-2, -2), (1, 2))
            t = partition(t, 4)
            q, k, v = m.qkv(t).reshape(8, 16, 3, 2, 4).permute(2, 0, 3, 1, 4).unbind(0)
            score = (q * .5) @ k.transpose(-1, -2)
            bias = m.relative_bias[m.relative_index.flatten()].reshape(16, 16, 2).permute(2, 0, 1)
            score = score + bias[None]
            mask = m.mask(8, 8, 2, x.device)
            score = (score.reshape(2, 4, 2, 16, 16) + mask[None, :, None]).reshape(8, 2, 16, 16)
            y = (score.softmax(-1) @ v).transpose(1, 2).reshape(8, 16, 8)
            expected = torch.roll(reverse(m.proj(y), 2, 8, 8, 4), (2, 2), (1, 2)).permute(0, 3, 1, 2)
        torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-5)

    def test_shifted_windows_do_not_wrap_opposite_edges(self):
        m = WindowMSA(8, 2, window=4, shift=2)
        x = torch.randn(1, 8, 8, 8)
        x2 = x.clone()
        x2[:, :, -1, -1] += torch.arange(8) * 3
        with torch.no_grad():
            a, b = m(x), m(x2)
        torch.testing.assert_close(a[:, :, 0, 0], b[:, :, 0, 0], atol=1e-7, rtol=1e-7)


class ResumeTests(unittest.TestCase):
    def test_sampling_resume_matches_uninterrupted(self):
        all_samples = list(StepSampler(37, 4, 13, seed=12))
        resumed = list(StepSampler(37, 4, 13, start=7, seed=12))
        self.assertEqual(all_samples[28:], resumed)

    def test_checkpoint_atomic_load(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'last.pt'
            save_checkpoint(path, {'step': 5, 'weight': torch.randn(4)})
            self.assertEqual(torch.load(path, weights_only=False)['step'], 5)
            self.assertFalse(path.with_suffix('.tmp').exists())

    def test_lr_milestones_count_optimizer_updates(self):
        m = torch.nn.Linear(1, 1)
        opt = torch.optim.Adam(m.parameters(), lr=2e-4, betas=(.9, .99))
        sched = torch.optim.lr_scheduler.MultiStepLR(opt, [2, 3], gamma=.5)
        rates = []
        for _ in range(4):
            rates.append(opt.param_groups[0]['lr'])
            opt.step()
            sched.step()
        np.testing.assert_allclose(rates, [2e-4, 2e-4, 1e-4, 5e-5])


if __name__ == '__main__':
    unittest.main(verbosity=2)
