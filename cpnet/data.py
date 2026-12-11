"""Subject-disjoint IXI slices, full-slice Fourier degradation BEFORE crops."""
import json
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


def central_mask(shape, scale):
    h, w = shape
    if scale not in (1, 2, 4) or h % scale or w % scale:
        raise ValueError('Use x1/x2/x4 with divisible image dimensions')
    kh, kw = h // scale, w // scale
    mask = np.zeros((h, w), dtype=np.float32)
    # Align DC, including cases where retained lengths are odd.
    y, x = h // 2 - kh // 2, w // 2 - kw // 2
    mask[y:y + kh, x:x + kw] = 1
    return mask


def kspace_degrade(hr, scale, inverse='magnitude'):
    if scale == 1:
        return np.array(hr, dtype=np.float32, copy=True)
    k = np.fft.fftshift(np.fft.fft2(hr, norm='ortho'))
    low = np.fft.ifft2(np.fft.ifftshift(k * central_mask(hr.shape, scale)), norm='ortho')
    if inverse == 'magnitude':
        low = np.abs(low)
    elif inverse == 'real':
        low = low.real
    else:
        raise ValueError(inverse)
    # No independent LR normalization, clipping, Gaussian noise or blur.
    return np.asarray(low, dtype=np.float32)


class IXISlices(Dataset):
    def __init__(self, manifest, split, scale=1, patch=None, augment=False, seed=2026,
                 inverse='magnitude', max_open=8, indices=None):
        self.manifest_path = Path(manifest)
        self.manifest = json.loads(self.manifest_path.read_text())
        self.subjects = {s['id']: s for s in self.manifest['subjects'] if s['split'] == split}
        self.samples = [(sid, z) for sid, s in self.subjects.items() for z in s['slices']]
        if indices is not None:
            self.samples = [self.samples[i] for i in indices]
        self.scale, self.patch, self.augment, self.seed = scale, patch, augment, seed
        self.inverse, self.max_open = inverse, max_open
        self._open = OrderedDict()

    def __len__(self):
        return len(self.samples)

    def volume(self, sid):
        if sid not in self._open:
            self._open[sid] = np.load(self.subjects[sid]['cache'], mmap_mode='r')
            if len(self._open) > self.max_open:
                self._open.popitem(last=False)
        self._open.move_to_end(sid)
        return self._open[sid]

    def __getitem__(self, key):
        # Stateless augmentation: exact same sample/crop after a checkpoint resume,
        # regardless of multiprocessing prefetch or worker count.
        if isinstance(key, tuple):
            index, draw = key
        else:
            index, draw = key, key
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(draw)]))
        sid, z = self.samples[index]
        hr = np.array(self.volume(sid)[z], dtype=np.float32, copy=True)
        lr = kspace_degrade(hr, self.scale, self.inverse)
        if self.patch:
            size = self.patch
            if size > min(hr.shape):
                raise ValueError('Training crop exceeds slice dimensions')
            y = rng.integers(hr.shape[0] - size + 1)
            x = rng.integers(hr.shape[1] - size + 1)
            hr, lr = hr[y:y + size, x:x + size], lr[y:y + size, x:x + size]
        if self.augment:
            k = int(rng.integers(4))
            hr, lr = np.rot90(hr, k), np.rot90(lr, k)
            if rng.random() < .5:
                hr, lr = np.fliplr(hr), np.fliplr(lr)
        return {'hr': torch.from_numpy(hr.copy())[None], 'lr': torch.from_numpy(lr.copy())[None],
                'subject': sid, 'slice': z}


class StepSampler:
    """Fixed-batch, deterministic random slice sampling, directly resumable."""
    def __init__(self, length, batch_size, steps, start=0, seed=2026):
        self.length, self.batch, self.steps, self.start, self.seed = length, batch_size, steps, start, seed

    def __len__(self):
        return (self.steps - self.start) * self.batch

    def __iter__(self):
        for step in range(self.start, self.steps):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, step]))
            for j, index in enumerate(rng.integers(self.length, size=self.batch)):
                yield int(index), step * self.batch + j
