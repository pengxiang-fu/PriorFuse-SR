import sys
from pathlib import Path
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from priorfuse.bicubic import FourierLatticeBicubic
from priorfuse.data import kspace_degrade


class BicubicTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_native_samples_equal_scaled_cropped_kspace_ifft(self):
        rng=np.random.default_rng(8);hr=rng.random((48,64)).astype(np.float32)
        for scale in (2,4):
            full=kspace_degrade(hr,scale)
            k=np.fft.fftshift(np.fft.fft2(hr,norm='ortho'))
            kh,kw=hr.shape[0]//scale,hr.shape[1]//scale
            crop=k[hr.shape[0]//2-kh//2:hr.shape[0]//2-kh//2+kh,hr.shape[1]//2-kw//2:hr.shape[1]//2-kw//2+kw]
            native=np.abs(np.fft.ifft2(np.fft.ifftshift(crop),norm='ortho'))/scale
            np.testing.assert_allclose(full[::scale,::scale],native,rtol=1e-6,atol=1e-7)

    def test_sampling_positions_preserved_without_half_pixel_shift(self):
        torch.manual_seed(8)
        for scale in (2,4):
            x=torch.rand(2,1,48,64)
            y=FourierLatticeBicubic(scale)(x)
            self.assertEqual(y.shape,x.shape)
            torch.testing.assert_close(y[...,::scale,::scale],x[...,::scale,::scale],rtol=1e-5,atol=2e-6)
            torch.testing.assert_close(FourierLatticeBicubic(scale)(torch.ones_like(x)),torch.ones_like(x),rtol=1e-5,atol=2e-6)


if __name__=='__main__':unittest.main()
