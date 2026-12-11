"""Independent VDSR architecture implementation for single-channel MRI.

Reference: Kim et al., CVPR 2016, https://cv.snu.ac.kr/research/VDSR/
The architecture has 20 bias-free 3x3 convolutions, 64 hidden channels and
an image residual. We train on the existing same-grid Fourier LR inputs.
Adam/L1/warmup are our shared MRI training protocol, not original VDSR SGD/MSE.
"""
import math
import torch
from torch import nn


class VDSR(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.Conv2d(1, 64, 3, padding=1, bias=False), nn.ReLU(inplace=True)]
        for _ in range(18):
            layers.extend([nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.ReLU(inplace=True)])
        layers.append(nn.Conv2d(64, 1, 3, padding=1, bias=False))
        self.residual = nn.Sequential(*layers)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                # Fan-out initialization used in the standard VDSR implementation.
                nn.init.normal_(module.weight, 0, math.sqrt(2 / (9 * module.out_channels)))

    def forward(self, image):
        return image + self.residual(image)
