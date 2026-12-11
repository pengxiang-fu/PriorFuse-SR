"""Bicubic reconstruction on the native Fourier LR sampling lattice.

The same-grid Fourier magnitude LR equals the native cropped-kspace magnitude
samples at integer multiples of scale. Grid coordinates therefore use j/scale,
not the half-pixel shift assumed by a generic image resize. No HR input is used.
"""
import torch
from torch import nn
from torch.nn import functional as F


class FourierLatticeBicubic(nn.Module):
    def __init__(self,scale=4):
        super().__init__()
        if scale not in (2,4):raise ValueError('Use x2 or x4')
        self.scale=scale

    def forward(self,same_grid_lr):
        if same_grid_lr.ndim!=4:raise ValueError('Expected BCHW input')
        b,c,h,w=same_grid_lr.shape;s=self.scale
        if h%s or w%s or min(h,w)//s<2:raise ValueError('Invalid Fourier grid dimensions')
        native=same_grid_lr[...,::s,::s]
        y=torch.arange(h,device=same_grid_lr.device,dtype=same_grid_lr.dtype)/s
        x=torch.arange(w,device=same_grid_lr.device,dtype=same_grid_lr.dtype)/s
        gy,gx=torch.meshgrid(2*y/(native.shape[-2]-1)-1,2*x/(native.shape[-1]-1)-1,indexing='ij')
        grid=torch.stack((gx,gy),-1)[None].expand(b,-1,-1,-1)
        return F.grid_sample(native,grid,mode='bicubic',padding_mode='border',align_corners=True)
