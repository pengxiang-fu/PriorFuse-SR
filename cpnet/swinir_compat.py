"""Minimal timm-layer equivalents using installed PyTorch, for official SwinIR.

No model/attention/training architecture changes. Stochastic depth follows the
per-sample, keep-probability-scaled DropPath used by the original timm helper.
"""
from collections.abc import Iterable
import torch
from torch import nn


def to_2tuple(x):
    return x if isinstance(x,Iterable) else (x,x)


trunc_normal_=nn.init.trunc_normal_


class DropPath(nn.Module):
    def __init__(self,drop_prob=0.):
        super().__init__();self.drop_prob=drop_prob

    def forward(self,x):
        if not self.drop_prob or not self.training:return x
        keep=1-self.drop_prob
        random=keep+torch.rand((x.shape[0],)+(1,)*(x.ndim-1),dtype=x.dtype,device=x.device)
        return x.div(keep)*random.floor_()
