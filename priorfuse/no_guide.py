"""Ablation model with zero codebook guidance and the same continuous backbone.

The reported joint ablation trains this model from random initialization;
it removes both guidance and HR pretraining.
"""
import torch
from .model import PriorFuseSR


class NoGuidePriorFuseSR(PriorFuseSR):

    def forward(self,image):
        if self.stage==1:return super().forward(image)
        shallow=self.sfe(image);z=self.encoder(shallow)
        prior=torch.zeros_like(z)
        fused=self.fusion(z,prior)
        prediction=self.reconstruct(self.decoder(fused)+shallow)
        zero=z.new_zeros(())
        return prediction,zero,{'commitment':zero,'codebook':zero,'codes_used':zero,'perplexity':zero}
