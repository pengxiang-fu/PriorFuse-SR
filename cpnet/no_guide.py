"""Core ablation: retrain SR with zero HR-codebook input, keeping CCAFM.

Retains identical HR pretraining, parameter count and continuous backbone.
CCAFM biases may learn constants, but no retrieved HR value enters stage2.
This isolates retrieved-code guidance, not all knowledge from HR pretraining.
"""
import torch
from .model import CPNet


class NoGuideCPNet(CPNet):
    pretrained_missing_prefixes=()

    def forward(self,image):
        if self.stage==1:return super().forward(image)
        shallow=self.sfe(image);z=self.encoder(shallow)
        prior=torch.zeros_like(z)
        fused=self.fusion(z,prior) if self.config.fusion=='ccafm' else self.fusion(torch.cat([z,prior],1))
        prediction=self.reconstruct(self.decoder(fused)+shallow)
        zero=z.new_zeros(())
        return prediction,zero,{'commitment':zero,'codebook':zero,'codes_used':zero,'perplexity':zero}
