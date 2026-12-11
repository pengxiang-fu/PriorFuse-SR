"""CPNet: GCTB residual groups, nearest codebook, and channel cross fusion.

See docs/reproduction.md for choices absent from the source paper. In particular
we implement Eq. (2) literally rather than silently using standard VQ weights.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class FeedForward(nn.Module):
    """SwinIR pre-normalized MLP with its residual connection."""
    def __init__(self, dim, ratio=2):
        super().__init__()
        self.norm = LayerNorm2d(dim)
        self.net = nn.Sequential(nn.Conv2d(dim, int(dim * ratio), 1), nn.GELU(),
                                 nn.Conv2d(int(dim * ratio), dim, 1))

    def forward(self, x):
        return x + self.net(self.norm(x))


def partition(x, window):
    b, h, w, c = x.shape
    return x.reshape(b, h // window, window, w // window, window, c).permute(
        0, 1, 3, 2, 4, 5).reshape(-1, window * window, c)


def reverse(windows, b, h, w, window):
    c = windows.shape[-1]
    return windows.reshape(b, h // window, w // window, window, window, c).permute(
        0, 1, 3, 2, 4, 5).reshape(b, h, w, c)


class WindowMSA(nn.Module):
    """Swin-style W-MSA/SW-MSA, learned relative position, no branch residual."""
    def __init__(self, dim, heads, window=8, shift=0):
        super().__init__()
        if dim % heads:
            raise ValueError('dim must be divisible by heads')
        self.dim, self.heads, self.window, self.shift = dim, heads, window, shift
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.relative_bias = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        coords = torch.stack(torch.meshgrid(torch.arange(window), torch.arange(window), indexing='ij')).flatten(1)
        rel = coords[:, :, None] - coords[:, None, :]
        rel = rel.permute(1, 2, 0) + window - 1
        index = rel[..., 0] * (2 * window - 1) + rel[..., 1]
        self.register_buffer('relative_index', index.long(), persistent=False)
        nn.init.trunc_normal_(self.relative_bias, std=.02)
        self._mask_cache = {}

    def mask(self, h, w, shift, device):
        key = (h, w, shift, str(device))
        if key not in self._mask_cache:
            labels = torch.zeros((1, h, w, 1), device=device)
            slices_h = (slice(0, -self.window), slice(-self.window, -shift), slice(-shift, None))
            slices_w = (slice(0, -self.window), slice(-self.window, -shift), slice(-shift, None))
            n = 0
            for hs in slices_h:
                for ws in slices_w:
                    labels[:, hs, ws] = n
                    n += 1
            labels = partition(labels, self.window).squeeze(-1)
            delta = labels[:, None, :] - labels[:, :, None]
            self._mask_cache[key] = delta.ne(0).float() * -100.
        return self._mask_cache[key]

    def forward(self, x):
        b, c, h0, w0 = x.shape
        pad_h, pad_w = (-h0) % self.window, (-w0) % self.window
        if pad_h or pad_w:
            # Also supports tiny test images for which reflect padding is invalid.
            mode = 'reflect' if pad_h < h0 and pad_w < w0 else 'replicate'
            x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
        h, w = x.shape[-2:]
        shift = self.shift if min(h, w) > self.window else 0
        x = self.norm(x.permute(0, 2, 3, 1))
        if shift:
            x = torch.roll(x, (-shift, -shift), (1, 2))
        tokens = partition(x, self.window)
        n, length, _ = tokens.shape
        q, k, v = self.qkv(tokens).reshape(n, length, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        bias = self.relative_bias[self.relative_index.flatten()].reshape(length, length, self.heads).permute(2, 0, 1)
        attn_bias = bias.unsqueeze(0).to(q.dtype)
        if shift:
            mask = self.mask(h, w, shift, x.device)
            nw = mask.shape[0]
            attn_bias = (attn_bias[:, None] + mask[None, :, None].to(q.dtype)).expand(
                b, nw, self.heads, length, length).reshape(n, self.heads, length, length)
        # PyTorch SDPA is algebraically the same scaled dot-product attention.
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias,
                                           dropout_p=0.).transpose(1, 2).reshape(n, length, c)
        y = reverse(self.proj(y), b, h, w, self.window)
        if shift:
            y = torch.roll(y, (shift, shift), (1, 2))
        return y[:, :h0, :w0].permute(0, 3, 1, 2).contiguous()


class GCTB(nn.Module):
    def __init__(self, dim, heads, window=8, shift=0, mlp_ratio=2, gate='multiply'):
        super().__init__()
        self.msa = WindowMSA(dim, heads, window, shift)
        self.conv = nn.Sequential(LayerNorm2d(dim), nn.Conv2d(dim, dim, 3, padding=1))
        self.ffn = FeedForward(dim, mlp_ratio)
        self.gate = gate

    def forward(self, x):
        attn = self.msa(x)
        if self.gate == 'multiply':
            mixed = attn * self.conv(x)   # Eq. (3): no invented sigmoid.
        elif self.gate == 'add':
            mixed = attn + self.conv(x)
        elif self.gate == 'attention_only':
            mixed = attn
        else:
            raise ValueError(self.gate)
        return self.ffn(x + mixed)


class ResidualGroup(nn.Module):
    def __init__(self, dim, depth, heads, window, mlp_ratio, gate):
        super().__init__()
        self.blocks = nn.Sequential(*[GCTB(dim, heads, window, 0 if i % 2 == 0 else window // 2,
                                                     mlp_ratio, gate) for i in range(depth)])
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        return x + self.conv(self.blocks(x))


class VectorQuantizer(nn.Module):
    def __init__(self, size, dim, beta=.25, chunk=4096):
        super().__init__()
        self.embedding = nn.Embedding(size, dim)
        nn.init.uniform_(self.embedding.weight, -1 / size, 1 / size)
        self.beta, self.chunk = beta, chunk

    def forward(self, z, straight_through=True):
        flat = z.permute(0, 2, 3, 1).contiguous().reshape(-1, z.shape[1])
        # Distance search must not retain an enormous HW x K autograd graph.
        with torch.no_grad(), torch.autocast(device_type=z.device.type, enabled=False):
            emb = self.embedding.weight.float()
            ids = []
            for f in flat.detach().float().split(self.chunk):
                distances = f.square().sum(1, keepdim=True) + emb.square().sum(1)[None] - 2 * f @ emb.T
                ids.append(distances.argmin(1))
            ids = torch.cat(ids)
        quantized = self.embedding(ids).reshape(z.shape[0], z.shape[2], z.shape[3], z.shape[1]).permute(0, 3, 1, 2).contiguous()
        if straight_through:
            # Printed Eq. (2): encoder term has weight 1; embedding term beta.
            commitment = F.mse_loss(z.float(), quantized.detach().float())
            codebook = F.mse_loss(z.detach().float(), quantized.float())
            loss = commitment + self.beta * codebook
            # Exact code value forward, identity encoder gradient backward;
            # avoid cancellation error in z + (q-z) with large latent values.
            out = quantized.to(z.dtype).detach() + (z - z.detach())
        else:
            commitment = codebook = loss = z.new_zeros(())
            out = quantized.to(z.dtype)
        with torch.no_grad():
            counts = torch.bincount(ids, minlength=self.embedding.num_embeddings).float()
            probs = counts / counts.sum()
            perplexity = (-(probs * (probs + 1e-10).log()).sum()).exp()
        return out, loss, {'commitment': commitment.detach(), 'codebook': codebook.detach(),
                           'perplexity': perplexity, 'codes_used': counts.gt(0).sum(),
                           'indices': ids.reshape(z.shape[0], z.shape[2], z.shape[3])}


class CCAFM(nn.Module):
    def __init__(self, dim, ratio=2, normalization='none'):
        super().__init__()
        self.q = nn.Sequential(LayerNorm2d(dim), nn.Conv2d(dim, dim, 1))
        self.k = nn.Sequential(LayerNorm2d(dim), nn.Conv2d(dim, dim, 1))
        self.v = nn.Sequential(LayerNorm2d(dim), nn.Conv2d(dim, dim, 1))
        self.ffn = FeedForward(dim, ratio)
        self.normalization = normalization
        if normalization == 'cosine_softmax':
            self.temperature = nn.Parameter(torch.ones(()))

    def forward(self, z, prior):
        q = self.q(z).flatten(2).transpose(1, 2)       # B,N,C
        k = self.k(prior).flatten(2)                 # B,C,N
        v = self.v(prior).flatten(2).transpose(1, 2)  # B,N,C
        # Paper's stated Q@K produces NxN, contradicting its stated CxC.
        # K@Q is the dimensionally consistent channel form, V@A is NxC.
        if self.normalization == 'cosine_softmax':
            # Disclosed stable variant, authorized by user: normalize spatial
            # vectors before computing channel similarities (not a new claim).
            a = F.normalize(k.float(), dim=-1) @ F.normalize(q.float(), dim=1)
            a = (a * self.temperature).softmax(dim=-2)
        else:
            a = k.float() @ q.float()
        if self.normalization == 'softmax':
            a = (a / math.sqrt(q.shape[1])).softmax(dim=-2)
        elif self.normalization == 'mean':
            a = a / q.shape[1]
        elif self.normalization not in ('none', 'cosine_softmax'):
            raise ValueError(self.normalization)
        # Fig. 3 contains matrix products, no explicit softmax or normalization.
        fused = (v.float() @ a).transpose(1, 2).reshape_as(z).to(z.dtype)
        return self.ffn(z + fused)


@dataclass
class ModelConfig:
    dim: int = 96
    heads: int = 6
    window: int = 8
    encoder_depths: tuple = (6, 6, 6, 6)
    decoder_depths: tuple = (6, 6)
    mlp_ratio: float = 2
    codebook_size: int = 1024
    beta: float = .25
    vq_chunk: int = 4096
    gate: str = 'multiply'
    fusion: str = 'ccafm'
    channel_normalization: str = 'none'


class CPNet(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = ModelConfig(**config) if isinstance(config, dict) else (config or ModelConfig())
        c = self.config
        self.sfe = nn.Conv2d(1, c.dim, 3, padding=1)
        def groups(depths):
            return nn.Sequential(*[ResidualGroup(c.dim, d, c.heads, c.window, c.mlp_ratio, c.gate) for d in depths])
        self.encoder = groups(c.encoder_depths)
        self.quantizer = VectorQuantizer(c.codebook_size, c.dim, c.beta, c.vq_chunk)
        self.fusion = CCAFM(c.dim, c.mlp_ratio, c.channel_normalization) if c.fusion == 'ccafm' else nn.Conv2d(2 * c.dim, c.dim, 1)
        self.decoder = groups(c.decoder_depths)
        self.reconstruct = nn.Conv2d(c.dim, 1, 3, padding=1)
        self.stage = 1

    def set_stage(self, stage):
        if stage not in (1, 2):
            raise ValueError(stage)
        self.stage = stage
        for p in self.parameters():
            p.requires_grad_(True)
        for p in self.quantizer.parameters():
            p.requires_grad_(stage == 1)
        for p in self.fusion.parameters():
            p.requires_grad_(stage == 2)
        return self

    def forward(self, image):
        shallow = self.sfe(image)
        z = self.encoder(shallow)
        prior, vq_loss, stats = self.quantizer(z, straight_through=self.stage == 1)
        if self.stage == 1:
            # Stage 1 cannot bypass quantization via SFE/input image skips.
            result = self.reconstruct(self.decoder(prior))
        else:
            fused = self.fusion(z, prior) if self.config.fusion == 'ccafm' else self.fusion(torch.cat([z, prior], 1))
            # The SFE-to-reconstruction skip is explicitly drawn in Fig. 1(b).
            result = self.reconstruct(self.decoder(fused) + shallow)
        return result, vq_loss, stats
