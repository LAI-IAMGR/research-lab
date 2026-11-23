"""TS2Vec network and loss (Yue et al., "TS2Vec: Towards Universal Representation of Time Series", AAAI 2022,
https://github.com/zhihanyue/ts2vec), adapted to masked sequences.

Idea: two overlapping crops of the same sequence must give the same representation at the time steps they
share, and different representations from the other sequences of the batch (instance contrast) and from the
other time steps of the same sequence (temporal contrast), at several scales (successive max pooling).
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class SamePadConv(nn.Module):
    """Dilated 1-D convolution that keeps the sequence length."""

    def __init__(self, c_in, c_out, kernel_size, dilation=1):
        super().__init__()
        receptive_field = (kernel_size - 1) * dilation + 1
        self.conv = nn.Conv1d(c_in, c_out, kernel_size, padding=receptive_field // 2, dilation=dilation)
        self.trim = 1 if receptive_field % 2 == 0 else 0

    def forward(self, x):
        out = self.conv(x)
        return out[:, :, :-self.trim] if self.trim else out


class ConvBlock(nn.Module):
    """Two dilated convolutions with a residual connection."""

    def __init__(self, c_in, c_out, kernel_size, dilation, final=False):
        super().__init__()
        self.conv1 = SamePadConv(c_in, c_out, kernel_size, dilation)
        self.conv2 = SamePadConv(c_out, c_out, kernel_size, dilation)
        self.projector = nn.Conv1d(c_in, c_out, 1) if c_in != c_out or final else None

    def forward(self, x):
        residual = x if self.projector is None else self.projector(x)
        x = self.conv2(F.gelu(self.conv1(F.gelu(x))))
        return x + residual


class TSEncoder(nn.Module):
    """Input projection + dilated convolution blocks -> one vector per time step."""

    def __init__(self, n_channels, output_dim=128, hidden_dim=64, depth=6, mask_probability=0.5, dropout=0.1):
        super().__init__()
        self.input_fc = nn.Linear(n_channels, hidden_dim)
        widths = [hidden_dim] * depth + [output_dim]
        self.blocks = nn.Sequential(*[ConvBlock(widths[i - 1] if i else hidden_dim, widths[i], 3, 2 ** i,
                                                final=(i == len(widths) - 1)) for i in range(len(widths))])
        self.dropout = nn.Dropout(dropout)
        self.mask_probability = mask_probability

    def forward(self, x, mask):                         # x: (B, T, C), mask: (B, T) bool
        h = self.input_fc(x)
        keep = mask
        if self.training and self.mask_probability > 0:  # random timestamp masking in the latent space
            keep = keep & (torch.rand(keep.shape, device=keep.device) > self.mask_probability)
        h = h * keep.unsqueeze(-1)                       # steps without data enter as 0
        h = self.blocks(h.transpose(1, 2)).transpose(1, 2)
        return self.dropout(h)                           # (B, T, output_dim)


def _instance_contrast(z1, z2):
    batch = z1.size(0)
    if batch == 1:
        return z1.new_tensor(0.0)
    z = torch.cat([z1, z2], dim=0).transpose(0, 1)                   # T x 2B x C
    similarity = torch.matmul(z, z.transpose(1, 2))                  # T x 2B x 2B
    logits = torch.tril(similarity, diagonal=-1)[:, :, :-1] + torch.triu(similarity, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    i = torch.arange(batch, device=z1.device)
    return (logits[:, i, batch + i - 1].mean() + logits[:, batch + i, i].mean()) / 2


def _temporal_contrast(z1, z2):
    length = z1.size(1)
    if length == 1:
        return z1.new_tensor(0.0)
    z = torch.cat([z1, z2], dim=1)                                   # B x 2T x C
    similarity = torch.matmul(z, z.transpose(1, 2))                  # B x 2T x 2T
    logits = torch.tril(similarity, diagonal=-1)[:, :, :-1] + torch.triu(similarity, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    t = torch.arange(length, device=z1.device)
    return (logits[:, t, length + t - 1].mean() + logits[:, length + t, t].mean()) / 2


def hierarchical_contrastive_loss(z1, z2, alpha=0.5):
    """Instance + temporal contrast at every scale, halving the time axis by max pooling each time."""
    loss, levels = z1.new_tensor(0.0), 0
    while z1.size(1) > 1:
        loss = loss + alpha * _instance_contrast(z1, z2) + (1 - alpha) * _temporal_contrast(z1, z2)
        levels += 1
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)
    if z1.size(1) == 1:
        loss = loss + alpha * _instance_contrast(z1, z2)
        levels += 1
    return loss / levels


def _crop(x, mask, start, length):
    """Rows of x / mask from start[i] to start[i] + length; outside the sequence: 0 / False."""
    index = start[:, None] + torch.arange(length, device=x.device)[None]
    outside = (index < 0) | (index >= x.size(1))
    index = index.clamp(0, x.size(1) - 1)
    rows = torch.arange(x.size(0), device=x.device)[:, None]
    return x[rows, index] * ~outside[..., None], mask[rows, index] & ~outside


def two_overlapping_crops(x, mask, lengths, rng: np.random.Generator):
    """Two random crops that overlap on crop_length steps, always inside each sequence's real data.

    (The original TS2Vec let negative offsets wrap around the series.) Returns (view 1, view 2, crop_length)."""
    shortest = int(lengths.min())
    crop_length = int(rng.integers(2, shortest + 1))
    crop_left = int(rng.integers(shortest - crop_length + 1))
    crop_right = crop_left + crop_length
    extended_left = int(rng.integers(crop_left + 1))
    extended_right = int(rng.integers(crop_right, shortest + 1))
    ## SHIFT EACH SEQUENCE AT RANDOM, ALWAYS INSIDE ITS OWN LENGTH
    shift = torch.as_tensor(rng.integers(-extended_left, lengths.cpu().numpy() - extended_right + 1), device=x.device)
    view1 = _crop(x, mask, shift + extended_left, crop_right - extended_left)
    view2 = _crop(x, mask, shift + crop_left, extended_right - crop_left)
    return view1, view2, crop_length
