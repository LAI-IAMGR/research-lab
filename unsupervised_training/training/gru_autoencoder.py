"""GRU autoencoder: the second approach, learning by reconstruction instead of contrast.

A bidirectional GRU reads the window and squeezes it into one vector (the same 320 numbers as TS2Vec, so the
K-means compares like with like); a second GRU has to rebuild the whole window from that vector alone. To rebuild
it, the vector must keep what the window is about. Denoising: some time steps are hidden from the encoder, and
for traffic the OBD channels are erased and the GPS resampled at random (the same noise TS2Vec learns to ignore),
while the target is always the clean window, so the vector cannot depend on that noise.
"""

import torch
from torch import nn

from training.encoder_model import EncoderModel, masked_max_pool


class GRUNetwork(nn.Module):
    """Encoder GRU -> vector -> decoder GRU -> rebuilt window."""

    def __init__(self, n_channels, output_dim=320, hidden_dim=128, layers=2, input_mask_probability=0.2):
        super().__init__()
        self.input_mask_probability = input_mask_probability
        ## +1 INPUT CHANNEL: WHETHER THE STEP IS VISIBLE (HIDDEN AND MISSING STEPS ENTER AS 0)
        self.encoder = nn.GRU(n_channels + 1, hidden_dim, num_layers=layers, batch_first=True, bidirectional=True,
                              dropout=0.1 if layers > 1 else 0.0)
        self.to_vector = nn.Linear(4 * hidden_dim, output_dim)          # mean and max of 2 directions
        self.to_decoder_state = nn.Linear(output_dim, hidden_dim)
        self.decoder = nn.GRU(output_dim + 1, hidden_dim, batch_first=True)  # +1: position in the window
        self.to_values = nn.Linear(hidden_dim, n_channels)

    def visible_steps(self, mask):
        """In training mode a random share of the real steps is hidden from the encoder."""
        if self.training and self.input_mask_probability > 0:
            return mask & (torch.rand(mask.shape, device=mask.device) > self.input_mask_probability)
        return mask

    def encode(self, x, mask):
        visible = self.visible_steps(mask)
        h, _ = self.encoder(torch.cat([x * visible.unsqueeze(-1), visible.unsqueeze(-1).to(x.dtype)], dim=-1))
        steps = mask.sum(1, keepdim=True).clamp(min=1)
        mean = (h * mask.unsqueeze(-1)).sum(1) / steps
        return self.to_vector(torch.cat([mean, masked_max_pool(h, mask)], dim=-1))

    def decode(self, vector, length):
        position = torch.linspace(0, 1, length, device=vector.device).expand(vector.size(0), length).unsqueeze(-1)
        inputs = torch.cat([vector.unsqueeze(1).expand(-1, length, -1), position], dim=-1)
        state = torch.tanh(self.to_decoder_state(vector)).unsqueeze(0)
        h, _ = self.decoder(inputs, state)
        return self.to_values(h)


class GRUAutoencoder(EncoderModel):
    """Bidirectional GRU encoder + GRU decoder; loss = squared error on the real time steps."""

    kind = "gru"

    def build_network(self, n_channels, output_dim, hidden_dim=128, layers=2, input_mask_probability=0.2):
        return GRUNetwork(n_channels, output_dim, hidden_dim, layers, input_mask_probability)

    def embed(self, x, mask):
        return self.net.encode(x, mask)

    def batch_loss(self, x, mask, lengths, rows):
        noisy = self.perturb(x, mask) if self.net.training else x
        rebuilt = self.net.decode(self.net.encode(noisy, mask), x.size(1))
        real = mask.unsqueeze(-1).to(x.dtype)
        return (((rebuilt - x) ** 2) * real).sum() / (real.sum() * x.size(2)).clamp(min=1)
