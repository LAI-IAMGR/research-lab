"""Training augmentation for traffic: irregular GPS sampling."""

import torch
import torch.nn.functional as F

from cleaning.traffic import CHANNELS

CONTINUOUS_CHANNELS = ["speed_kmh", "limit_ratio", "rpm", "engine_load_pct", "speed_obd_kmh"]


class GpsResampling:
    """Simulate a GPS logging every G seconds (G random in 1..max_gap_s at each step), interpolated back to 1 s.

    Why: veh02 logs every 2-8 s and the others every 1 s. On the 1 s grid veh02's speed is piecewise linear and
    its acceleration steps, and the first full training learned that (clusters with only veh02, NMI with the
    vehicle 0.23). Applied to each view separately, some positive pairs are "the window at 1 s" and "the same
    window resampled", so the encoder stops telling cars apart by how their tracker logs.

    Continuous channels are interpolated; acceleration and `stopped` are recomputed from the interpolated speed
    (with the cleaning normalisation). Steps without data (mask 0) and their neighbours are never touched.
    """

    def __init__(self, channels, mean_std, max_gap_s=8, probability=0.5, stopped_kmh=3, max_acceleration=8, max_abs_z=10):
        self.i_speed, self.i_acceleration, self.i_stopped = (channels.index(c) for c in
                                                            ["speed_kmh", "accel_long_ms2", "stopped"])
        self.i_continuous = [channels.index(c) for c in CONTINUOUS_CHANNELS if c in channels]
        (self.speed_mean, self.speed_std) = mean_std["speed_kmh"]
        (self.acceleration_mean, self.acceleration_std) = mean_std["accel_long_ms2"]
        self.max_gap_s, self.probability = max_gap_s, probability
        self.stopped_kmh, self.max_acceleration, self.max_abs_z = stopped_kmh, max_acceleration, max_abs_z

    def __call__(self, x, mask):
        batch, length, n_channels = x.shape
        device = x.device
        applies = torch.rand(batch, 1, device=device) < self.probability
        ## KEPT STEPS: 0, G1, G1 + G2, ... (THOSE PAST THE END GO TO THE LAST STEP)
        gaps = torch.randint(1, self.max_gap_s + 1, (batch, length), device=device)
        kept_at = (torch.cumsum(gaps, 1) - gaps[:, :1]).clamp(max=length - 1)
        kept = torch.zeros(batch, length, dtype=torch.bool, device=device).scatter_(1, kept_at, True)
        ## NEVER INTERPOLATE ACROSS STEPS WITHOUT DATA: THOSE, THEIR NEIGHBOURS (AND THE ENDS) STAY
        missing = ~mask
        next_to_missing = F.pad(missing[:, :-1], (1, 0), value=True) | F.pad(missing[:, 1:], (0, 1), value=True)
        kept = kept | missing | next_to_missing | ~applies

        t = torch.arange(length, device=device).expand(batch, length)
        previous = torch.where(kept, t, torch.zeros_like(t)).cummax(1).values
        following = torch.where(kept, t, torch.full_like(t, length - 1)).flip(1).cummin(1).values.flip(1)
        weight = ((t - previous) / (following - previous).clamp(min=1)).unsqueeze(-1).to(x.dtype)
        x_previous = torch.gather(x, 1, previous.unsqueeze(-1).expand(-1, -1, n_channels))
        x_following = torch.gather(x, 1, following.unsqueeze(-1).expand(-1, -1, n_channels))
        y = x.clone()
        y[:, :, self.i_continuous] = (x_previous + weight * (x_following - x_previous))[:, :, self.i_continuous]

        ## SPEED-DERIVED CHANNELS, AS IN cleaning/traffic.py (ONLY WHERE THE STEP AND THE PREVIOUS ONE HAVE DATA)
        speed = y[:, :, self.i_speed] * self.speed_std + self.speed_mean
        acceleration = (torch.diff(speed, dim=1) / 3.6).clamp(-self.max_acceleration, self.max_acceleration)
        acceleration = ((acceleration - self.acceleration_mean) / self.acceleration_std).clamp(-self.max_abs_z, self.max_abs_z)
        both_real = mask[:, 1:] & mask[:, :-1]
        y[:, 1:, self.i_acceleration] = torch.where(both_real, acceleration, x[:, 1:, self.i_acceleration])
        y[:, :, self.i_stopped] = torch.where(mask, (speed <= self.stopped_kmh).to(x.dtype), x[:, :, self.i_stopped])
        return torch.where(applies.unsqueeze(-1), y, x)


def traffic_resampling(normalization: dict, traffic_cleaning, max_gap_s: int, probability: float) -> GpsResampling:
    """The augmentation with the traffic normalisation it has to reproduce."""
    return GpsResampling(CHANNELS, normalization["traffic"]["mean_std"], max_gap_s=max_gap_s, probability=probability,
                         stopped_kmh=traffic_cleaning.stopped_kmh,
                         max_acceleration=traffic_cleaning.max_longitudinal_acceleration_ms2,
                         max_abs_z=traffic_cleaning.max_abs_z)
