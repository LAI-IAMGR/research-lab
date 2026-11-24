"""TS2Vec: contrastive representation learning (Yue et al., AAAI 2022), adapted to masked sequences.

Two overlapping random crops of the same window must give the same vector at the time steps they share, and
different vectors from the other windows of the batch and from the other instants (training/encoder.py).

Adaptations to the original:
- masks: steps without data enter the encoder as 0 and are left out of the final pooling;
- crops stay inside each sequence's real data;
- dropout_channels / augmentation are applied to each view independently (traffic: OBD erased, GPS resampled), so
  the positive pairs teach the encoder to ignore them;
- road pairs (road condition only): the same segment on another day is also a positive pair (training/road_pairs.py).
"""

import numpy as np
import torch
import torch.nn.functional as F

from training.encoder import TSEncoder, hierarchical_contrastive_loss, two_overlapping_crops
from training.encoder_model import EncoderModel, masked_max_pool
from training.road_pairs import RoadPairs


class TS2Vec(EncoderModel):
    """Dilated convolutions + hierarchical contrastive loss; vector = max over time."""

    kind = "ts2vec"

    def __init__(self, *args, road_pairs: RoadPairs | None = None, pair_weight=0.0, pair_temperature=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.road_pairs = road_pairs                # training only; not saved with the model
        self.pair_weight, self.pair_temperature = pair_weight, pair_temperature
        self._pairs_in_use = None

    def build_network(self, n_channels, output_dim, hidden_dim=64, depth=6):
        return TSEncoder(n_channels, output_dim, hidden_dim, depth)

    def embed(self, x, mask):
        return masked_max_pool(self.net(x, mask), mask)

    def prepare_training(self, values, mask, keep) -> None:
        """Keep the training arrays (and the pairs over them) while fitting; drop them afterwards."""
        if values is None or self.road_pairs is None or self.pair_weight == 0:
            self._pairs_in_use = None
            return
        self._pairs_in_use = (self.road_pairs.subset(keep), values, mask)

    def _road_pair_loss(self, x, mask, rows):
        """InfoNCE between each sequence and its partner from another session on the same segment."""
        pairs, values, masks = self._pairs_in_use
        anchors, partners = pairs.partners(rows, self.rng)
        if len(anchors) < 2:
            return x.new_tensor(0.0)
        z_anchor = F.normalize(self.embed(x[anchors], mask[anchors]), dim=1)
        z_partner = F.normalize(self.embed(torch.as_tensor(values[partners], device=self.device),
                                           torch.as_tensor(masks[partners], device=self.device)), dim=1)
        logits = z_anchor @ z_partner.T / self.pair_temperature
        ## TWO ANCHORS ON THE SAME SEGMENT ARE NOT NEGATIVES OF EACH OTHER
        segment = torch.as_tensor(pairs.segment_codes[rows[anchors]], device=self.device)
        same_road = (segment[:, None] == segment[None, :]) & ~torch.eye(len(anchors), dtype=torch.bool, device=self.device)
        logits = logits.masked_fill(same_road, -np.inf)
        return F.cross_entropy(logits, torch.arange(len(anchors), device=self.device))

    def batch_loss(self, x, mask, lengths, rows):
        (x1, m1), (x2, m2), crop_length = two_overlapping_crops(x, mask, lengths, self.rng)
        x1, x2 = self.perturb(x1, m1), self.perturb(x2, m2)
        z1 = self.net(x1, m1)[:, -crop_length:]
        z2 = self.net(x2, m2)[:, :crop_length]
        loss = hierarchical_contrastive_loss(z1, z2)
        ## ONLY TRAINING BATCHES HAVE ROAD PAIRS: THE PAIRS ARE POSITIONS IN THE TRAINING ARRAYS
        if rows is not None and self._pairs_in_use is not None:
            loss = loss + self.pair_weight * self._road_pair_loss(x, mask, rows)
        return loss
