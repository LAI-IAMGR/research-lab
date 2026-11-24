"""What every encoder shares: oversampled batches, the training loop with early stopping, encoding, save / load.

A model only has to say how to build its network, how to compute the training loss of a batch, and how to turn
a batch into one vector per sequence. That keeps the benchmark fair: TS2Vec and the GRU autoencoder see the same
batches, the same oversampling, the same augmentations and the same early stopping.
"""

import contextlib
import time

import numpy as np
import torch

from roads.oversampling import draw_epoch

VALIDATION_SEED = 1234      # the same random crops, masks and noise on validation every epoch: losses are comparable


class EncoderModel:
    """Base of the encoders; subclasses set `kind` and implement build_network, batch_loss and embed."""

    kind = ""

    def __init__(self, n_channels, output_dim=320, learning_rate=1e-3, batch_size=64, dropout_channels=(),
                 dropout_probability=0.5, augmentation=None, device=None, seed=42, **architecture):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        self.net = self.build_network(n_channels, output_dim, **architecture).to(self.device)
        self.learning_rate = learning_rate
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=learning_rate)
        self.batch_size = batch_size
        self.dropout_channels = list(dropout_channels)
        self.dropout_probability = dropout_probability
        self.augmentation = augmentation    # training only; not saved with the model
        self.config = dict(n_channels=n_channels, output_dim=output_dim, **architecture)
        self.history = []

    # ---- what each model defines ----
    def build_network(self, n_channels: int, output_dim: int, **architecture) -> torch.nn.Module:
        raise NotImplementedError

    def batch_loss(self, x, mask, lengths, rows) -> torch.Tensor:
        """Training loss of one batch, training noise included; rows are the batch's positions in the training
        arrays, None for a validation batch."""
        raise NotImplementedError

    def embed(self, x, mask) -> torch.Tensor:
        """(B, output_dim) vectors; in training mode it applies the model's own random masking."""
        raise NotImplementedError

    # ---- shared ----
    @staticmethod
    def useful_lengths(mask: np.ndarray) -> np.ndarray:
        """Length up to the last step with data (0 for an empty sequence)."""
        has_data = mask.any(axis=1)
        last = mask.shape[1] - np.argmax(mask[:, ::-1], axis=1)
        return np.where(has_data, last, 0)

    def _batches(self, lengths: np.ndarray, shuffle: bool, weights: np.ndarray | None = None) -> list[np.ndarray]:
        """Batches of sequences of similar length (TS2Vec crops use the batch's shortest length).

        With weights, the epoch is drawn with replacement by weight first (oversampling); a sequence drawn twice
        into the same batch is kept once, because a copy of itself would be a false negative in a contrast."""
        rows = draw_epoch(weights, self.rng) if weights is not None else np.arange(len(lengths))
        jitter = self.rng.random(len(rows)) if shuffle else 0
        rows = rows[np.argsort(lengths[rows] + jitter, kind="stable")]
        batches = [rows[i:i + self.batch_size] for i in range(0, len(rows), self.batch_size)]
        if weights is not None:
            batches = [np.unique(b) for b in batches]
        if shuffle:
            self.rng.shuffle(batches)
        return [b for b in batches if len(b) > 1]

    def erase_dropout_channels(self, x):
        """Erase dropout_channels (e.g. OBD) in a random share of the sequences."""
        erase = torch.rand(x.size(0), 1, 1, device=x.device) < self.dropout_probability
        x = x.clone()
        x[:, :, self.dropout_channels] = x[:, :, self.dropout_channels] * ~erase
        return x

    def perturb(self, x, mask):
        """The training-time noise the representation must ignore: augmentation and channel dropout."""
        if self.augmentation is not None:
            x = self.augmentation(x, mask)
        if self.dropout_channels:
            x = self.erase_dropout_channels(x)
        return x

    def _epoch(self, values, mask, lengths, update_weights: bool, weights=None) -> float:
        """Mean loss over one pass through the sequences; with update_weights, an optimizer step per batch."""
        ## TRAIN MODE ON VALIDATION TOO: THE SAME RANDOM MASKING, DROPOUT, AUGMENTATION AND CHANNEL DROPOUT AS IN
        ## TRAINING. WITHOUT THEM TS2VEC ONLY HAD TO MATCH TWO CROPS OF THE SAME CLEAN WINDOW: ON THE ROAD ITS
        ## VALIDATION LOSS FELL TO ~0.02 BY EPOCH 50 (TRAINING ~4.4) AND EARLY STOPPING WATCHED A FLAT LINE
        self.net.train(True)
        total, count = 0.0, 0
        for rows in self._batches(lengths, shuffle=update_weights, weights=weights):
            x = torch.as_tensor(values[rows], device=self.device)
            m = torch.as_tensor(mask[rows], device=self.device)
            n = torch.as_tensor(lengths[rows], device=self.device)
            with torch.set_grad_enabled(update_weights):
                loss = self.batch_loss(x, m, n, rows if update_weights else None)
            if update_weights:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            total, count = total + loss.item() * len(rows), count + len(rows)
        return total / max(count, 1)

    def validation_loss(self, values, mask, lengths) -> float:
        """The loss on the validation sessions, without changing any weight."""
        with self._seeded_randomness(VALIDATION_SEED):
            return self._epoch(values, mask, lengths, update_weights=False)

    @contextlib.contextmanager
    def _seeded_randomness(self, seed: int):
        """Draw from generators seeded with `seed` inside the block, then give training its own generators back.

        Validation draws the same crops, masks and noise every epoch, so its losses differ only because the
        weights did, and training goes on drawing exactly what it would have drawn without validation."""
        training_rng = self.rng
        ## fork_rng ALSO RESTORES THE GPU GENERATOR: RESTORING ONLY THE CPU ONE MADE TRAINING'S MASKS ON THE GPU
        ## RESTART FROM THE SAME SEEDED STATE AFTER EVERY VALIDATION
        gpu_devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=gpu_devices, device_type="cuda"):
            torch.manual_seed(seed)
            self.rng = np.random.default_rng(seed)
            try:
                yield
            finally:
                self.rng = training_rng

    def prepare_training(self, values, mask, keep) -> None:
        """Hook for models that need the training arrays during batches (e.g. TS2Vec's road pairs)."""

    def fit(self, values, mask, validation_values=None, validation_mask=None, epochs=50, patience=8,
            min_learning_rate_fraction=0.01, sample_weights=None, verbose=True):
        """Train with early stopping on the validation loss (sessions never seen in training).

        The learning rate goes from learning_rate to learning_rate * min_learning_rate_fraction (cosine)."""
        lengths = self.useful_lengths(mask)
        keep = lengths >= 2
        values, mask, lengths = values[keep], mask[keep], lengths[keep]
        weights = None if sample_weights is None else np.asarray(sample_weights, float)[keep]
        self.prepare_training(values, mask, keep)
        if validation_values is not None:
            validation_lengths = self.useful_lengths(validation_mask)
            ok = validation_lengths >= 2
            validation_values, validation_mask = validation_values[ok], validation_mask[ok]
            validation_lengths = validation_lengths[ok]

        best, best_state, epochs_without_improvement = np.inf, None, 0
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs,
                                                              eta_min=self.learning_rate * min_learning_rate_fraction)
        for epoch in range(1, epochs + 1):
            started = time.time()
            loss = self._epoch(values, mask, lengths, update_weights=True, weights=weights)
            validation_loss = np.nan
            if validation_values is not None and len(validation_values) > 1:
                validation_loss = self.validation_loss(validation_values, validation_mask, validation_lengths)
            schedule.step()
            self.history.append((epoch, loss, validation_loss))
            if verbose:
                print(f"{self.kind} epoch {epoch:3d} | loss {loss:.4f} | validation {validation_loss:.4f} | "
                      f"lr {schedule.get_last_lr()[0]:.2e} | {time.time() - started:.0f} s", flush=True)
            monitored = loss if np.isnan(validation_loss) else validation_loss
            if monitored < best - 1e-4:
                best, epochs_without_improvement = monitored, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    if verbose:
                        print(f"early stopping: {patience} epochs without improvement (best {best:.4f})")
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.prepare_training(None, None, None)
        return self.history

    @torch.no_grad()
    def encode(self, values, mask, batch_size=512) -> np.ndarray:
        """One vector per sequence (evaluation mode: no masking, no dropout, no noise)."""
        self.net.eval()
        vectors = []
        for i in range(0, len(values), batch_size):
            x = torch.as_tensor(values[i:i + batch_size], device=self.device)
            m = torch.as_tensor(mask[i:i + batch_size], device=self.device)
            vectors.append(self.embed(x, m).cpu().numpy())
        return np.concatenate(vectors)

    @torch.no_grad()
    def encode_perturbed(self, values, mask, augmentation=None, batch_size=512, seed=0) -> np.ndarray:
        """Like encode, but with the perturbations the model was trained to ignore (its own random masking,
        dropout, dropout_channels erased and the augmentation). The clustering step uses it to calibrate
        confidence: a window whose class changes under these is close to a boundary between clusters."""
        torch.manual_seed(seed)
        self.net.train(True)
        vectors = []
        try:
            for i in range(0, len(values), batch_size):
                x = torch.as_tensor(values[i:i + batch_size], device=self.device)
                m = torch.as_tensor(mask[i:i + batch_size], device=self.device)
                if augmentation is not None:
                    x = augmentation(x, m)
                if self.dropout_channels:
                    x = self.erase_dropout_channels(x)
                vectors.append(self.embed(x, m).cpu().numpy())
        finally:
            self.net.eval()
        return np.concatenate(vectors)

    def save(self, path, **extra) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": self.kind, "config": self.config, "dropout_channels": self.dropout_channels,
                    "history": self.history, "state_dict": {k: v.cpu() for k, v in self.net.state_dict().items()},
                    **extra}, path)


def masked_max_pool(z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Max over the time steps with data -> (B, D); sequences without data give 0."""
    pooled = z.masked_fill(~mask.unsqueeze(-1), -np.inf).max(dim=1).values
    return torch.nan_to_num(pooled, neginf=0.0)
