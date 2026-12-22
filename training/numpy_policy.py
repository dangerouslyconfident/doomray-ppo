"""MemoryPolicy inference in NumPy, so rollout workers never load PyTorch (about 1.5 GB of commit each).

Tests check it against the PyTorch network; only the trainer uses it, the released agent does not.
"""
from __future__ import annotations

import numpy as np

SIZES = (3, 3, 3, 2, 2, 2)
_VALID = np.arange(3)[None] < np.array(SIZES)[:, None]  # (heads, 3)


def _relu(x):
    return np.maximum(x, 0, out=x)


def _norm(x, w, b):
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w + b


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


class NumpyPolicy:
    def __init__(self, config):
        self.hidden_size = config["hidden_size"]
        self.windows = [(np.arange(0, length, stride)[:, None] + np.arange(size) - pad) % length
                        for length, stride, size, pad in ((64, 1, 5, 2), (64, 2, 5, 2), (32, 2, 3, 1))]

    def load(self, weights):
        self.w = {k: v if k.endswith("embed.weight") or v.ndim < 2 else v for k, v in weights.items()}
        self.kernels = [weights[f"ray_conv.{i}.weight"].reshape(len(weights[f"ray_conv.{i}.weight"]), -1).T
                        for i in (0, 2, 4)]

    def _linear(self, name, x):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def __call__(self, obs, hidden, previous, start):
        w, n = self.w, len(hidden)
        distance = obs["distance"][..., None]
        x = np.concatenate([distance, np.exp(-8 * distance), w["hit_embed.weight"][obs["hit_type"]],
                            np.broadcast_to(w["bearing"], (n, 64, 2))], -1)
        for window, kernel, i in zip(self.windows, self.kernels, (0, 2, 4)):
            # (n, positions, taps, channels) -> channels first within each window, as in Conv1d.
            taps = x[:, window].transpose(0, 1, 3, 2).reshape(n, len(window), -1)
            x = _relu(taps @ kernel + w[f"ray_conv.{i}.bias"])
        x = self._linear("ray_conv.7", x.transpose(0, 2, 1).reshape(n, -1))
        spatial = _relu(_norm(x, w["ray_conv.8.weight"], w["ray_conv.8.bias"]))
        size = w["entity_score.weight"].shape[1]
        attended, maximum = np.zeros((n, 4, size), np.float32), np.zeros((n, size), np.float32)
        present = int(obs["mask"].sum(1).max(initial=0))  # entities are packed at the front
        if present:
            features, mask = obs["entities"][:, :present], obs["mask"][:, :present, None] > 0
            e = np.concatenate([features, np.exp(-16 * features[..., :1]),
                                w["entity_embed.weight"][obs["entity_type"][:, :present]]], -1)
            e = _relu(self._linear("entity_mlp.2", _relu(self._linear("entity_mlp.0", e)))) * mask
            score = np.where(mask, self._linear("entity_score", e), -1e4)
            score = np.exp(score - score.max(1, keepdims=True)) * mask
            score /= np.maximum(score.sum(1, keepdims=True), 1e-20)
            attended, maximum = score.transpose(0, 2, 1) @ e, e.max(1)
        keep = (1 - start)[:, None]
        vitals = _relu(self._linear("vitals_mlp.0", np.concatenate([obs["vitals"], previous * keep], -1)))
        x = self._linear("fusion.0", np.concatenate([spatial, attended.reshape(n, -1), maximum, vitals], -1))
        latent = _relu(_norm(x, w["fusion.1.weight"], w["fusion.1.bias"]))
        hidden = hidden * keep
        ir, iz, inew = np.split(latent @ w["gru.weight_ih"].T + w["gru.bias_ih"], 3, -1)
        hr, hz, hnew = np.split(hidden @ w["gru.weight_hh"].T + w["gru.bias_hh"], 3, -1)
        reset, gate = _sigmoid(ir + hr), _sigmoid(iz + hz)
        hidden = (1 - gate) * np.tanh(inew + reset * hnew) + gate * hidden
        features = _relu(self._linear("head.0", np.concatenate([latent, hidden], -1)))
        return self._linear("actor", features).astype(np.float32), hidden.astype(np.float32)


def sample(logits, rng):
    """Returns the chosen option per head, the total log probability and the nine buttons."""
    padded = np.full((len(logits), 18), -1e9, np.float32)
    padded[:, _VALID.ravel()] = logits
    padded = padded.reshape(-1, 6, 3)
    log_probs = padded - padded.max(-1, keepdims=True)
    log_probs -= np.log(np.exp(log_probs).sum(-1, keepdims=True))
    groups = (log_probs + rng.gumbel(size=log_probs.shape)).argmax(-1)
    log_prob = np.take_along_axis(log_probs, groups[..., None], -1)[..., 0].sum(-1)
    pressed = np.stack([groups[:, 0] == 1, groups[:, 0] == 2, groups[:, 1] == 1, groups[:, 1] == 2,
                        groups[:, 2] == 1, groups[:, 2] == 2, groups[:, 3] == 1, groups[:, 4] == 1,
                        groups[:, 5] == 1], -1).astype(np.int8)
    return groups, log_prob, pressed
