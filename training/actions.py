"""Vectorised equivalent of submission.model.policy_stats for high-throughput training.

torch.distributions validates arguments with a device sync per head, which dominates small GPU batches.
"""
from __future__ import annotations

import torch

from submission.model import GROUP_SIZES

WIDTH = max(GROUP_SIZES)
_SLOT = torch.tensor([g * WIDTH + c for g, size in enumerate(GROUP_SIZES) for c in range(size)])


def grouped_log_probs(logits):
    """(..., sum(sizes)) -> (..., groups, WIDTH) log probabilities; missing choices get about -1e9."""
    padded = torch.full((*logits.shape[:-1], len(GROUP_SIZES) * WIDTH), -1e9, dtype=logits.dtype, device=logits.device)
    padded = padded.index_copy(-1, _SLOT.to(logits.device), logits)
    return padded.unflatten(-1, (len(GROUP_SIZES), WIDTH)).log_softmax(-1)


def sample(logits):
    log_probs = grouped_log_probs(logits)
    noise = -torch.log(-torch.log(torch.rand_like(log_probs).clamp(1e-10, 1 - 1e-7)))
    actions = (log_probs + noise).argmax(-1)
    return actions, log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1).sum(-1)


def evaluate_actions(logits, actions):
    log_probs = grouped_log_probs(logits)
    chosen = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1).sum(-1)
    return chosen, -(log_probs.exp() * log_probs).sum((-1, -2))
