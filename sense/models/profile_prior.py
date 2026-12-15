from __future__ import annotations

import torch
from torch import nn

from .exact_sum_dp import conditional_marginals, observed_log_prob


class ProfilePrior(nn.Module):
    def __init__(self, n_items, components=1, categories=4, frequencies=None):
        super().__init__()
        if frequencies is None:
            frequencies = torch.ones(n_items, categories) / categories
        initial = frequencies.log()[None].repeat(components, 1, 1)
        self.item_logits = nn.Parameter(initial + 0.02 * torch.randn_like(initial))
        self.mixture_logits = nn.Parameter(torch.zeros(components))
        self.register_buffer("reference", frequencies.clone())

    @property
    def log_items(self):
        return self.item_logits.log_softmax(-1)

    @property
    def log_mixture(self):
        return self.mixture_logits.log_softmax(-1)

    @property
    def n_items(self):
        return self.item_logits.shape[1]

    def log_prob(self, evidence, items):
        return observed_log_prob(self.log_items, self.log_mixture, evidence, items)

    def marginals(self, evidence):
        return conditional_marginals(self.log_items, self.log_mixture, evidence)

    def shrinkage(self):
        logp = self.log_items
        return (logp.exp() * (logp - self.reference.log())).sum(-1).mean()

    def freeze(self):
        self.eval()
        self.requires_grad_(False)
        return self
