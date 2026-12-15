"""Frozen questionnaire priors fitted on training responses."""

from __future__ import annotations

from typing import Optional

import torch
from torch.nn import functional as F

from .profile_prior import ProfilePrior


def _validate_items(items: torch.Tensor, *, n_items: Optional[int] = None):
    if (
        items.ndim != 2
        or not len(items)
        or not items.shape[1]
        or (n_items is not None and items.shape[1] != n_items)
    ):
        raise ValueError("Expected nonempty [N, J] integer PHQ profiles")
    if (
        not torch.isfinite(items).all()
        or ((items < 0) | (items > 3) | (items != items.round())).any()
    ):
        raise ValueError("PHQ categories must be integers in {0, 1, 2, 3}")


@torch.no_grad()
def fit_control_prior(
    train_items,
    components: int = 1,
    smoothing: float = 0.5,
    seed: int = 11,
    epochs: int = 100,
) -> ProfilePrior:
    """Fit frozen K-component product prior on training PHQ responses only."""
    items = torch.as_tensor(train_items, device="cpu").detach()
    _validate_items(items)
    indicators = F.one_hot(items.long(), num_classes=4).to(torch.float64)
    counts = indicators.sum(0) + smoothing
    frequencies = counts / counts.sum(-1, keepdim=True)
    weights = torch.full((components,), 1.0 / components, dtype=torch.float64)
    categories = frequencies[None].repeat(components, 1, 1)
    if components > 1:
        gen = torch.Generator().manual_seed(seed)
        anchors = torch.randperm(len(items), generator=gen)[:components]
        categories = 0.75 * frequencies[None] + 0.25 * indicators[anchors]
        for _ in range(epochs):
            joint = (
                torch.einsum("njc,kjc->nk", indicators, categories.log())
                + weights.log()
            )
            resp = joint.softmax(-1)
            weights = resp.sum(0) + smoothing
            weights /= weights.sum()
            c_counts = torch.einsum("nk,njc->kjc", resp, indicators) + smoothing
            categories = c_counts / c_counts.sum(-1, keepdim=True)
    with torch.random.fork_rng(devices=[]):
        prior = ProfilePrior(
            items.shape[1], components, frequencies=frequencies.float()
        )
    prior.item_logits.copy_(categories.log())
    prior.mixture_logits.copy_(weights.log())
    return prior.freeze()
