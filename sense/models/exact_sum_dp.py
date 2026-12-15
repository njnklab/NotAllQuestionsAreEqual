"""Log-domain sum-constrained mixture-of-products inference.

Production inference uses forward/backward tables, not autograd marginals.
Unreachable states have exactly zero gradient. FP16/BF16 inputs are upcast.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def safe_logsumexp(x, dim):
    reachable = torch.isfinite(x).any(dim=dim, keepdim=True)
    finite_input = torch.where(reachable, x, torch.zeros_like(x))
    result = torch.logsumexp(finite_input, dim=dim)
    return torch.where(
        reachable.squeeze(dim), result, torch.full_like(result, -torch.inf)
    )


def _precision(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def forward_tables(weights):
    """weights [..., J, C]; returns J+1 tables [..., Smax+1]."""
    weights = _precision(weights)
    j_count, c_count = weights.shape[-2:]
    length = j_count * (c_count - 1) + 1
    initial = weights.new_full((*weights.shape[:-2], length), -torch.inf)
    initial[..., 0] = 0
    tables = [initial]
    for j in range(j_count):
        previous = tables[-1]
        shifted = [
            F.pad(previous[..., : length - c], (c, 0), value=-torch.inf)
            + weights[..., j, c, None]
            for c in range(c_count)
        ]
        tables.append(safe_logsumexp(torch.stack(shifted, dim=-2), -2))
    return tables


def log_partition(log_items, log_mixture, evidence):
    """All total scores: log_items [K,J,C], mixture [K], evidence [B,J,C]."""
    evidence = _precision(evidence)
    weights = log_items.to(evidence.dtype)[None] + evidence[:, None]
    final = forward_tables(weights)[-1]
    return safe_logsumexp(final + log_mixture.to(evidence.dtype)[None, :, None], 1)


def conditional_marginals(log_items, log_mixture, evidence):
    """Return probabilities [B,Smax+1,J,C] and log Z [B,Smax+1].

    The mixture is normalized *after* total conditioning. In particular, the
    component weights include the component-specific total partition function.
    """
    evidence = _precision(evidence)
    weights = log_items.to(evidence.dtype)[None] + evidence[:, None]
    front = forward_tables(weights)
    reverse = forward_tables(weights.flip(-2))
    b, k, j_count, c_count = weights.shape
    length = front[-1].shape[-1]
    log_z = safe_logsumexp(front[-1] + log_mixture[None, :, None], 1)
    s = torch.arange(length, device=evidence.device)[:, None]
    t = torch.arange(length, device=evidence.device)[None, :]
    item_results = []
    for j in range(j_count):
        category_results = []
        for c in range(c_count):
            remaining = s - c - t
            valid = (remaining >= 0) & (remaining < length)
            suffix = reverse[j_count - j - 1][..., remaining.clamp(0, length - 1)]
            terms = front[j][..., None, :] + suffix
            terms = terms.masked_fill(~valid, -torch.inf)
            subtotal = safe_logsumexp(terms, -1) + weights[..., j, c, None]
            numerator = safe_logsumexp(subtotal + log_mixture[None, :, None], 1)
            category_results.append(torch.exp(numerator - log_z))
        item_results.append(torch.stack(category_results, -1))
    marginal = torch.stack(item_results, -2)
    # Log-subtraction at extreme totals can accumulate FP32 roundoff. Each
    # item has exactly one categorical marginal; enforce its normalization.
    # In FP64 this changes only machine-roundoff, as checked by enumeration.
    marginal = marginal / marginal.sum(-1, keepdim=True)
    return marginal, log_z


def observed_log_prob(log_items, log_mixture, evidence, items):
    if items.ndim != 2 or items.shape[1:] != evidence.shape[1:2]:
        raise ValueError("Profile shape does not match item inventory")
    if (
        not torch.isfinite(items).all()
        or (
            (items < 0) | (items >= evidence.shape[-1]) | (items != items.round())
        ).any()
    ):
        raise ValueError("Observed profiles must contain complete integer categories")
    items = items.long()
    chosen_prior = (
        log_items[None]
        .expand(len(items), -1, -1, -1)
        .gather(-1, items[:, None, :, None].expand(-1, len(log_mixture), -1, 1))
        .squeeze(-1)
        .sum(-1)
    )
    log_q0 = torch.logsumexp(chosen_prior + log_mixture, 1)
    energy = evidence.gather(-1, items[..., None]).squeeze(-1).sum(-1)
    totals = items.sum(-1)
    z = (
        log_partition(log_items, log_mixture, evidence)
        .gather(1, totals[:, None])
        .squeeze(1)
    )
    return log_q0 + energy - z


def gauge_project(u):
    centered = u - u.mean(-1, keepdim=True)
    v = torch.arange(u.shape[-1], device=u.device, dtype=u.dtype)
    v = v - v.mean()
    alpha = (centered * v).sum((-2, -1), keepdim=True) / (
        u.shape[-2] * v.square().sum()
    )
    return centered - alpha * v
