"""Ridge predictions with a fold-specific item reference."""

import importlib

import numpy as np
import torch
from sense.models.exact_sum_dp import conditional_marginals
from sklearn.linear_model import RidgeCV

profile_fit = importlib.import_module("profile_fit")


def fold_item_reference(fd, J, device):
    """One expected item vector per total. Both sides use this fold's training prior."""
    with torch.inference_mode():
        marg, _ = conditional_marginals(
            fd["li_out"], fd["lm_out"], torch.zeros((1, J, 4), device=device)
        )
        table = (
            (marg[0] * torch.arange(4, device=device, dtype=marg.dtype))
            .sum(-1)
            .cpu()
            .numpy()
        )
    np.testing.assert_allclose(table.sum(1), np.arange(3 * J + 1), atol=2e-4, rtol=0)
    return table


def fold_layer_prediction(X, y, tr, va, mask, table):
    """No held-out response or residual enters standardization, selection or fitting."""
    assert np.intersect1d(tr, va).size == 0
    tr_nz = tr[mask[tr]]
    train_resid = y[tr_nz] - table[y[tr_nz].sum(1)]
    Ztr, Zva = profile_fit.standardize_and_project(X[tr], X[va])
    total = RidgeCV(alphas=np.logspace(0, 5.5, 16)).fit(
        Ztr, y[tr].sum(1).astype(np.float64)
    )
    Ztrn, Zvan = profile_fit.standardize_and_project(X[tr_nz], X[va])
    profile = RidgeCV(alphas=np.logspace(1, 6, 16)).fit(Ztrn, train_resid)
    return total.predict(Zva), profile.predict(Zvan), train_resid.mean(0)
