"""Reconstruct symptom profiles from held-out scalar predictions and score paired routes."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

COHORTS = {"edaic": "E-DAIC", "sentic": "SENTIC"}


def load_archive(repo=None):
    """Load the local, installed suite. Accept the old repo argument for adapters."""
    import importlib

    return importlib.import_module("profile_calibration")


def score(root, cohort, model, suite):
    with np.load(root / "inputs" / f"{cohort}.npz") as data:
        y = data["y"].astype(int)
        fold = data["fold"]
    with np.load(root / "inputs" / f"prior_{cohort}.npz") as prior:
        means = prior["means"].astype(float)
    with np.load(root / "preds" / f"{cohort}_{model}.npz") as pred:
        direct = np.asarray(pred["direct_oof"], dtype=float)
        scalar = np.asarray(pred["s_oof"], dtype=float)
        inner = np.asarray(pred["s_inner"], dtype=float)
    n, j = y.shape
    s_max = 3 * j
    total = y.sum(axis=1)
    assert set(np.unique(fold)) == set(range(5))
    assert direct.shape == y.shape and scalar.shape == (n,) and inner.shape == (5, n)
    assert np.isfinite(direct).all() and np.isfinite(scalar).all()
    assert (y >= 0).all() and (y <= 3).all()
    assert means.shape == (5, s_max + 1, j) and np.isfinite(means).all()
    assert np.max(np.abs(means.sum(axis=2) - np.arange(s_max + 1))) < 1e-4
    assert means.min() >= -1e-6 and means.max() <= 3 + 1e-6
    reconstructed = np.full(y.shape, np.nan)
    for f in range(5):
        tr, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        assert np.isfinite(inner[f, tr]).all() and np.isnan(inner[f, ev]).all()
        s_train = total[tr]
        strata = np.digitize(s_train, [1, 5, 10])
        splits = list(
            StratifiedKFold(3, shuffle=True, random_state=100 + f).split(tr, strata)
        )
        prior = suite._fit_empirical_total_prior(s_train, s_max)
        probabilities, _ = suite._calibrate_discrete_total_probs(
            inner[f, tr], s_train, scalar[ev], s_max, splits, prior
        )
        assert probabilities.min() >= 0 and np.allclose(probabilities.sum(axis=1), 1)
        reconstructed[ev] = probabilities @ means[f]
    assert np.isfinite(reconstructed).all()
    np.savez_compressed(
        root / "results" / f"{cohort}_{model}_errors.npz",
        total_only=np.square(np.clip(reconstructed, 0, 3) - y).mean(axis=1),
        direct=np.square(np.clip(direct, 0, 3) - y).mean(axis=1),
    )
    print("scored", cohort, model, flush=True)


def bootstrap_deltas(errors, rng, resamples):
    # The same participant draws index both routes and all models within a cohort.
    n, k, _ = errors.shape
    bootstrap = np.empty((resamples, k))
    for start in range(0, resamples, 64):
        size = min(64, resamples - start)
        ids = rng.integers(n, size=(size, n))
        counts = np.zeros((size, n), dtype=float)
        for b, indices in enumerate(ids):
            counts[b] = np.bincount(indices, minlength=n)
        rmse = np.sqrt((counts @ errors.reshape(n, -1) / n).reshape(size, k, 2))
        bootstrap[start : start + size] = rmse[:, :, 1] - rmse[:, :, 0]
    return bootstrap


if __name__ == "__main__":
    import os

    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cohort", choices=COHORTS)
    p.add_argument("model")
    args = p.parse_args()
    torch.set_num_threads(1)
    score(args.root, args.cohort, args.model, load_archive())
