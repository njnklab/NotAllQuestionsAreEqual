"""Paired held-out scores for population, total-only and speech-augmented estimates."""

import importlib

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

s = importlib.import_module("profile_calibration")
d = s.profile_fit
RIDGE = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0]
CPU = torch.device("cpu")
NBOOT, SEED = 2000, 123


def total_probs(X, y, fold, outer_seed=42):
    """Fit and calibrate a ridge model on the same splits as the profile models."""
    n, j = y.shape
    smax = 3 * j
    tot = y.sum(1)
    pa = np.full((n, smax + 1), np.nan)
    pb = np.full_like(pa, np.nan)
    logs = []
    outer = StratifiedKFold(5, shuffle=True, random_state=outer_seed)
    for f, (tr, va) in enumerate(outer.split(np.zeros(n), d.severity_strata(y))):
        assert np.array_equal(np.flatnonzero(fold == f), va)
        assert np.array_equal(np.flatnonzero(fold != f), tr)
        st = d.severity_strata(y[tr])
        if np.unique(st, return_counts=True)[1].min() < 4:
            st = (tot[tr] >= np.median(tot[tr])).astype(int)
        inner = list(
            StratifiedKFold(4, shuffle=True, random_state=100 + f).split(
                np.zeros(len(tr)), st
            )
        )
        pred = np.full((len(RIDGE), len(tr)), np.nan)

        def fit(i, k):
            z, v = d.standardize_and_project(X[i], X[k], pca_dim=None)
            out = s._gpu_svd_ridge_multi(z, tot[i].astype(float), v, RIDGE, CPU)
            return np.clip(out[:, :, 0], 0.0, float(smax))

        for i, k in inner:
            pred[:, k] = fit(tr[i], tr[k])
        assert np.isfinite(pred).all()
        best = int(np.argmin(((pred - tot[tr]) ** 2).mean(1)))
        test = fit(tr, va)[best]
        prior = s._fit_empirical_total_prior(tot[tr], smax, alpha=0.5)
        pa[va] = prior
        pb[va], cal = s._calibrate_discrete_total_probs(
            pred[best], tot[tr], test, smax, inner, prior
        )
        logs.append(
            dict(
                fold=f,
                train_n=len(tr),
                valid_n=len(va),
                ridge_alpha=RIDGE[best],
                tilt_l2=cal["best_l2"],
                tilt_s=cal["w"][0],
                tilt_zero=cal["w"][1],
            )
        )
    for p in (pa, pb):
        assert np.all(p > 0) and np.max(abs(p.sum(1) - 1)) < 1e-12
    return pa, pb, logs


def bootstrap(name, sample, cols, v):
    """Percentile intervals for row-paired observations, using common draws."""
    n = len(v)
    rng = np.random.default_rng(SEED)
    draws = np.empty((NBOOT, len(cols)))
    for i in range(0, NBOOT, 50):
        ids = rng.integers(0, n, size=(50, n))
        for k in range(len(cols)):
            draws[i : i + 50, k] = v[:, k][ids].mean(axis=1)
    out = dict(cohort=name, sample=sample, n=n)
    for key, est, (lo, hi) in zip(
        cols, v.mean(0), np.percentile(draws, [2.5, 97.5], axis=0).T
    ):
        out.update({key: est, key + "_lo": lo, key + "_hi": hi})
    return out, draws


def summarize(name, sample, base):
    """Use identical participant draws for all three scores and all contrasts."""
    a, b, c = base.T
    v = np.column_stack([a, b, c, b - a, c - b, c - a])
    assert np.max(np.abs(v[:, 3] + v[:, 4] - v[:, 5])) < 1e-12
    cols = ["L_A", "L_B", "L_C", "delta_total", "delta_profile", "delta_joint"]
    out, draws = bootstrap(name, sample, cols, v)
    assert np.max(np.abs(draws[:, 3] + draws[:, 4] - draws[:, 5])) < 1e-12
    return out


def zero_split(name, total, pa, pb):
    """Exploratory factorization at zero. Retain all positive scores including 3J."""
    a0, b0 = pa[:, 0], pb[:, 0]
    pos = total > 0
    delta_event = np.where(pos, np.log1p(-b0) - np.log1p(-a0), np.log(b0) - np.log(a0))
    obs = np.arange(len(total)), total
    delta_total = np.log(pb[obs]) - np.log(pa[obs])
    delta_positive = np.zeros_like(delta_total)
    delta_positive[pos] = np.log(pb[obs][pos] / (1 - b0[pos])) - np.log(
        pa[obs][pos] / (1 - a0[pos])
    )
    v = np.column_stack([delta_event, delta_positive, delta_total])
    assert np.max(abs(v[:, 0] + v[:, 1] - v[:, 2])) < 1e-12
    cols = ["delta_zero_vs_positive", "delta_magnitude", "delta_total"]
    rows = []
    for tag, x in [("full", v), ("positive", v[pos])]:
        out, draws = bootstrap(name, tag, cols, x)
        assert np.max(abs(draws[:, 0] + draws[:, 1] - draws[:, 2])) < 1e-12
        rows.append(out)
    return rows


def decompose(name, X, y, fold, joint):
    """Keep predictions in memory and return aggregate statistics only."""
    n, j = y.shape
    total = y.sum(1)
    eligible = (total > 0) & (total < 3 * j)
    q = joint.copy()
    if (~eligible).any() and np.max(abs(q[:, ~eligible])) >= 1e-4:
        raise ArithmeticError("Nonzero conditional score on singleton support")
    q[:, ~eligible] = 0.0
    pa, pb, hp = total_probs(X, y, fold)
    obs = np.arange(n), total
    a, b = np.log(pa[obs]), np.log(pb[obs])
    base = np.column_stack([a + q[0], b + q[0], b + q[1]])
    assert np.allclose(base[:, 2] - base[:, 1], q[1] - q[0])
    groups = [
        ("full", np.ones(n, dtype=bool)),
        ("nonboundary", eligible),
        ("boundary", ~eligible),
    ]
    scores = [summarize(name, tag, base[mask]) for tag, mask in groups if mask.any()]
    off_a, off_b = [np.log(p[:, 1:-1].sum(1)) for p in (pa, pb)]
    restricted = base - np.column_stack([off_a, off_b, off_b])
    scores.append(summarize(name, "nonboundary_renormalized", restricted[eligible]))
    return dict(scores=scores, folds=hp, zero_split=zero_split(name, total, pa, pb))
