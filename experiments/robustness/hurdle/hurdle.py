"""Two-stage ridge + likelihood calibration. All computation is within outer training folds."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold

PENALTIES = (0.01, 0.1, 1.0, 5.0, 25.0, 100.0, 1000.0)


def score_ridge(X, y, partitions, train, test, bounds, d):
    """Return selected inner out-of-fold predictor and refit predictions."""

    def predict(a, b):
        z, v = d.d.standardize_and_project(X[a], X[b], pca_dim=None)
        out = d.s._gpu_svd_ridge_multi(z, y[a].astype(float), v, d.RIDGE, d.CPU)
        return np.clip(out[:, :, 0], *bounds)

    oof = np.full((len(d.RIDGE), len(y)), np.nan)
    for a, b in partitions:
        assert not np.intersect1d(a, b).size
        assert not np.intersect1d(np.r_[a, b], test).size
        oof[:, b] = predict(a, b)
    assert np.isfinite(oof[:, train]).all()
    best = np.argmin(((oof[:, train] - y[train]) ** 2).mean(axis=1))
    return oof[best], predict(train, test)[best], d.RIDGE[best]


def probabilities(z, prior, grid, weight):
    return softmax(np.log(prior)[None, :] + weight * z[:, None] * grid[None, :], axis=1)


def calibration(z, y, prior, grid, penalty):
    """Single slope minimizing total negative log likelihood plus L2/2."""

    def gradient(w):
        means = probabilities(z, prior, grid, w) @ grid
        return (means - grid[y]) @ z + penalty * w

    bracket = 1.0
    while gradient(bracket) < 0 or gradient(-bracket) > 0:
        bracket *= 2
        assert bracket < 1e7
    return brentq(gradient, -bracket, bracket, xtol=1e-10)


def head(oof, rawtest, train, test, partitions, total, smax, event):
    # For a positive-only score, use a 0-based index for the positive grid 1,...,3J.
    y = (total > 0).astype(int) if event else total - 1
    grid = np.array([0.0, 1.0]) if event else np.arange(1, smax + 1, dtype=float)
    if not event:
        grid = (grid - grid.mean()) / (grid.std() + 1e-6)

    def prior(a):
        if event:
            counts = np.array(
                [(total[a] == 0).sum() + 0.5, (total[a] > 0).sum() + 0.5 * smax]
            )
        else:
            assert (total[a] > 0).all()
            counts = np.bincount(total[a], minlength=smax + 1)[1:] + 0.5
        return counts / counts.sum()

    def standardize(a, v):
        return (v - oof[a].mean()) / (oof[a].std() + 1e-6)

    losses = []
    for l2 in PENALTIES:
        loss = 0.0
        for a, b in partitions:
            p = prior(a)
            w = calibration(standardize(a, oof[a]), y[a], p, grid, l2)
            pred = probabilities(standardize(a, oof[b]), p, grid, w)
            loss -= np.log(pred[np.arange(len(b)), y[b]]).sum()
        losses.append(loss)
    reg = PENALTIES[np.argmin(losses)]
    p = prior(train)
    w = calibration(standardize(train, oof[train]), y[train], p, grid, reg)
    return probabilities(standardize(train, rawtest), p, grid, w), p, reg, w


def fit_head(X, y, fold, pa, d):
    n, j = y.shape
    total = y.sum(1)
    smax = 3 * j
    h = np.full_like(pa, np.nan)
    hp = []
    for f in range(5):
        print("two-part fold", f, flush=True)
        tr = np.flatnonzero(fold != f)
        test = np.flatnonzero(fold == f)
        strata = d.d.severity_strata(y[tr])
        if np.unique(strata, return_counts=True)[1].min() < 4:
            strata = (total[tr] >= np.median(total[tr])).astype(int)
        inner = [
            (tr[a], tr[b])
            for a, b in StratifiedKFold(4, shuffle=True, random_state=100 + f).split(
                np.zeros(len(tr)), strata
            )
        ]

        def positive(a):
            return a[total[a] > 0]

        posinner = [(positive(a), positive(b)) for a, b in inner]
        pos = positive(tr)
        # Both predictions are made for every outer test person; no response used at inference.
        b0, b1, br = score_ridge(X, total > 0, inner, tr, test, (0.0, 1.0), d)
        m0, m1, mr = score_ridge(X, total, posinner, pos, test, (1.0, float(smax)), d)
        event, be, bl, bw = head(b0, b1, tr, test, inner, total, smax, True)
        magnitude, bm, ml, mw = head(m0, m1, pos, test, posinner, total, smax, False)
        assert np.allclose(np.r_[be[0], be[1] * bm], pa[test], rtol=0, atol=1e-12)
        h[test, 0] = event[:, 0]
        h[test, 1:] = event[:, 1:] * magnitude
        hp.append(
            dict(
                fold=f,
                n_train=len(tr),
                n_train_pos=len(pos),
                n_test=len(test),
                alpha_binary=br,
                alpha_positive=mr,
                l2_binary=bl,
                l2_positive=ml,
                slope_binary=bw,
                slope_positive=mw,
            )
        )
    assert (h > 0).all() and np.max(np.abs(h.sum(axis=1) - 1)) < 1e-12
    return h, hp
