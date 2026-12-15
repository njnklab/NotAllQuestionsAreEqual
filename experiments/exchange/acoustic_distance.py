"""Acoustic distance vs profile distance, independent of all three regressors."""

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata


def model_free(z, y, groups, nrep, seed):
    rng = np.random.default_rng(seed)
    observed = 0.0
    null = np.zeros(nrep)
    valid = 0
    npeople = npairs = same = 0
    for ix in groups:
        n = len(ix)
        if n < 3 or np.all(y[ix] == y[ix[0]]):
            continue
        dx = pdist(z[ix], metric="euclidean")
        dy = pdist(y[ix], metric="cityblock") / 2
        if np.ptp(dx) <= 0 or np.ptp(dy) <= 0:
            continue

        def unitrank(x):
            r = rankdata(x, method="average")
            r -= r.mean()
            return r / np.linalg.norm(r)

        xr, yr = unitrank(dx), unitrank(dy)
        observed += n * (xr @ yr)
        A = squareform(yr)
        i, j = np.triu_indices(n, k=1)
        for s in range(0, nrep, 64):
            r = min(64, nrep - s)
            p = rng.permuted(np.broadcast_to(np.arange(n), (r, n)), axis=1)
            target = A[p[:, i], p[:, j]]
            if not s:
                np.testing.assert_allclose(
                    target[0], unitrank(pdist(y[ix[p[0]]], metric="cityblock") / 2)
                )
            null[s : s + r] += n * (target @ xr)
        valid += 1
        npeople += n
        npairs += len(dx)
        same += int((dy == 0).sum())
    observed /= npeople
    null /= npeople
    p = (1 + (abs(null) >= abs(observed) - 1.0e-13).sum()) / (nrep + 1)
    return dict(
        groups=valid,
        people=npeople,
        pairs=npairs,
        identical_profiles=same,
        weighted_rho=observed,
        two_sided_p=p,
        draws=nrep,
        null_q025=np.quantile(null, 0.025),
        null_q975=np.quantile(null, 0.975),
    )
