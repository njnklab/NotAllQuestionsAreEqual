"""Screen descriptors using the training data from each outer fold."""

from collections import defaultdict

import folds as s
import numpy as np
import torch
from prepare import dest

REPS = 10000
SEED = 41488


def std(x):
    a = x - x.mean(0)
    norm = np.sqrt((a * a).sum(0))
    assert np.all(norm > 1e-10)
    return a / norm


def load(c):
    cached = torch.load(dest / (c + "_cv.pt"), map_location="cpu", weights_only=False)
    y = cached["y"]
    v = cached["cv"]
    m = v["mask_dev"]
    with np.load(dest / (c + "_egemaps.npz")) as z:
        np.testing.assert_array_equal(y, z["y"])
        x = z["x"].astype(float)
    j = y.shape[1]
    total = y.sum(1)
    assert x.shape[1] == 88
    assert np.all(np.isfinite(x))
    fold = np.full(len(m), -1)
    inputs = []
    for fi, fd in enumerate(v["folds"]):
        mu = s.fold_item_reference(fd, j, torch.device("cpu")).astype(float)
        tr = fd["tr_idx"]
        idx = tr[m[tr]]
        va = fd["va_idx"]
        assert (fold[va] < 0).all()
        fold[va] = fi
        assert not np.intersect1d(idx, va).size
        expected = mu[total[idx]]
        resid = y[idx] - expected
        # Permutations within a single outer fold and total preserve all per-fold
        # target means and scales. Precompute the invariant projection terms.
        xs = std(x[idx])
        inp = dict(
            i=idx,
            xt=xs.T.copy(),
            offset=xs.T @ expected,
            sd=np.linalg.norm(resid - resid.mean(0), axis=0),
            r=xs.T @ std(np.column_stack([total[idx], resid])),
        )
        inputs.append(inp)
    assert (fold >= 0).all()
    groups = defaultdict(list)
    for i in np.where(m)[0]:
        groups[int(fold[i]), int(total[i])].append(i)
    groups = [np.array(v) for v in groups.values() if len(v) > 1]
    cf = np.stack([z["r"] for z in inputs])
    return dict(y=y, fold=fold, inputs=inputs, groups=groups, r=cf, mask=m)
