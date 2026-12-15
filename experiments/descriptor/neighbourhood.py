"""Compare removal of a descriptor family against equal-sized random masks."""

import csv
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

os.umask(0o077)
root = Path("outputs/descriptor")
priv = root / "private"
out = root / "results"
out.mkdir(exist_ok=True, parents=True)
groups = {"Pitch": np.arange(10), "Timing": np.arange(81, 87)}
ks = (10, 20, 40)
reps = 400


def nearest(d):
    # Self has infinite distance and can never be selected.
    ids = np.argpartition(d, max(ks) - 1, axis=1)[:, : max(ks)]
    order = np.argsort(np.take_along_axis(d, ids, axis=1), axis=1)
    return np.take_along_axis(ids, order, axis=1)


def change(mask):
    v = X[:, mask].copy(order="C")
    nei = nearest(D - cdist(v, v, "sqeuclidean"))
    ranks = np.take_along_axis(initial_ranks, nei, axis=1)
    return np.stack([(ranks[:, :k] > k).mean(1) for k in ks])


def compute(c):
    global X, D, initial_ranks
    with np.load(priv / (c + "_egemaps.npz")) as z:
        y = z["y"]
        active = (y.sum(1) > 0) & (y.sum(1) < y.shape[1] * 3)
        X = StandardScaler().fit_transform(z["x"][active].astype(np.float64))
    assert X.shape[1] == 88 and len(X) > max(ks)
    D = cdist(X, X, "sqeuclidean")
    np.fill_diagonal(D, np.inf)
    orig = nearest(D)
    initial_ranks = np.full(D.shape, 255, np.uint8)
    np.put_along_axis(initial_ranks, orig, np.arange(1, 1 + max(ks))[None, :], axis=1)
    assert np.all(orig != np.arange(len(X))[:, None])
    rows = []
    arrays = {}
    with get_context("fork").Pool(5) as mp:
        for fam, mask in groups.items():
            drop = change(mask)
            keep = np.delete(X, mask, axis=1)
            new_d = cdist(keep, keep, "sqeuclidean")
            np.fill_diagonal(new_d, np.inf)
            new = nearest(new_d)
            for i, k in enumerate(ks):
                bysets = np.array(
                    [1 - len(set(a[:k]) & set(b[:k])) / k for a, b in zip(orig, new)]
                )
                np.testing.assert_allclose(drop[i], bysets, atol=1e-12)
            # Same random masks in the two cohorts. Equal size sampled from all 88.
            rng = np.random.default_rng(414880 + len(mask))
            masks = [rng.choice(88, len(mask), replace=False) for _ in range(reps)]
            ref = np.stack(mp.map(change, masks, chunksize=5))
            arrays[fam + "_change"] = drop[1]
            arrays[fam + "_control"] = ref[:, 1].mean(0)
            for i, k in enumerate(ks):
                b = ref[:, i].mean(1)
                entry = dict(
                    cohort=c,
                    family=fam,
                    n=len(X),
                    dims=len(mask),
                    k=k,
                    loss=drop[i].mean(),
                    rand_mean=b.mean(),
                    rand_lo=np.quantile(b, 0.025),
                    rand_hi=np.quantile(b, 0.975),
                    excess=drop[i].mean() - b.mean(),
                    n_random=reps,
                )
                rows.append(entry)
                if k == 20:
                    print(entry, flush=True)
    np.savez(priv / f"{c}_paired_space.npz", **arrays)
    return rows


if __name__ == "__main__":
    start = time.monotonic()
    rows = compute("E-DAIC") + compute("SENTIC")
    with (out / "neighbour_turnover.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("seconds", round(time.monotonic() - start, 2))
