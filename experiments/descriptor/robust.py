"""Exploratory alignment of leading E-DAIC pairs, preserving the discovery order."""

import numpy as np

val, lead, win, sign, groups = (None,) * 5

sizes = [10, 20, 30, 40, 50, 88]


def perm(seed):
    rng = np.random.default_rng(seed)
    target = val["y"].copy()
    for ids in groups:
        target[ids] = val["y"][rng.permutation(ids)]
    corr = np.stack(
        [
            ((d["xt"] @ target[d["i"]] - d["offset"]) / d["sd"])[:, :8]
            for d in val["inputs"]
        ]
    )
    l = np.median(corr, 0)[lead, win[lead]] * sign
    return [l[:n].mean() for n in sizes] + [np.sum(l[:30] > 0)]
