"""Moderation of item-specific speech slopes by observed PHQ total.

Use the same private inputs as scalar.py. The Python path must contain the
directory holding scalar.py and the released scripts/ directory. The reference
grid and inner/outer partitions are those of the primary conditional analysis.
Only aggregate tables are written.
"""

from __future__ import annotations
import argparse
import csv
import multiprocessing as mp
from pathlib import Path
import time

import scalar as ref
import numpy as np
import torch
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scalar import dp, observed_log_prob

c, d = ref.c, ref.d
device = ref.device


def prepare(tr, va, k, sm, seed):
    """Standardise speech and score separately, then form products."""
    assert not np.intersect1d(tr, va).size
    li, lm = d.fit_single_prior(y[tr], k, sm, device, seed_base=seed)
    tr, va = tr[mask[tr]], va[mask[va]]
    xtr, xva = d.standardize_and_project(x[tr], x[va])
    s_std = (s - s[tr].mean()) / s[tr].std()
    assert abs(s_std[tr].mean()) < 1e-10 and abs(s_std[tr].std() - 1) < 1e-10
    xtr, xva = xtr.astype(float), xva.astype(float)

    def batch(z, v):
        return (
            tr,
            va,
            np.column_stack([phi[tr], z]),
            np.column_stack([phi[va], v]),
            li,
            lm,
        )

    main = batch(xtr, xva)
    z = np.column_stack([xtr, xtr * s_std[tr, None]])
    v = np.column_stack([xva, xva * s_std[va, None]])
    if len(z) < z.shape[1]:
        # A thin right basis preserves the row space for isotropic ridge fitting.
        # Any coefficient orthogonal to it has zero fitted effect on training data.
        _, _, basis = np.linalg.svd(z, full_matrices=False)
        z, v = z @ basis.T, v @ basis.T
    return main, batch(z, v)


def fit(batch, ls, lx=None, check=False):
    """Penalised conditional likelihood, identical sum support for all models."""
    tr, va, u, h, li, lm = batch
    weights, mix = li.double().exp().numpy(), lm.double().exp().numpy()
    q = 4 if lx is None else u.shape[1]
    u, h = np.ascontiguousarray(u[:, :q]), np.ascontiguousarray(h[:, :q])
    penalties = np.full(q, float(ls))
    if q > 4:
        penalties[4:] = lx
    yt = y[tr]
    # Cholesky preconditioning is only a change of basis in the optimiser.
    # In the transformed basis the penalty matrix is I - 0.4*V.T@V.
    C = cholesky(0.4 * (u.T @ u) + np.diag(penalties), lower=True)
    V = solve_triangular(C, u.T, lower=True).T

    def objective(theta):
        a = theta.reshape(q, y.shape[1])
        raw = V @ a
        shift = raw - raw.mean(1, keepdims=True)
        lp, g = dp(yt, shift, weights, mix)
        g -= g.mean(1, keepdims=True)
        val = -lp.sum() + 0.5 * ((a * a).sum() - 0.4 * (raw * raw).sum())
        jac = a - V.T @ (g + 0.4 * raw)
        return val, jac.ravel()

    result = minimize(
        objective,
        np.zeros(q * y.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options=dict(ftol=1e-13, gtol=1e-7, maxiter=1600),
    )
    if not result.success and np.max(np.abs(result.jac)) > 1e-4:
        raise RuntimeError(result.message)
    coef = solve_triangular(C.T, result.x.reshape(q, y.shape[1]))
    shift = h @ coef
    shift -= shift.mean(1, keepdims=True)
    lp, _ = dp(y[va], shift, weights, mix)
    assert np.isfinite(lp).all() and np.max(lp) < 1e-8
    if check:
        ev = torch.tensor(shift)[..., None] * torch.arange(4)
        ref = observed_log_prob(li.double(), lm.double(), ev, torch.tensor(y[va]))
        assert np.max(np.abs(ref.numpy() - lp)) < 1e-9
        # Compare objective before and after the optimiser's coordinate change.
        b = u @ coef
        b -= b.mean(1, keepdims=True)
        score = dp(yt, b, weights, mix)[0].sum()
        assert (
            abs(result.fun + score - 0.5 * (penalties[:, None] * coef**2).sum()) < 1e-7
        )
    return lp


def worker(index):
    tic = time.time()
    row = archive[index]
    assert index == int(row["fold"])
    k, sm, ls = int(row["K"]), float(row["sm"]), float(row["penalty_s"])
    tr, va = outer[index]
    inner = ref.split(tr, y, 100 + index)
    main, inter = zip(
        *(prepare(a, b, k, sm, 31 + 10 * index + f) for f, (a, b) in enumerate(inner))
    )
    b0, b1 = prepare(tr, va, k, sm, 11 + index)
    assert np.array_equal(np.sort(np.concatenate([q[1] for q in main])), b0[0])
    print(name, index, "prepared", time.time() - tic, flush=True)

    def search(batches):
        return ref.tune(c.PENALTY_X, batches, lambda batch, l: fit(batch, ls, l))

    main_l = search(main)
    print(name, index, "main", main_l, time.time() - tic, flush=True)
    interaction_l = search(inter)
    print(name, index, "interaction", interaction_l, time.time() - tic, flush=True)
    q0 = fit(b0, ls, check=True)
    qx = fit(b0, ls, main_l, check=True)
    qi = fit(b1, ls, interaction_l, check=True)
    scores = np.column_stack([q0, qx, qi])
    details = dict(
        cohort=name,
        fold=index,
        n=len(q0),
        main_penalty=main_l,
        interaction_penalty=interaction_l,
        total=q0.mean(),
        main=qx.mean(),
        interaction=qi.mean(),
        increment=(qi - qx).mean(),
    )
    print(details, "seconds", time.time() - tic, flush=True)
    return b0[1], scores, details


def summarize(results):
    idx, sc, rows = zip(*results)
    ids = np.concatenate(idx)
    assert np.array_equal(np.sort(ids), np.flatnonzero(mask))
    q0, qx, qi = np.vstack(sc)[np.argsort(ids)].T
    take = np.random.default_rng(123).integers(len(ids), size=(2000, len(ids)))

    def summary(contrast, a, b):
        diff = a - b
        l, u = np.quantile(diff[take].mean(1), [0.025, 0.975])
        return dict(
            cohort=name,
            n=len(ids),
            contrast=contrast,
            reference=b.mean(),
            model=a.mean(),
            gain=diff.mean(),
            low=l,
            high=u,
        )

    pooled = [
        summary("main-total", qx, q0),
        summary("interaction-main", qi, qx),
        summary("interaction-total", qi, q0),
    ]
    print(pooled, flush=True)
    ref.write(args.out / (name + "_interaction_folds.csv"), rows)
    ref.write(args.out / (name + "_interaction_pooled.csv"), pooled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--selection", type=Path, default=Path("selection.csv")
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cohorts", nargs="+", default=["E-DAIC", "SENTIC"])
    parser.add_argument(
        "--matrix-dir", type=Path, help="Optional pooled matrices, <cohort>.npz"
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    ref.check_dp()
    for name in args.cohorts:
        with args.selection.open() as handle:
            archive = [r for r in csv.DictReader(handle) if r["cohort"] == name]
        if args.matrix_dir:
            y, features, _, _ = c.load_matrix(
                name, args.matrix_dir / (name + ".npz"), False
            )
        else:
            y, features, _, _ = c.load_local(name, False)
        x = features[c.ENCODERS[name]]
        y = y.astype(np.int64)
        s = y.sum(1)
        phi = d.make_total_basis(s, 3 * y.shape[1])
        mask = (s > 0) & (s < 3 * y.shape[1])
        assert (len(y), mask.sum()) == {"E-DAIC": (213, 181), "SENTIC": (4134, 1828)}[
            name
        ]
        outer = ref.split(np.arange(len(y)), y, 42, 5)
        print("prepared inputs", name, flush=True)
        if args.workers == 1:
            summarize(list(map(worker, range(5))))
        else:
            with mp.get_context("fork").Pool(args.workers) as pool:
                summarize(pool.map(worker, range(5)))
