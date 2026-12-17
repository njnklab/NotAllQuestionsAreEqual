"""Nested, speech-derived scalar control and optional abstention from using speech.

Run with PYTHONPATH pointing to the repository root and scripts/, and SENSE_ROOT to
the private participant workspace. Generate selection.csv with scalar_selection.py
using the same development-row order before running this script.
This program outputs only aggregates. Run on CPU with NumPy, SciPy, scikit-learn,
Numba, PyTorch and the public repository dependencies installed.
"""

from __future__ import annotations

import os

for variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import csv
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
from numba import njit
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import conditional as c
from sense.models.exact_sum_dp import observed_log_prob

d = c.d
device = torch.device("cpu")
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
PENALTY_M = (*c.PENALTY_S, 2000.0, 10000.0, 50000.0)
PENALTY_X = c.PENALTY_X
BASE = Path(__file__).resolve().parent
LABELS = ("total", "scalar", "full", "original", "optional")


@njit
def dp(y, shift, items, mix):
    """Fixed-sum log probabilities and gradient w.r.t. each item shift.

    Forward polynomial evaluation stops at the observed sum. Reverse accumulation
    computes its derivative in one backward pass. Component weights enter once.
    Inputs use double precision. Values are compared with log-domain inference.
    """
    n, j = y.shape
    tmax = 3 * j
    fwd = np.empty((j + 1, tmax + 1))
    rev = np.empty((j + 1, tmax + 1))
    ev = np.empty((j, 4))
    weights = np.empty((j, 4))
    lp = np.empty(n)
    grad = np.zeros((n, j))
    for i in range(n):
        t = 0
        for l in range(j):
            t += y[i, l]
            v = shift[i, l]
            for a in range(4):
                ev[l, a] = math.exp(a * v - max(0.0, 3 * v))
        num, den = 0.0, 0.0
        for k in range(len(mix)):
            pn = mix[k]
            for l in range(j):
                for a in range(4):
                    weights[l, a] = items[k, l, a] * ev[l, a]
                pn *= weights[l, y[i, l]]
            num += pn
            for s in range(t + 1):
                fwd[0, s] = 0.0
                rev[j, s] = 0.0
            fwd[0, 0] = mix[k]
            rev[j, t] = 1.0
            for l in range(j):
                for s in range(t + 1):
                    acc = 0.0
                    for a in range(min(s, 3) + 1):
                        acc += weights[l, a] * fwd[l, s - a]
                    fwd[l + 1, s] = acc
            den += fwd[j, t]
            for l in range(j - 1, -1, -1):
                for s in range(t + 1):
                    acc, diff = 0.0, 0.0
                    for a in range(min(t - s, 3) + 1):
                        v = weights[l, a] * rev[l + 1, s + a]
                        acc += v
                        diff += a * v
                    rev[l, s] = acc
                    grad[i, l] -= fwd[l, s] * diff
        if not (num > 0.0 and den > 0.0):
            raise ValueError("Nonpositive probability mass")
        lp[i] = math.log(num) - math.log(den)
        for l in range(j):
            grad[i, l] = y[i, l] + grad[i, l] / den
    return lp, grad


def check_dp():
    rng = np.random.default_rng(12)
    for j in (8, 9):
        li = torch.tensor(np.log(rng.dirichlet(np.ones(4), (8, j))))
        lm = torch.tensor(np.log(rng.dirichlet(np.ones(8))))
        obs = np.stack(
            [
                rng.permutation(np.clip(s - np.arange(j) * 3, 0, 3))
                for s in range(3 * j + 1)
            ]
        )
        h = torch.tensor(rng.normal(0.0, 1.3, obs.shape), requires_grad=True)
        ref = observed_log_prob(
            li, lm, h[..., None] * torch.arange(4), torch.tensor(obs)
        )
        ref.sum().backward()
        lp, grad = dp(obs, h.detach().numpy(), li.exp().numpy(), lm.exp().numpy())
        err = np.max(np.abs(ref.detach().numpy() - lp))
        gerr = np.max(np.abs(h.grad.numpy() - grad))
        print("DP validation", j, "max LP error", err, "max gradient error", gerr)
        assert max(err, gerr) < 1e-10


def split(ids, y, seed, n=4):
    strata = d.severity_strata(y[ids])
    if np.unique(strata, return_counts=True)[1].min() < n:
        totals = y[ids].sum(1)
        strata = (totals >= np.median(totals)).astype(int)
    sk = StratifiedKFold(n_splits=n, shuffle=True, random_state=seed)
    return [(ids[a], ids[b]) for a, b in sk.split(ids, strata)]


def ridge(tr, va):
    assert not np.intersect1d(tr, va).size
    scaler = StandardScaler().fit(x[tr])
    model = Ridge(alpha=float(len(tr)), solver="cholesky")
    model.fit(scaler.transform(x[tr]), y[tr].sum(1))
    return model.predict(scaler.transform(x[va]))


def prepare(tr, va, k, smooth, seed, oof_splits):
    """Ridge uses the full training score range. Profile tilts exclude boundaries."""
    assert not np.intersect1d(tr, va).size
    li, lm = d.fit_single_prior(y[tr], k, smooth, device, seed_base=seed)
    m = np.full(len(y), np.nan)
    for a, b in oof_splits:
        assert np.array_equal(np.sort(np.r_[a, b]), tr)
        assert np.isnan(m[b]).all()
        m[b] = ridge(a, b)
    assert np.isfinite(m[tr]).all() and np.isnan(m[va]).all()
    m[va] = ridge(tr, va)
    tr, va = tr[mask[tr]], va[mask[va]]
    m = (m - m[tr].mean()) / max(m[tr].std(), 1e-5)
    z, v = d.standardize_and_project(x[tr], x[va])
    u = np.column_stack((phi[tr], m[tr], z))
    h = np.column_stack((phi[va], m[va], v))
    return (tr, va, u, h, li, lm)


def fit(batch, ls, lm_scalar=None, lx=None, check=False):
    """Penalised conditional likelihood, identical sum support for all models."""
    tr, va, u, h, li, lm = batch
    weights, mix = li.double().exp().numpy(), lm.double().exp().numpy()
    q = 4 if lm_scalar is None else 5 if lx is None else u.shape[1]
    u, h = np.ascontiguousarray(u[:, :q]), np.ascontiguousarray(h[:, :q])
    penalties = np.full(q, float(ls))
    if q >= 5:
        penalties[4] = lm_scalar
    if q > 5:
        penalties[5:] = lx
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
        options=dict(ftol=1e-13, gtol=1e-7, maxiter=300),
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


def tune(grid, batches, score):
    scores = [np.concatenate([score(b, lam) for b in batches]).mean() for lam in grid]
    assert np.isfinite(scores).all()
    return grid[np.argmax(scores)]


def original_fit(batch, ls, lx):
    """Reconstruct the original, single-precision fits from archived penalties."""
    tr, va, u, h, li, lm = batch
    p = d.proj_matrix(y.shape[1], device)
    outputs = []
    for with_speech in (False, True):
        q = p if with_speech else None
        z = torch.tensor(u[:, 5:], dtype=torch.float32) if with_speech else None
        v = torch.tensor(h[:, 5:], dtype=torch.float32) if with_speech else None
        wx, ws, _ = d.fit_convex_linear_lbfgs(
            li,
            lm,
            z,
            torch.tensor(phi[tr]),
            torch.tensor(y[tr]),
            q,
            lx if with_speech else 1.0,
            lam_s=ls,
        )
        outputs.append(
            d.predict_linear_lbfgs_lp(
                li, lm, v, torch.tensor(phi[va]), torch.tensor(y[va]), q, wx, ws
            )
        )
    return np.asarray(outputs, dtype=float)


def fold_worker(index):
    t = time.time()
    r = archive[index]
    assert int(r["fold"]) == index
    k, sm = int(r["K"]), float(r["sm"])
    ls, lx_original = float(r["penalty_s"]), float(r["penalty_x"])
    tr, va = outer[index]
    inner = split(tr, y, 100 + index)
    batches = [
        prepare(a, b, k, sm, 31 + 10 * index + f, split(a, y, 1000 + 10 * index + f))
        for f, (a, b) in enumerate(inner)
    ]
    batch = prepare(tr, va, k, sm, 11 + index, inner)
    print(name, index, "prepared", time.time() - t, flush=True)
    l_m = tune(PENALTY_M, batches, lambda b, l: fit(b, ls, l))
    l_x = tune(PENALTY_X, batches, lambda b, l: fit(b, ls, l_m, l))
    print(name, index, "tuned", l_m, l_x, time.time() - t, flush=True)
    q0 = fit(batch, ls, check=True)
    q_m = fit(batch, ls, l_m, check=True)
    q_x = fit(batch, ls, l_m, l_x, check=True)
    # Compare the archived winner among all finite penalties with the exact
    # questionnaire-only alternative. Ties favour the simpler model.
    off = float(r["inner_reference"]) >= float(r["inner_original"])
    idx = batch[1]
    if original is None:
        lp0, lp1 = original_fit(batch, ls, lx_original)
    else:
        lp0, lp1 = original[:, idx]
        assert np.max(np.abs(lp0 - q0)) < 0.01
    scores = np.column_stack((q0, q_m, q_x, lp1, lp0 if off else lp1))
    row = dict(
        cohort=name,
        fold=index,
        n=len(idx),
        scalar_penalty=l_m,
        vector_penalty=l_x,
        off=int(off),
        reference_replay_diff=(q0 - lp0).mean(),
        optional_gain=(np.zeros_like(lp0) if off else lp1 - lp0).mean(),
    )
    row.update(zip(LABELS, scores.mean(0)))
    print(row, "seconds", time.time() - t, flush=True)
    return idx, scores, lp0, row


def write(file, rows):
    with file.open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def summarize(results):
    idx, sc, base, rows = zip(*results)
    ids = np.concatenate(idx)
    assert np.array_equal(np.sort(ids), np.flatnonzero(mask))
    order = np.argsort(ids)
    q0, qm, qx, orig, opt = np.vstack(sc)[order].T
    lp0 = np.concatenate(base)[order]
    assert np.isfinite(np.vstack(sc)).all()
    gen = np.random.default_rng(123)
    take = gen.integers(len(ids), size=(2000, len(ids)))

    def summary(label, a, b):
        diff = a.astype(float) - b
        l, u = np.quantile(diff[take].mean(1), [0.025, 0.975])
        return dict(
            cohort=name,
            n=len(ids),
            contrast=label,
            reference=b.mean(),
            model=a.mean(),
            gain=diff.mean(),
            low=l,
            high=u,
            off_folds=sum(r["off"] for r in rows),
        )

    pooled = [
        summary("scalar-total", qm, q0),
        summary("full-scalar", qx, qm),
        summary("full-total", qx, q0),
        summary("original-total", orig, lp0),
        summary("optional-total", opt, lp0),
    ]
    print(pooled, flush=True)
    write(args.out / (name + "_scalar_folds.csv"), rows)
    write(args.out / (name + "_scalar_pooled.csv"), pooled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, default=Path("selection.csv"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cohorts", nargs="+", default=["SENTIC", "E-DAIC"])
    parser.add_argument(
        "--matrix-dir", type=Path, help="Optional pooled matrices, <cohort>.npz"
    )
    parser.add_argument(
        "--replay", type=Path, help="Private folder of archived outer predictions"
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    check_dp()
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
        outer = split(np.arange(len(y)), y, 42, 5)
        original = None
        if args.replay:
            with np.load(args.replay / (name + "_private_oof.npz")) as a:
                assert np.array_equal(y, a["items"])
                assert all(
                    (a["outer_fold"][v] == k).all() for k, (_, v) in enumerate(outer)
                )
                original = a["joint"].astype(float)
        print("prepared inputs", name, flush=True)
        if args.workers == 1:
            summarize(list(map(fold_worker, range(5))))
        else:
            with mp.get_context("fork").Pool(args.workers) as pool:
                summarize(pool.map(fold_worker, range(5)))
