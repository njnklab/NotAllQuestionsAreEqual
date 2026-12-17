"""Fit matched time-pooling contrasts from restricted temporal_prepare.py arrays.
Exports only descriptive aggregate tables. No participants or sequences exported.
"""

import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
):
    os.environ[key] = "1"
import numpy as np
from pathlib import Path
import argparse
import csv
import time
import multiprocessing as mp
import torch
from torch.nn.functional import pad
import profile_fit as d

torch.set_num_threads(1)
base = Path(os.environ["SENSE_TIME_CACHE"])
L2 = (0.05, 0.5, 5.0, 50.0)


def read(name, k, i):
    with np.load(base / name / f"{k}_{i}.npz") as a:
        z, n, y, m, li, lm, b, t, va = (
            a[u] for u in "z n y m li lm shift timing va".split()
        )
    li, lm = torch.from_numpy(li).double(), torch.from_numpy(lm).double()
    z = torch.from_numpy(z)
    index = np.repeat(np.arange(len(n)), n)

    def data(rows):
        loc = np.isin(index, rows)
        who = index[loc] - rows[0]
        return dict(
            z=z[loc],
            who=torch.from_numpy(who),
            n=torch.from_numpy(n[rows]),
            y=torch.from_numpy(y[rows]),
            li=li,
            lm=lm,
            b=torch.from_numpy(b[rows]).double(),
            time=torch.from_numpy(t[rows]),
        )

    return data(np.arange(int(m))), data(np.arange(int(m), len(n))), va


def score(data, b):
    return d.observed_log_prob(
        data["li"], data["lm"], b[:, :, None] * torch.arange(4), data["y"]
    )


def log_loss(data, b):
    # Forward probability convolution in FP64. Constants independent of b
    # can be dropped during fitting. Verify against log-space scoring below.
    y = data["y"]
    li, lm = data["li"], data["lm"]
    w = torch.exp(li[None] + b[:, None, :, None] * torch.arange(4))
    p = w[:, :, 0]
    for h in range(1, y.shape[1]):
        p = sum(pad(p * w[:, :, h, c : c + 1], (c, 3 - c)) for c in range(4))
    normal = (
        p.gather(2, y.sum(1)[:, None, None].expand(-1, len(lm), 1)).squeeze(2)
        @ lm.exp()
    )
    return normal.log() - (b * y).sum(1)


def train_loss(data, b):
    if b.shape[-1] == 9 and os.environ.get("SENSE_TIME_FAST") == "1":
        from temporal_kernel import fast_loss

        try:
            return fast_loss(data, b)
        except OverflowError:
            pass
    return log_loss(data, b)


def model(data, mode, W, Q):
    z, who, n, b = data["z"], data["who"], data["n"], data["b"]
    js = None
    if mode.startswith("duration"):
        x = data["time"]
        if mode == "duration":
            x = x[:, :1]
        h = x @ W
    else:
        v = z @ W
        if mode == "mean":
            wt = 1 / n[who, None].float()
        else:
            a = 3 * torch.tanh((z @ Q) / 3)
            weights = a.exp()
            norm = torch.zeros((len(n), weights.size(1))).index_add_(0, who, weights)
            wt = weights / norm[who]
            js = (wt * torch.log(wt * n[who, None])).sum().item() / len(n) / wt.size(1)
        h = torch.zeros((len(n), v.size(1))).index_add_(0, who, v * wt)
    return b + (h - h.mean(1, keepdim=True)).double(), js


def fit(tr, te, mode, lam):
    dim = {"duration": 1, "duration_count": 2}.get(mode, tr["z"].size(1))
    j = tr["y"].size(1)
    W = torch.nn.Parameter(torch.zeros(dim, j))
    pars = [W]
    Q = None
    if mode in ("shared", "item"):
        Q = torch.nn.Parameter(torch.zeros(dim, 1 if mode == "shared" else j))
        pars.append(Q)
    opt = torch.optim.LBFGS(
        pars, max_iter=40, lr=1.0, line_search_fn="strong_wolfe", tolerance_change=1e-9
    )

    def get_params():
        if not args.rescale:
            return W, Q
        return W / np.sqrt(lam), None if Q is None else Q * np.sqrt(Q.size(1) / 0.005)

    def closure():
        opt.zero_grad()
        w, q = get_params()
        b, _ = model(tr, mode, w, q)
        loss = train_loss(tr, b).mean() + 0.5 * lam * w.square().sum()
        if Q is not None:
            loss = loss + 0.5 * 0.005 * q.square().sum() / q.size(1)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        b, focus = model(te, mode, *get_params())
        lp = score(te, b)
        assert torch.allclose(train_loss(te, b), log_loss(te, b), atol=1e-10, rtol=1e-9)
        delta = lp - score(te, te["b"])
        assert torch.isfinite(lp).all()
        assert torch.allclose(
            delta, log_loss(te, te["b"]) - log_loss(te, b), rtol=1e-7, atol=1e-9
        )
        return lp.numpy(), focus


def run(k):
    tic = time.time()
    scores = np.zeros((len(modes), len(L2)))
    for i in range(4):
        tr, te, _ = read(name, k, i)
        for r, mode in enumerate(modes):
            for l, lam in enumerate(L2):
                scores[r, l] += fit(tr, te, mode, lam)[0].sum()
        print(name, k, i, "complete", round(time.time() - tic, 1), flush=True)
    tr, te, va = read(name, k, 4)
    vals = [score(te, te["b"]).numpy()]
    params = []
    for r, mode in enumerate(modes):
        lam = L2[scores[r].argmax()]
        lp, focus = fit(tr, te, mode, lam)
        vals.append(lp)
        params.append(
            dict(
                cohort=name,
                fold=k,
                mode=mode,
                lambda_x=lam,
                n=len(va),
                gain=float(np.mean(lp - vals[0])),
                attention_kl=focus,
            )
        )
    print(name, k, "done", time.time() - tic, flush=True)
    return np.stack(vals), params, va


def save(path, rows):
    with open(path, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["E-DAIC", "SENTIC"])
    ap.add_argument("--workers", default=4, type=int)
    ap.add_argument("--rescale", action="store_true")
    args = ap.parse_args()
    name = args.name
    modes = ["mean", "shared", "item", "duration"] + (
        ["duration_count"] if name == "E-DAIC" else []
    )
    if args.workers == 1:
        results = list(map(run, range(5)))
    else:
        with mp.get_context("fork").Pool(args.workers) as pool:
            results = pool.map(run, range(5))
    lps = np.concatenate([r[0] for r in results], 1)
    ids = np.concatenate([r[2] for r in results])
    assert len(ids) == len(set(ids)) == lps.shape[1]
    names = ["total"] + modes
    table = []
    for m, ref in [(i, 0) for i in range(1, len(names))] + [(2, 1), (3, 1), (3, 2)]:
        info = d.paired_bootstrap(
            lps[m], lps[ref], np.ones(len(ids), bool), 2000, seed=1712
        )
        row = dict(
            cohort=name,
            method=names[m],
            ref=names[ref],
            n=info["n_star"],
            log_ref=lps[ref].mean(),
            log_model=lps[m].mean(),
            gain=info["diff"],
            lower=info["ci95_lo"],
            upper=info["ci95_hi"],
        )
        print(row, flush=True)
        table.append(row)
    if args.rescale:
        name = "rescaled_" + name
    save(name + "_temporal.csv", table)
    save(name + "_temporal_folds.csv", [p for r in results for p in r[1]])
