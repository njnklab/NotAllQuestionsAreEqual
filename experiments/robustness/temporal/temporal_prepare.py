"""Prepare nested time-resolved inputs locally. Requires private development
cache; all intermediate files under $SENSE_TIME_CACHE are restricted data.
Use only a new, empty directory on the authorised machine.
"""

import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
):
    os.environ[key] = "1"
os.umask(0o077)
import json
import time
import pathlib
import argparse
import multiprocessing as mp
import numpy as np
import torch
import conditional as c
from sklearn.model_selection import StratifiedKFold
from sense.constants import CACHE_DIR, DEFAULT_ENCODERS

d = c.d
device = torch.device("cpu")
torch.set_num_threads(1)
base = pathlib.Path(os.environ["SENSE_TIME_CACHE"])
P = 32


def prepare(name):
    rows = json.loads((CACHE_DIR / "development.json").read_text())
    recs = [
        r
        for split in ("train", "val")
        for r in rows
        if r["split"] == split and r["corpus"] == name
    ]
    assert len(recs) == len(set(r["subject_id"] for r in recs))
    y0 = np.asarray([r["items"] for r in recs], dtype="int64")
    folds0 = np.full(len(y0), -1)
    for k, (_, va) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=42).split(
            y0, d.severity_strata(y0)
        )
    ):
        folds0[va] = k
    take = []
    tokens = []
    dur = []
    for i, r in enumerate(recs):
        timing = [float(r["metadata"]["duration_seconds"])]
        if name == "E-DAIC":
            intervals, _, source = d.load_edaic_intervals_and_text(
                r.get("source_record_id") or r["subject_id"].split(":")[-1]
            )
            if source != "diarized_participant":
                continue
            timing.append(len(intervals))
        key = r["subject_id"].replace(":", "_")
        with np.load(
            CACHE_DIR / "features" / DEFAULT_ENCODERS[name] / "full" / (key + ".npz"),
            allow_pickle=False,
        ) as f:
            ts = f["timestamps"].astype(float)
            feat = f["features"]
        assert len(ts) == len(feat) and feat.ndim == 3 and feat.shape[-1] == 768
        if name == "E-DAIC":
            seg = np.asarray(intervals)
            keep = (
                (ts[:, None, 0] >= seg[None, :, 0])
                & (ts[:, None, 1] <= seg[None, :, 1])
            ).any(1)
            feat = feat[keep]
        assert len(feat) > 0 and np.isfinite(feat.astype(np.float32)).all()
        take.append(i)
        tokens.append(feat.astype(np.float32).mean(1))
        dur.append(timing)
    y = y0[take]
    folds = folds0[take]
    tim = np.array(dur)
    assert np.isfinite(tim).all() and tim.min() > 0
    print(
        name,
        "N,eligible,windows,timing ranges",
        len(y),
        sum(y.sum(1) > 0),
        np.quantile([len(t) for t in tokens], [0, 0.5, 1]),
        tim.min(0),
        tim.max(0),
        flush=True,
    )
    return y, folds, tokens, tim


def prepare_fold(k):
    path = base / name
    a = np.flatnonzero(folds != k)
    b = np.flatnonzero(folds == k)
    st = d.severity_strata(y[a])
    if np.unique(st, return_counts=True)[1].min() < 4:
        st = (y[a].sum(1) >= np.median(y[a].sum(1))).astype(int)
    splits = list(StratifiedKFold(4, shuffle=True, random_state=100 + k).split(st, st))
    # With the original SENTIC participants, recover training-only choices
    # from the archived, nested speech-free fit. Do not transfer to new data.
    reuse = name == "SENTIC" and args.archived_sentic
    if reuse:
        assert len(y) == 4134 and eligible.sum() == 1828
        K, sm = 8, 0.25
    else:
        K, sm, _ = d.select_prior_cfg_inner_cv(y[a], splits)
    print(name, k, "prior", K, sm, time.time() - tic, flush=True)
    inner_scores = np.zeros(len(c.PENALTY_S))
    priors = []
    for i, (u, v) in enumerate([(a[t], a[r]) for t, r in splits] + [(a, b)]):
        li, lm = d.fit_single_prior(
            y[u], K, sm, device, seed_base=31 + 10 * k + i if i < 4 else 11 + k
        )
        tr = u[eligible[u]]
        va = v[eligible[v]]
        assert len(tr) > 0 and len(va) > 0 and not np.intersect1d(tr, va).size
        if i < 4 and not reuse:
            for h, ls in enumerate(c.PENALTY_S):
                _, ws, _ = d.fit_convex_linear_lbfgs(
                    li, lm, None, phi[tr], Y[tr], None, 1.0, lam_s=ls
                )
                inner_scores[h] += d.predict_linear_lbfgs_lp(
                    li, lm, None, phi[va], Y[va], None, None, ws
                ).sum(dtype=float)
        priors.append((li, lm, tr, va))
    ls = (
        (5.0, 100.0, 100.0, 25.0, 25.0)[k]
        if reuse
        else c.PENALTY_S[np.argmax(inner_scores)]
    )
    print(name, k, "ls", ls, time.time() - tic, flush=True)
    for i, (li, lm, tr, va) in enumerate(priors):
        if name == "SENTIC":
            from temporal_fit import log_loss

            pars = torch.nn.Parameter(torch.zeros(y.shape[1], 4, dtype=torch.float64))
            opt = torch.optim.LBFGS(
                [pars],
                max_iter=80,
                line_search_fn="strong_wolfe",
                tolerance_change=1e-10,
            )
            dat = dict(li=li.double(), lm=lm.double(), y=Y[tr])

            def fit_s():
                opt.zero_grad()
                b = phi[tr].double() @ pars.T
                b = b - b.mean(1, keepdim=True)
                loss = log_loss(dat, b).mean() + 0.5 * ls * pars.square().sum() / len(
                    tr
                )
                loss.backward()
                return loss

            opt.step(fit_s)
            ws = pars.detach().float()
        else:
            _, ws, _ = d.fit_convex_linear_lbfgs(
                li, lm, None, phi[tr], Y[tr], None, 1.0, lam_s=ls
            )
        allrows = np.r_[tr, va]
        shift = (phi[allrows] @ ws.T) @ d.proj_matrix(y.shape[1], device).T
        tt = np.log(tim)
        timing = (tt[allrows] - tt[tr].mean(0)) / tt[tr].std(0)
        # Training tokens alone define the centre and whitening map.
        A = np.vstack([tokens[j] for j in tr]).astype(float)
        mu = A.mean(0)
        A -= mu
        val, V = np.linalg.eigh((A.T @ A) / len(A))
        projection = V[:, -P:] / np.sqrt(val[None, -P:])
        assert val[-P] > 0
        x = np.vstack([tokens[j] for j in allrows])
        z = ((x - mu) @ projection).astype("float32")
        n = np.asarray([len(tokens[j]) for j in allrows])
        assert len(z) == sum(n)
        np.savez(
            path / f"{k}_{i}.npz",
            li=li.numpy(),
            lm=lm.numpy(),
            shift=shift.numpy(),
            z=z,
            timing=timing.astype("float32"),
            n=n,
            y=y[allrows],
            m=len(tr),
            va=va,
            ls=ls,
            K=K,
            sm=sm,
        )
    print(name, k, "ready", time.time() - tic, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["E-DAIC", "SENTIC"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--archived-sentic", action="store_true")
    args = ap.parse_args()
    name = args.name
    tic = time.time()
    (base / name).mkdir(parents=True, mode=0o700, exist_ok=True)
    (base / name).chmod(0o700)
    y, folds, tokens, tim = prepare(name)
    Y = torch.from_numpy(y)
    eligible = (y.sum(1) > 0) & (y.sum(1) < 3 * y.shape[1])
    phi = torch.from_numpy(d.make_total_basis(y.sum(1), 3 * y.shape[1]))
    if args.workers == 1:
        for k in range(5):
            prepare_fold(k)
    else:
        with mp.get_context("fork").Pool(args.workers) as pool:
            pool.map(prepare_fold, range(5))
