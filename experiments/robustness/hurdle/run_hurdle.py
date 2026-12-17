"""Two-part calibration at zero and on positive totals.

Run in a new output directory. Supply pooled matrices, a private cache,
or existing aligned outer predictions. Only aggregate results are saved.
"""

import argparse
import os
import csv
from pathlib import Path

for k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.umask(0o077)
import torch
import numpy as np

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
import conditional as c
import decompose as d
import hurdle

assert d.CPU.type == "cpu"


def write(filename, rows):
    with Path(filename).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def replay(name):
    print("Loading", name, flush=True)
    if args.oof:
        path = args.oof / (name + ".npz")
        with np.load(path, allow_pickle=False) as v:
            X, y, fold, q = [v[k].copy() for k in ["X", "items", "outer_fold", "joint"]]
    else:
        if args.matrix_dir:
            y, features, sex, _ = c.load_matrix(
                name, args.matrix_dir / (name + ".npz"), False
            )
        else:
            y, features, sex, _ = c.load_local(name, False)
        X = features[c.ENCODERS[name]]
        cv = c.d.build_cohort_cv_cache(y, sex, d.CPU)
        _, fold, q, _ = c.fit_profiles(X, y, cv, d.CPU)
    assert q.shape == (2, len(y)) and X.shape[0] == len(y)
    assert np.isfinite(X).all() and np.isfinite(q).all()
    print("Replaying", name, X.shape, flush=True)
    n, j = y.shape
    total = y.sum(1)
    assert total.max() < j * 3 and np.max(abs(q[:, total == 0])) < 1e-4
    q[:, total == 0] = 0
    pa, pb, hp = d.total_probs(X, y, fold)
    rows = d.zero_split(name, total, pa, pb)
    if args.check:
        with args.check.open() as f:
            expected = {
                r["sample"]: r for r in csv.DictReader(f) if r["cohort"] == name
            }
        err = max(
            abs(float(v) - float(expected[r["sample"]][k]))
            for r in rows
            for k, v in r.items()
            if k not in ("cohort", "sample")
        )
        assert err < 1e-8, (name, err)
        print("Original calibration reproduced", name, err, flush=True)
    return X, y, fold, pa, pb, q, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    inputs = ap.add_mutually_exclusive_group()
    inputs.add_argument(
        "--oof", type=Path, help="Folder with private <cohort>.npz replays"
    )
    inputs.add_argument(
        "--matrix-dir", type=Path, help="Folder with pooled <cohort>.npz matrices"
    )
    ap.add_argument(
        "--check", type=Path, help="Optional reference CSV for original calibration"
    )
    args = ap.parse_args()
    sets = {k: replay(k) for k in ["SENTIC", "E-DAIC"]}
    write("original_calibration.csv", sum([v[-1] for v in sets.values()], []))
    outs = []
    health = []
    checks = []
    for name, (X, y, fold, pa, pb, q, _) in sets.items():
        h, c = hurdle.fit_head(X, y, fold, pa, d)
        health.extend([dict(cohort=name, **r) for r in c])
        total = y.sum(1)
        obs = np.arange(len(y)), total
        values = d.zero_split(name, total, pa, h)
        outs += values
        for r in values:
            print(r, flush=True)
        v = np.log(h[obs]) - np.log(pa[obs])
        assert abs(v.mean() - values[0]["delta_total"]) < 1e-10
        vals = np.column_stack(
            [q[1] - q[0], v + (q[1] - q[0]), v - (np.log(pb[obs]) - np.log(pa[obs]))]
        )
        checks.append(
            d.bootstrap(
                name, "full", ["profile", "joint", "total_change_vs_original"], vals
            )[0]
        )
        print(checks[-1], flush=True)
        write("hurdle.csv", outs)
        write("penalties.csv", health)
        write("joint.csv", checks)
