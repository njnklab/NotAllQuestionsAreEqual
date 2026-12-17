"""Regenerate scalar_primary.csv from the study matrices or private cache.

Only calibration settings and pooled, inner-fold log scores are saved. This
mirrors conditional.tune, retaining the winning score with and without speech.
Use the same feature processing and participant order as the original work.
"""

import argparse
import csv
from pathlib import Path
import numpy as np
import torch

import conditional as c
from conditional import PENALTY_S, PENALTY_X, d


def tune(x, y, phi, fd, projection, device):
    """Select calibration first, then select the speech penalty on the same inner folds."""
    train = fd["tr_idx"]
    n = len(fd["nz_tr_local"])
    scores = np.zeros((len(PENALTY_S), n))
    xscores = np.zeros((len(PENALTY_X), n))
    batch = projection[None].expand(len(PENALTY_X), -1, -1)
    grid = torch.tensor(PENALTY_X, dtype=torch.float32, device=device)
    cache = []
    for inner in fd["in_folds"]:
        tr = train[inner["itr_nz"]]
        va = train[inner["iva_nz"]]
        if not tr.size or not va.size:
            raise ValueError("Insufficient nonboundary observations in an inner fold")
        pos = inner["iva_nz_pos"]
        li, lm = inner["li"], inner["lm"]
        z, v = d.standardize_and_project(x[tr], x[va])
        z, v, p, r, t, u = (
            torch.as_tensor(a, device=device)
            for a in (z, v, phi[tr], phi[va], y[tr], y[va])
        )
        cache.append((pos, li, lm, z, v, p, r, t, u))
        for idx, ls in enumerate(PENALTY_S):
            _, ws, _ = d.fit_convex_linear_lbfgs(
                li, lm, None, p, t, None, 1.0, lam_s=ls
            )
            scores[idx, pos] = d.predict_linear_lbfgs_lp(
                li, lm, None, r, u, None, None, ws
            )
    ls = PENALTY_S[np.argmax(scores.mean(1))]
    for pos, li, lm, z, v, p, r, t, u in cache:
        wx, ws = d.fit_batched_linear_tilt(
            li, lm, z, p, t, batch, grid, lam_s=ls, steps=100
        )
        xscores[:, pos] = d.predict_batched_linear_tilt_lp(
            li, lm, v, r, u, batch, wx, ws
        )
    sx = xscores.mean(1)
    return ls, PENALTY_X[np.argmax(sx)], scores.mean(1).max(), sx.max()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--matrix-dir", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--cohorts", nargs="+", default=["E-DAIC", "SENTIC"])
    a = parser.parse_args()
    device = torch.device(a.device)
    torch.set_num_threads(1)
    with a.out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "cohort",
                "fold",
                "K",
                "sm",
                "penalty_s",
                "penalty_x",
                "inner_reference",
                "inner_original",
            ]
        )
        for name in a.cohorts:
            if a.matrix_dir:
                y, features, sex, _ = c.load_matrix(
                    name, a.matrix_dir / (name + ".npz"), False
                )
            else:
                y, features, sex, _ = c.load_local(name, False)
            y = y.astype(np.int64)
            x = features[c.ENCODERS[name]]
            cv = d.build_cohort_cv_cache(y, sex, device)
            projection = d.proj_matrix(y.shape[1], device)
            for f in cv["folds"]:
                params = tune(x, y, cv["phi_dev"], f, projection, device)
                writer.writerow([name, f["fold"], f["K"], f["sm"], *params])
                handle.flush()
                print(
                    name,
                    f["fold"],
                    "speech omitted",
                    params[-2] >= params[-1],
                    flush=True,
                )
