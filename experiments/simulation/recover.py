"""Rank item scores in the simulated sparse setting using the original trial seeds."""

import argparse
import csv
import importlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
M = importlib.import_module("simulation_power")


def worker(job):
    n, t, r = job
    seed = 100000 + 1000 * n + 50 * int(round(t * 100)) + r
    x, y, ids = M._simulate_conditional_cohort(
        n, t, "sparse_k2", np.random.default_rng(seed)
    )
    assert y.shape == (n, 8) and list(ids) == [0, 5]
    device = torch.device("cpu")
    pr = M.fit_control_prior(y, components=2, smoothing=0.5, seed=99, epochs=50)
    P = M.profile_fit.proj_matrix(8, device)
    z, _ = M.profile_fit.standardize_and_project(x, x[:2], pca_dim=None)
    phi = M.profile_fit.make_total_basis(y.sum(1), 24)
    W, _, _ = M.profile_fit.fit_convex_linear_lbfgs(
        pr.log_items.float(),
        pr.log_mixture.float(),
        M._to_f32(z, device),
        M._to_f32(phi, device),
        M._to_long(y, device),
        P,
        100.0,
        5.0,
        max_iter=40,
    )
    a = np.linalg.norm((P @ W).detach().numpy(), axis=1)
    ii = np.argsort(a)[::-1]
    hits = int(np.isin(ii[:2], ids).sum())
    return dict(
        n=n,
        tau=t,
        replicate=r + 1,
        seed=seed,
        first=int(ii[0]) + 1,
        second=int(ii[1]) + 1,
        hits=hits,
        margin=float(a[ii[1]] - a[ii[2]]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = Path("outputs/results")
    raw = json.loads((root / "exp6_power_mde.json").read_text())
    jobs = [
        (n, t, r)
        for r in range(raw["n_reps"])
        for n in raw["sample_sizes"]
        for t in raw["regimes"]["sparse_k2"]["taus"][1:]
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(worker, jobs, chunksize=2))
    with (root / "item_recovery_trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
