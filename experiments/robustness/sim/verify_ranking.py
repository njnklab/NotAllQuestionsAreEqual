"""Recompute the 768-feature, large-sample item ranking without the accelerator."""

from collections import Counter
import csv
from multiprocessing import get_context
from contextlib import nullcontext
from pathlib import Path
import argparse
import numpy as np
import torch
import simulation_power as sim

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def refit(row):
    n, tau, seed = int(row["n"]), float(row["tau"]), int(row["seed"])
    X, y, drivers = sim._simulate_conditional_cohort(
        n, tau, "sparse_k2", np.random.default_rng(seed)
    )
    extra = (
        np.random.default_rng(seed + 31000000).normal(size=(n, 704)).astype("float32")
    )
    X = np.column_stack([X, extra])
    assert X.shape == (1828, 768) and list(drivers) == [0, 5]
    p = sim.fit_control_prior(y, components=2, smoothing=0.5, seed=99, epochs=50)
    f = sim.profile_fit
    device = torch.device("cpu")
    phi = f.make_total_basis(y.sum(1), 24)
    P = f.proj_matrix(8, device)
    Z, _ = f.standardize_and_project(X, X[:2], pca_dim=None)
    W, _, _ = f.fit_convex_linear_lbfgs(
        p.log_items.float(),
        p.log_mixture.float(),
        sim._to_f32(Z, device),
        sim._to_f32(phi, device),
        sim._to_long(y, device),
        P,
        100.0,
        5.0,
        max_iter=40,
    )
    norms = np.linalg.norm((P @ W).detach().numpy(), axis=1)
    order = np.argsort(-norms)
    assert np.isfinite(norms).all()
    k = int(np.isin(order[:2], drivers).sum())
    return dict(
        tau=tau,
        seed=seed,
        first=1 + int(order[0]),
        second=1 + int(order[1]),
        rank1=1 + int(np.where(order == 0)[0][0]),
        rank6=1 + int(np.where(order == 5)[0][0]),
        hits=k,
        agree=int(k == 2) == int(row["recover"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    with Path("sensitivity_runs.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["n"] == "1828" and r["d"] == "768" and r["recover"] != ""
        ]
    assert len(rows) == 300
    with (
        nullcontext() if a.workers == 1 else get_context("fork").Pool(a.workers)
    ) as pool:
        with Path("rank_checks.csv").open("w", newline="") as f:
            out = []
            for rec in (
                map(refit, rows) if pool is None else pool.imap_unordered(refit, rows)
            ):
                if not out:
                    writer = csv.DictWriter(f, fieldnames=list(rec))
                    writer.writeheader()
                writer.writerow(rec)
                f.flush()
                out.append(rec)
                if len(out) % 25 == 0:
                    print(len(out), sum(not z["agree"] for z in out), flush=True)
    for tau in [0.16, 0.24, 0.34]:
        sub = [z for z in out if z["tau"] == tau]
        print(
            tau,
            Counter(z["hits"] for z in sub),
            Counter(z["first"] for z in sub),
            Counter(z["second"] for z in sub),
        )
    assert all(z["agree"] for z in out)


if __name__ == "__main__":
    main()
