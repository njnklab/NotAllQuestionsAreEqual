"""Test detection and item recovery with matched synthetic feature matrices.

Put the public source root and scripts/ on PYTHONPATH. Set OPENBLAS_NUM_THREADS,
MKL_NUM_THREADS and OMP_NUM_THREADS to 1. Use --fast after compiling
polynomial.cpp to use double precision for the likelihood normalisation.
No empirical inputs or GPU are needed.
"""

import argparse
import csv
from multiprocessing import get_context
from contextlib import nullcontext
from pathlib import Path
import time

import numpy as np
import torch
import simulation_power as m

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
TAU = {"strict": 0.0, "weak": 0.16, "strong": 0.34, "signal": 0.24}


def run(job):
    scenario, n, d, r = job
    start = time.monotonic()
    tau = TAU[scenario]
    seed = (
        17000000 + 10 * r + int(n == 1828)
        if scenario == "strict"
        else 100000 + 1000 * n + 50 * int(round(tau * 100)) + r
    )
    rng = np.random.default_rng(seed)
    X, y, drv = m._simulate_conditional_cohort(n, tau, "sparse_k2", rng)
    assert len(y) == n
    if scenario == "strict":
        w = rng.normal(size=64)
        w /= np.linalg.norm(w)
        totals = y.sum(1)[:, None]
        X = (rng.normal(size=(n, 64)) + 2 * ((totals - 6) / 5) * w[None, :]).astype(
            "float32"
        )
    # The two widths share profiles, latent effects and the first 64 columns.
    # Additional columns are independent Gaussian draws.
    if d > 64:
        noise_rng = np.random.default_rng(seed + 31000000)
        padding = noise_rng.normal(size=(n, d - 64)).astype("float32")
        X = np.column_stack([X, padding])
    result = m._fast_5fold_cond_eval(
        X, y, torch.device("cpu"), scenario != "strict", drv
    )
    assert np.isfinite([result["diff"], result["ci95_lo"]]).all()
    return dict(
        scenario=scenario,
        tau=tau,
        n=n,
        d=d,
        rep=r,
        seed=seed,
        gain=result["diff"],
        lower=result["ci95_lo"],
        detect=int(result["detected"]),
        recover=int(result["top2_f1"] == 1) if scenario != "strict" else "",
        seconds=round(time.monotonic() - start, 2),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=list(TAU),
        default=["signal", "strict", "weak", "strong"],
    )
    parser.add_argument(
        "--runs", type=int, default=100, choices=range(1, 101), metavar="1..100"
    )
    parser.add_argument(
        "--dims", type=int, nargs="+", choices=[64, 768], default=[64, 768]
    )
    parser.add_argument(
        "--samples", type=int, nargs="+", choices=[181, 1828], default=[181, 1828]
    )
    parser.add_argument("--out", type=Path, default=Path("sensitivity_runs.csv"))
    args = parser.parse_args()
    if args.fast:
        import polynomial

        print(
            "Verified score and gradient, maximum absolute errors", polynomial.verify()
        )
        polynomial.enable()
    todo = [
        (scenario, n, d, r)
        for scenario in args.cases
        for r in range(args.runs)
        for n in args.samples
        for d in args.dims
    ]
    if args.out.exists():
        with args.out.open() as f:
            done = {
                (z["scenario"], int(z["n"]), int(z["d"]), int(z["rep"]))
                for z in csv.DictReader(f)
            }
        todo = [x for x in todo if x not in done]
    t = time.monotonic()
    with (
        (
            nullcontext()
            if args.workers == 1
            else get_context("fork").Pool(args.workers)
        ) as pool,
        args.out.open("a") as f,
    ):
        for i, z in enumerate(
            map(run, todo) if pool is None else pool.imap_unordered(run, todo)
        ):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(z))
                if f.tell() == 0:
                    writer.writeheader()
            writer.writerow(z)
            f.flush()
            if i % 10 == 0:
                print(i + 1, len(todo), time.monotonic() - t, z, flush=True)
    print("done", time.monotonic() - t)


if __name__ == "__main__":
    main()
