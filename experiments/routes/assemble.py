"""Assemble complete paired-model columns, verify all five folds and bootstrap by person."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROUTES = ("total_only", "direct")
NAMES = {
    "ridge": "Ridge",
    "yu_2025": "Emotionally Rich",
    "star": "StaRPENet",
    "gomez": "HuBERT-ER–GRU",
    "amast": "AMAST",
    "gabor": "Gaborformer",
    "cfrafn": "CFRAFN",
    "pdream": "p-DREAM",
    "abafnet_full": "ABAFnet",
    "dalf": "DALF",
}


def main(work, out, models):
    from score_routes import bootstrap_deltas

    out.mkdir(parents=True, exist_ok=True)
    records = []
    for ci, (key, cohort, items) in enumerate(
        [("edaic", "E-DAIC", 8), ("sentic", "SENTIC", 9)]
    ):
        with np.load(work / "inputs" / f"{key}.npz") as f:
            fold = f["fold"].copy()
            n = len(fold)
            assert f["y"].shape == (n, items) and set(fold) == set(range(5))
        errors = np.empty((n, len(models), 2))
        for m, name in enumerate(models):
            with np.load(work / "results" / f"{key}_{name}_errors.npz") as f:
                for r, route in enumerate(ROUTES):
                    assert f[route].shape == (n,)
                    errors[:, m, r] = f[route]
        assert np.isfinite(errors).all() and np.all((errors >= 0) & (errors <= 9))
        pooled = np.sqrt(errors.mean(0))
        ds = pooled[:, 1] - pooled[:, 0]
        boots = bootstrap_deltas(errors, np.random.default_rng(20261210 + ci), 10000)
        lo, hi = np.quantile(boots, [0.025, 0.975], axis=0)
        sem = boots.std(axis=0, ddof=1)
        z = np.divide(boots - ds, sem, where=sem > 0, out=np.zeros_like(boots))
        k = np.quantile(np.max(np.abs(z), axis=1), 0.95)
        for i, m in enumerate(models):
            personal = np.sqrt(errors[:, i])
            delta = personal[:, 1] - personal[:, 0]
            fold_rmse = np.stack(
                [np.sqrt(errors[fold == f, i].mean(axis=0)) for f in range(5)]
            )
            records.append(
                dict(
                    cohort=cohort,
                    model=NAMES[m],
                    n=n,
                    items=items,
                    rmse_total_only=pooled[i, 0],
                    rmse_direct=pooled[i, 1],
                    delta_rmse=ds[i],
                    ci_low=lo[i],
                    ci_high=hi[i],
                    within_cohort_simultaneous_low=ds[i] - k * sem[i],
                    within_cohort_simultaneous_high=ds[i] + k * sem[i],
                    fraction_direct_lower=(delta < 0).mean(),
                    folds_via_lower=int((fold_rmse[:, 0] < fold_rmse[:, 1]).sum()),
                )
            )
    df = pd.DataFrame.from_records(records)
    df.to_csv(out / "model_summary.csv", index=False, float_format="%.12g")
    print(df.round(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("models", nargs="+", choices=list(NAMES))
    args = p.parse_args()
    main(args.work, args.out, args.models)
