"""Reproduce the total-score decomposition over splits and a single-link subset."""

import csv, sys
from pathlib import Path
import numpy as np, torch
from sklearn.model_selection import StratifiedKFold
import conditional as c, decompose as d

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hurdle"))
import hurdle
from selection import single_row_mask

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def fit(x, y, seed, cohort, keep):
    # Keep the inner folds and calibrator unchanged; change only the outer partition.
    fold = np.full(len(y), -1)
    for f, (tr, va) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=seed).split(
            np.zeros(len(y)), d.d.severity_strata(y)
        )
    ):
        fold[va] = f
    assert np.all(fold >= 0)
    pa, pb, _ = d.total_probs(x, y, fold, outer_seed=seed)
    h, _ = hurdle.fit_head(x, y, fold, pa, d)
    for label, pr in [("original", pb), ("separate", h)]:
        for row in d.zero_split(cohort, y.sum(1), pa, pr):
            yield dict(seed=seed, subset=keep, calibration=label, **row)


if __name__ == "__main__":
    name = sys.argv[1]
    y, m, _, _ = c.load_local(name, False)
    x = m[c.ENCODERS[name]]
    subsets = {"development": np.ones(len(y), bool)}
    if name == "SENTIC":
        mask = single_row_mask(y)
        subsets["single"] = mask
        for key, ok in [("single", mask), ("concordant", ~mask)]:
            print(key, len(y[ok]), np.bincount(d.d.severity_strata(y[ok]), minlength=4))
    out = Path(name + "_totals.csv")
    with out.open("w") as f:
        writer = None
        for seed in range(42, 53):
            for key, ok in subsets.items():
                for row in fit(x[ok], y[ok], seed, name, key):
                    if not writer:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    if row["sample"] == "full":
                        print(
                            key,
                            seed,
                            row["calibration"],
                            row["delta_zero_vs_positive"],
                            row["delta_magnitude"],
                            row["delta_total"],
                        )
