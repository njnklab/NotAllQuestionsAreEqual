"""Repeat all nested selection and refit steps on a new outer partition.

This script exports only fold-level aggregates. Use separate working directories
for different datasets or fits. The original outer seed was 42.
"""

import argparse
import csv
from pathlib import Path
import numpy as np
import torch
import conditional as c
from selection import single_row_mask


def install_fast_tuner():
    """Use a validated CPU polynomial only inside the nine-item tuning loop."""
    import loss9

    print("Maximum differences in log scores and gradients", loss9.verify())
    original = c.tune

    def fast_tune(*args):
        loss9.enable()
        try:
            return original(*args)
        finally:
            c.d.batched_observed_cond_log_prob = loss9.batched
            c.d.observed_log_prob = loss9.plain

    c.tune = fast_tune


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", choices=["E-DAIC", "SENTIC"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 53)))
    p.add_argument(
        "--single",
        action="store_true",
        help="SENTIC with exactly one linked source row",
    )
    p.add_argument(
        "--fast",
        action="store_true",
        help="SENTIC tuning with the optional compiled loss",
    )
    a = p.parse_args()
    if (a.fast or a.single) and a.cohort != "SENTIC":
        p.error("--fast and --single are only valid for SENTIC")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if a.fast:
        install_fast_tuner()
    device = torch.device("cpu")
    y, features, sex, _ = c.load_local(a.cohort, False)
    x = features[c.ENCODERS[a.cohort]]
    y = y.astype(np.int64)
    label = "E-DAIC" if a.cohort == "E-DAIC" else "development"
    if a.single:
        label = "single"
        keep = single_row_mask(y)
        x, y, sex = x[keep], y[keep], sex[keep]
    for seed in a.seeds:
        cv = c.d.build_cohort_cv_cache(y, sex, device, outer_seed=seed)
        params, fold, joint, _ = c.fit_profiles(x, y, cv, device)
        valid = cv["mask_dev"]
        assert len(params) == 5
        for fd in params:
            k = fd["fold"]
            ids = (fold == k) & valid
            row = dict(
                cohort=a.cohort,
                seed=seed,
                **fd,
                all_n=int((fold == k).sum()),
                n=int(ids.sum()),
                log_q0=joint[0, ids].mean(),
                log_q1=joint[1, ids].mean(),
                gain=(joint[1, ids] - joint[0, ids]).mean(),
            )
            with Path(f"{label}_{seed}_{k}.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
                w.writerow(row)
        print(
            label,
            seed,
            valid.sum(),
            (joint[1, valid] - joint[0, valid]).mean(),
            flush=True,
        )


if __name__ == "__main__":
    main()
