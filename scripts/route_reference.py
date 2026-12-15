"""Compare paired item RMSE with the training-fold item means.

Participant bootstrap samples use the same indices for every fitted method.
The nonzero subset retains the original predictions and fitted references.
"""

import argparse
import csv
import sys
from pathlib import Path

from sense.constants import RESULTS_DIR

METHODS = [
    ("yu_2025", "EmotionallyRich"),
    ("gabor", "Gaborformer"),
    ("amast", "AMAST"),
    ("star", "StaRPENet"),
    ("cfrafn", "CFRAFN"),
    ("pdream", "p-DREAM"),
    ("gomez", "HuBERT-ER–GRU"),
    ("abafnet_full", "ABAFnet"),
    ("ridge", "Ridge"),
    ("dalf", "DALF"),
]
COHORTS = [("edaic", "E-DAIC", 8), ("sentic", "SENTIC", 9)]


def compute(root, method_ids, cohort_id, B):
    import numpy as np
    from sklearn.model_selection import StratifiedKFold

    rows = []
    for index, (key, cohort, j) in enumerate(COHORTS):
        if cohort_id and key != cohort_id:
            continue
        selected = (
            [(m, dict(METHODS).get(m, m)) for m in method_ids]
            if method_ids
            else METHODS
        )
        with np.load(root / "inputs" / (key + ".npz")) as f:
            y = f["y"].astype(np.float64)
            fold = f["fold"]
        n = len(y)
        if y.shape != (n, j) or not np.isin(y, [0, 1, 2, 3]).all():
            raise ValueError("Invalid PHQ inventory")
        total = y.sum(1)
        splits = StratifiedKFold(n_splits=5, random_state=42, shuffle=True)
        reference = np.full_like(y, np.nan)
        for k, (train, test) in enumerate(
            splits.split(y, np.digitize(total, [1, 5, 10]))
        ):
            assert np.array_equal(test, np.flatnonzero(fold == k))
            assert np.array_equal(train, np.flatnonzero(fold != k))
            reference[test] = y[train].mean(axis=0)
            np.testing.assert_allclose(reference[test].sum(axis=1), total[train].mean())
        # Place each pair of predictions after the fold-specific mean reference.
        mse = np.empty((n, 1 + 2 * len(selected)), dtype=np.float64)
        mse[:, 0] = np.square(reference - y).mean(axis=1)
        for i, (method, _) in enumerate(selected):
            with np.load(root / "results" / f"{key}_{method}_errors.npz") as f:
                mse[:, 1 + 2 * i] = f["total_only"]
                mse[:, 2 + 2 * i] = f["direct"]
            with np.load(root / "preds" / f"{key}_{method}.npz") as f:
                direct = f["direct_oof"].astype(float)
                inner = f["s_inner"]
            assert np.array_equal(
                np.isnan(inner), fold[None, :] == np.arange(5)[:, None]
            )
            np.testing.assert_allclose(
                np.square(np.clip(direct, 0, 3) - y).mean(1),
                mse[:, 2 + 2 * i],
                rtol=0,
                atol=1e-10,
            )
        assert np.isfinite(mse).all() and np.all((mse >= 0) & (mse <= 9))
        for subset, mask in [("all", total >= 0), ("nonzero", total > 0)]:
            if not mask.any():
                continue
            a = mse[mask]
            m = len(a)
            rmse = np.sqrt(a.mean(axis=0))
            route = rmse[1:].reshape(-1, 2)
            gain = rmse[0] - route
            # Same generator, seed, participant order and resampling batches
            # used for the pre-existing direct-versus-reconstructed CIs.
            seed = 20261210 + index
            rng = np.random.default_rng(seed)
            boot = np.empty((B, a.shape[1]), dtype=np.float64)
            for start in range(0, B, 64):
                size = min(64, B - start)
                ids = rng.integers(m, size=(size, m))
                counts = np.stack([np.bincount(v, minlength=m) for v in ids]).astype(
                    float
                )
                boot[start : start + size] = np.sqrt(counts @ a / m)
            route_boot = boot[:, 1:].reshape(B, len(selected), 2)
            gb = boot[:, 0, None, None] - route_boot
            lo, hi = np.quantile(gb, [0.025, 0.975], axis=0)
            se = gb.std(axis=0, ddof=1)
            z = np.abs(np.divide(gb - gain, se, out=np.zeros_like(gb), where=se > 0))
            by_route = np.quantile(z.max(axis=1), 0.95, axis=0)
            overall = np.quantile(z.max(axis=(1, 2)), 0.95)
            ref_lo, ref_hi = np.quantile(boot[:, 0], [0.025, 0.975])
            paired = route[:, 1] - route[:, 0]
            route_low, route_high = np.quantile(
                gb[:, :, 0] - gb[:, :, 1], [0.025, 0.975], axis=0
            )
            np.testing.assert_allclose(
                gain[:, 0] - gain[:, 1], paired, rtol=0, atol=1e-14
            )
            for i, (_, name) in enumerate(selected):
                rec = dict(
                    cohort=cohort,
                    subset=subset,
                    n=m,
                    items=j,
                    model=name,
                    rmse_mean=rmse[0],
                    rmse_mean_low=ref_lo,
                    rmse_mean_high=ref_hi,
                    rmse_total_only=route[i, 0],
                    rmse_direct=route[i, 1],
                    delta_rmse=paired[i],
                    ci_low=route_low[i],
                    ci_high=route_high[i],
                )
                for r, route_name in enumerate(["via", "direct"]):
                    k = "gain_" + route_name
                    g = gain[i, r]
                    route_bound, overall_bound = (
                        se[i, r] * by_route[r],
                        se[i, r] * overall,
                    )
                    rec.update(
                        {
                            k: g,
                            k + "_lo": lo[i, r],
                            k + "_hi": hi[i, r],
                            k + "_by_route_lo": g - route_bound,
                            k + "_by_route_hi": g + route_bound,
                            k + "_overall_lo": g - overall_bound,
                            k + "_overall_hi": g + overall_bound,
                        }
                    )
                rows.append(rec)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS_DIR.parent / "paired")
    parser.add_argument("--cohort", choices=["edaic", "sentic"])
    parser.add_argument(
        "--methods", nargs="+", help="Scored file stems, defaulting to all ten methods"
    )
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()
    if args.resamples < 2:
        parser.error("At least two draws are required")
    rows = compute(args.root, args.methods, args.cohort, args.resamples)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
