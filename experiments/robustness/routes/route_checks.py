"""Supplementary route checks from archived inner and outer cross-fitted predictions.
Needs Python 3, NumPy and scikit-learn. Use --root for the secured project archive.
Run in a new output directory. Only aggregate tables are written.
"""

from pathlib import Path
import argparse
import csv
import numpy as np
from sklearn.model_selection import StratifiedKFold

NAMES = {
    "yu_2025": "EmotionallyRich",
    "gabor": "Gaborformer",
    "amast": "AMAST",
    "star": "StaRPENet",
    "cfrafn": "CFRAFN",
    "pdream": "p-DREAM",
    "gomez": "HuBERT-ER–GRU",
    "abafnet_full": "ABAFnet",
    "ridge": "Ridge",
    "dalf": "DALF",
}
COHORTS = {"edaic": ("E-DAIC", 213, 8, 181), "sentic": ("SENTIC", 4134, 9, 1828)}


def rows(path):
    with path.open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def output(name, data):
    with open(name, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def mse(y, z):
    return np.square(y - z).mean(1)


def rmse(err):
    return np.sqrt(err.mean())


def interval(losses, seed):
    # Simultaneous max-absolute standardized intervals over all methods.
    n, m, d = losses.shape
    rng = np.random.default_rng(seed)
    bs = np.empty((10000, m))
    for start in range(0, len(bs), 100):
        idx = rng.integers(n, size=(100, n))
        weights = np.stack([np.bincount(i, minlength=n) for i in idx]) / n
        vals = np.sqrt((weights @ losses.reshape(n, -1)).reshape(100, m, d))
        bs[start : start + 100] = vals[:, :, 0] - vals[:, :, 1]
    delta = np.diff(np.sqrt(losses.mean(0)), axis=1).ravel() * -1
    sd = bs.std(0, ddof=1)
    assert np.all(sd > 0)
    c = np.quantile(np.abs((bs - delta) / sd).max(1), 0.95)
    return delta - c * sd, delta + c * sd


def compute(paired, inner, checks):
    outer_rows, final_rows = [], []
    s1 = s2 = refs = fd = None
    if checks is not None:
        s1, s2, refs, fd = [
            rows(checks / k)
            for k in [
                "full_S1.csv",
                "nonzero_S2.csv",
                "mean_reference.csv",
                "folds.csv",
            ]
        ]

    def lookup(data, cohort, method, **kw):
        match = [
            row
            for row in data
            if row["cohort"] == cohort
            and row["model"] == method
            and all(row[k] == str(v) for k, v in kw.items())
        ]
        assert len(match) == 1, (method, cohort, kw, len(match))
        return match[0]

    def check(data, cohort, method, n, direct, via, **kw):
        if data is None:
            return
        row = lookup(data, cohort, method, **kw)
        assert n == int(row["n"])
        assert (
            abs(direct - float(row["rmse_direct"])) < 1.0e-8
            and abs(via - float(row["rmse_total_only"])) < 1.0e-8
        ), (cohort, method, kw)

    for number, (cid, (cohort, n, j, npop)) in enumerate(COHORTS.items()):
        with np.load(paired / "inputs" / f"{cid}.npz", allow_pickle=False) as f:
            y = f["y"].astype(float)
            fold = f["fold"]
        assert y.shape == (n, j) and np.isin(y, [0, 1, 2, 3]).all()
        s = y.sum(1)
        positive = s > 0
        assert positive.sum() == npop
        cv = StratifiedKFold(5, shuffle=True, random_state=42)
        for k, (tr, ev) in enumerate(cv.split(y, np.digitize(s, [1, 5, 10]))):
            assert np.array_equal(ev, np.flatnonzero(fold == k))
        mu_all = np.stack([y[fold != k].mean(0) for k in range(5)])
        mu_pos = np.stack([y[(fold != k) & positive].mean(0) for k in range(5)])
        m0 = mse(y, mu_all[fold])
        m1 = mse(y, mu_pos[fold])
        total_mean_err = s - mu_all[fold].sum(1)
        data = []
        losses = []
        for key, model in NAMES.items():
            name = f"{cid}_{key}"
            with np.load(paired / "preds" / (name + ".npz"), allow_pickle=False) as f:
                d = f["direct_oof"].astype(float)
                t = f["s_oof"].astype(float)
                inn_t = f["s_inner"].astype(float)
            with np.load(inner / (name + ".npz"), allow_pickle=False) as f:
                inn = f["direct_inner"].astype(float)
            with np.load(
                paired / "results" / (name + "_errors.npz"), allow_pickle=False
            ) as f:
                via = f["total_only"].astype(float)
                direct = f["direct"].astype(float)
            assert (
                d.shape == (n, j)
                and t.shape == (n,)
                and inn_t.shape == (5, n)
                and inn.shape == (5, n, j)
            )
            assert (
                np.isfinite(d).all() and np.isfinite(t).all() and np.isfinite(via).all()
            )
            assert np.allclose(mse(y, np.clip(d, 0, 3)), direct, atol=1.0e-10, rtol=0)
            pred = np.empty_like(y)
            for k in range(5):
                train = fold != k
                test = ~train
                assert np.isnan(inn[k, test]).all() and np.isnan(inn_t[k, test]).all()
                assert (
                    np.isfinite(inn[k, train]).all()
                    and np.isfinite(inn_t[k, train]).all()
                )
                # OLS for a single slope over all items and all participants before clipping.
                ref = mu_all[k]
                diff = inn[k, train] - ref
                denom = np.square(diff).sum()
                alpha = (
                    float(np.clip((diff * (y[train] - ref)).sum() / denom, 0, 1))
                    if denom
                    else 0.0
                )
                pred[test] = np.clip(ref + alpha * (d[test] - ref), 0, 3)
                check(
                    fd,
                    cohort,
                    model,
                    test.sum(),
                    rmse(direct[test]),
                    rmse(via[test]),
                    fold=k + 1,
                )
                outer_rows.append(
                    dict(
                        cohort=cohort,
                        model=model,
                        fold=k + 1,
                        n_test=test.sum(),
                        n_train=train.sum(),
                        alpha=alpha,
                        direct=rmse(direct[test]),
                        via=rmse(via[test]),
                        shrunken=rmse(mse(y[test], pred[test])),
                    )
                )
            shrink = mse(y, pred)
            losses.append(np.stack([shrink, via], 1))
            for subset, mask, table in [
                ("all", np.ones(n, bool), s1),
                ("nonzero", positive, s2),
            ]:
                check(
                    table,
                    cohort,
                    model,
                    mask.sum(),
                    rmse(direct[mask]),
                    rmse(via[mask]),
                )
                if refs is None:
                    continue
                ref = lookup(refs, cohort, model, subset=subset)
                assert abs(rmse(m0[mask]) - float(ref["rmse_mean"])) < 1.0e-8
            data.append(
                dict(
                    cohort=cohort,
                    model=model,
                    n=n,
                    positive_n=npop,
                    mean_total_mae=np.abs(total_mean_err).mean(),
                    mean_total_rmse=rmse(total_mean_err**2),
                    raw_total_mae=np.abs(s - t).mean(),
                    raw_total_rmse=rmse((s - t) ** 2),
                    raw_total_r=np.corrcoef(s, t)[0, 1],
                    mean=rmse(m0),
                    direct=rmse(direct),
                    via=rmse(via),
                    shrunken=rmse(shrink),
                    delta=rmse(shrink) - rmse(via),
                    positive_full_training_mean=rmse(m0[positive]),
                    positive_training_mean=rmse(m1[positive]),
                    positive_direct=rmse(direct[positive]),
                    positive_via=rmse(via[positive]),
                    positive_shrunken=rmse(shrink[positive]),
                )
            )
        lo, hi = interval(np.stack(losses, axis=1), 1201700 + number)
        for row, l, h in zip(data, lo, hi):
            row.update(delta_sim95_low=l, delta_sim95_high=h)
        final_rows.extend(data)
        print(
            cohort,
            "direct>via",
            sum(x["direct"] > x["via"] for x in data),
            "shrunken>via",
            sum(x["delta"] > 0 for x in data),
            "significant",
            sum(x["delta_sim95_low"] > 0 for x in data),
            sum(x["delta_sim95_high"] < 0 for x in data),
            "positive beats mean D,V,S",
            *[
                sum(x["positive_" + k] < x["positive_training_mean"] for x in data)
                for k in ["direct", "via", "shrunken"]
            ],
        )
    assert len(final_rows) == 20 and len(outer_rows) == 100
    output("route_summary.csv", final_rows)
    output("route_folds.csv", outer_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--check-dir", type=Path)
    args = parser.parse_args()
    compute(
        args.root / "outputs" / "paired",
        args.root / "outputs" / "paired" / "inner",
        args.check_dir,
    )
