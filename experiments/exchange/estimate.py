"""Controlled reassignment of whole PHQ vectors with fixed out-of-fold predictions.
Run fit_acoustic.py and fit_extra.py first.
Only aggregate output is written. All methods share each permutation.
"""

import csv
import sys
from pathlib import Path

import numpy as np
from acoustic_distance import model_free

SOURCE = Path("outputs/exchange") / "private"
OUT = Path("outputs/exchange") / "results"
if "--masked" in sys.argv:
    OUT = OUT / "masked"
OUT.mkdir(exist_ok=True, parents=True)
METHODS = dict(ridge="Ridge", kr="Kernel ridge", rf="Random forest")
if "--masked" not in sys.argv:
    METHODS.update(svr="Linear SVR", mlp="MLP")
M = len(METHODS)
NREP = 10000
BASE = 20261213
TOL = 1e-12
rows = {
    k: []
    for k in [
        "design",
        "metrics",
        "permutations",
        "components",
        "items",
        "contrasts",
        "distance",
        "acoustic_distance",
    ]
}


def emit(k, **kw):
    rows[k].append(dict(cohort=cohort, **kw))


def partition(g):
    return [np.flatnonzero(g == v) for v in np.unique(g)]


def centre(y, gs):
    means = np.zeros_like(y)
    for ix in gs:
        means[ix] = y[ix].mean(0)
    return means


def simulate(y, p, gs, original, exact, seed):
    n, J = y.shape
    rng = np.random.default_rng(seed)
    results = np.empty((NREP, M))
    base = (p**2).mean((1, 2)) + (y**2).mean()
    mat = p.reshape(M, -1)
    for s in range(0, NREP, 64):
        b = min(NREP - s, 64)
        index = np.empty((b, n), dtype=np.int32)
        for ix in gs:
            index[:, ix] = rng.permuted(np.broadcast_to(ix, (b, len(ix))), axis=1)
        if not s:
            np.testing.assert_array_equal(
                np.sort(index, axis=1), np.broadcast_to(np.arange(n), index.shape)
            )
            np.testing.assert_array_equal(
                fold[index], np.broadcast_to(fold, index.shape)
            )
            if gs is strict:
                np.testing.assert_array_equal(
                    total[index], np.broadcast_to(total, index.shape)
                )
            np.testing.assert_allclose(
                ((p - y[index[0]]) ** 2).mean((1, 2)),
                base - 2 * mat @ y[index[0]].ravel() / (J * n),
                atol=1e-12,
            )
        results[s : s + b] = base - 2 * (y[index].reshape(b, -1) @ mat.T) / (J * n)
    se = results.std(0, ddof=1) / NREP**0.5
    assert np.all(np.abs(results.mean(0) - exact) < 6 * se + 1e-11)
    return results - original


def pairs(y, p, gs, seed):
    """Pair-specific MSE changes and fixed-fit participant-weight bootstrap."""
    n, J = y.shape
    pair = []
    for ix in gs:
        if len(ix) < 2 or np.all(y[ix] == y[ix[0]]):
            continue
        a, b = np.triu_indices(len(ix), 1)
        pair.append(np.array([ix[a], ix[b]]))
    a, b = np.concatenate(pair, 1)
    d = np.abs(y[a] - y[b]).sum(1) / 2
    assert np.all(d == d.astype(int))
    keep = d > 0
    a, b, d = a[keep], b[keep], d[keep].astype(int)
    assert np.all(total[a] == total[b]) and np.all(fold[a] == fold[b])
    delta = ((p[:, a] - p[:, b]) * (y[a] - y[b])).mean(-1)
    brute = 0.5 * (
        ((p[:, a] - y[b]) ** 2 - (p[:, a] - y[a]) ** 2)
        + ((p[:, b] - y[a]) ** 2 - (p[:, b] - y[b]) ** 2)
    ).mean(-1)
    np.testing.assert_allclose(delta, brute, atol=1e-12)
    data = delta
    draw = np.zeros((NREP, 4, M))
    rng = np.random.default_rng(seed)
    bins = [np.flatnonzero(np.minimum(d, 4) == i) for i in range(1, 5)]
    for s in range(0, NREP, 64):
        count = min(64, NREP - s)
        w = rng.exponential(size=(count, n))
        for k, ix in enumerate(bins):
            ww = w[:, a[ix]] * w[:, b[ix]]
            draw[s : s + count, k, :] = (ww @ data[:, ix].T) / ww.sum(1)[:, None]
    for k, ix in enumerate(bins):
        u = len(np.unique(np.r_[a[ix], b[ix]]))
        means = data[:, ix].mean(1)
        lo, hi = np.quantile(draw[:, k], [0.025, 0.975], axis=0)
        print(
            cohort,
            k + 1,
            len(ix),
            u,
            "Ridge and interval x1000",
            np.round([means[0] * 1000, lo[0] * 1000, hi[0] * 1000], 5),
            flush=True,
        )
        for m, method in enumerate(METHODS.values()):
            v = data[m, ix]
            emit(
                "distance",
                model=method,
                distance=("1", "2", "3", "4+")[k],
                pairs=len(ix),
                people=u,
                delta_mse=means[m],
                low=lo[m],
                high=hi[m],
                fraction_lower=np.mean(v < -TOL),
                fraction_equal=np.mean(np.abs(v) <= TOL),
                fraction_higher=np.mean(v > TOL),
            )
    return len(d), len(np.unique(np.r_[a, b]))


for ci, (key, cohort) in enumerate(
    [
        ("edaic", "E-DAIC"),
        ("sentic", "SENTIC"),
        ("edaic_masked", "E-DAIC masked"),
        ("edaic_matched", "E-DAIC matched"),
    ]
):
    if (ci >= 2) != ("--masked" in sys.argv):
        continue
    if ci == 3:
        ci = 2  # Matched samples use identical random draws
    filename = key if "--masked" in sys.argv else key + "_five"
    with np.load(SOURCE / f"{filename}.npz") as z:
        y = z["y"].astype("d")
        fold = z["fold"].astype(int)
        p = z["p"].astype("d")
        acoustic = z["Z"].astype("d")
    n, J = y.shape
    assert p.shape == (M, n, J) and np.isfinite(p).all()
    assert (
        np.all((y >= 0) & (y <= 3) & (y == y.astype(int))) and np.unique(fold).size == 5
    )
    total = y.sum(1).astype(int)
    allfold = partition(fold)
    strict = partition(fold * (J * 3 + 1) + total)
    muS, mu = centre(y, strict), centre(y, allfold)
    R = y - muS
    np.testing.assert_allclose(R.sum(1), 0, atol=1e-13)
    O = ((p - y) ** 2).mean(1)
    B = 2 * (p * R).mean(1)
    A = 2 * (p * (muS - mu)).mean(1)
    W = O + B
    U = W + A
    for group, truth in [(strict, W), (allfold, U)]:
        direct = (
            sum(
                (((p[:, ix] - y[ix].mean(0)) ** 2).sum(1) + len(ix) * y[ix].var(0))
                for ix in group
            )
            / n
        )
        np.testing.assert_allclose(truth, direct, atol=1e-12)
    om, wm, um = (e.mean(1) for e in (O, W, U))
    for m, method in enumerate(METHODS.values()):
        emit(
            "components",
            model=method,
            original=om[m],
            within=wm[m],
            unrestricted=um[m],
            total_related=um[m] - wm[m],
            profile=wm[m] - om[m],
            combined=um[m] - om[m],
        )
        for j in range(J):
            for label, v in [("total_related", A[m, j]), ("profile", B[m, j])]:
                emit(
                    "items",
                    model=method,
                    item=j + 1,
                    component=label,
                    item_delta_mse=v,
                    contribution=v / J,
                )
        z = p[m].T @ R / n
        T = 2 * (np.diag(z)[:, None] + np.diag(z)[None, :] - z - z.T) / J**2
        np.testing.assert_allclose(np.triu(T, 1).sum(), wm[m] - om[m], atol=1e-12)
        for j, k in zip(*np.triu_indices(J, 1)):
            emit(
                "contrasts",
                model=method,
                item_1=j + 1,
                item_2=k + 1,
                contribution=T[j, k],
            )
        for cond, mu0, e in [("O", y, O), ("W", muS, W), ("U", mu, U)]:
            den = p[m].std(0) * y.std(0)
            r = np.divide(
                (p[m] * (mu0 - y.mean(0))).mean(0),
                den,
                out=np.full(J, np.nan),
                where=den > 0,
            )
            emit(
                "metrics",
                model=method,
                condition=cond,
                mse=e[m].mean(),
                rmse=np.sqrt(e[m].mean()),
                mean_item_pearson=np.nanmean(r),
                defined_items=np.isfinite(r).sum(),
            )
    print(cohort, "O,W,U", om, wm, um, flush=True)
    for cond, gs, exact, count in [("W", strict, wm, 0), ("U", allfold, um, 1)]:
        draws = simulate(y, p, gs, om, exact, BASE + ci * 100 + count)
        print(
            cohort,
            cond,
            "higher %",
            np.round((draws > TOL).mean(0) * 100, 1),
            flush=True,
        )
        for m, method in enumerate(METHODS.values()):
            v = draws[:, m]
            emit(
                "permutations",
                model=method,
                condition=cond,
                draws=NREP,
                delta_mse=exact[m] - om[m],
                n_lower=np.sum(v < -TOL),
                n_equal=np.sum(np.abs(v) <= TOL),
                n_higher=np.sum(v > TOL),
                simulated_mean=v.mean(),
                mc_se=v.std(ddof=1) / NREP**0.5,
                perm_q025=np.quantile(v, 0.025),
                perm_q975=np.quantile(v, 0.975),
            )
    num, people = pairs(y, p, strict, BASE + ci * 100 + 2)
    rank = model_free(acoustic, y, strict, NREP, BASE + ci * 100 + 3)
    emit("acoustic_distance", **rank)
    print(cohort, rank, flush=True)
    emit(
        "design",
        participants=n,
        items=J,
        folds=len(allfold),
        within_strata=len(strict),
        score_zero=int((total == 0).sum()),
        pairs=num,
        paired_participants=people,
        permutations=NREP,
        bootstrap=NREP,
    )
for k, data in rows.items():
    with (OUT / f"{k}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
