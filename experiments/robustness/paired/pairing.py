"""Recreate fixed-score assignment and substitution, then re-pair 1,000 times.
Only aggregate scores are exported. From the private working directory, point PYTHONPATH to
the public release root and scripts and set SENSE_ROOT to the private workspace.
With --verify compare to the original local restricted out-of-fold archive.
"""

import csv, json, sys, torch, numpy as np, conditional as c
from pathlib import Path
from matching import match_profiles
from sklearn.model_selection import StratifiedKFold

d = c.d
root = c.CACHE_DIR.parents[1]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.06)
config = list(csv.DictReader(open("selection.csv")))


def boot(x):
    x = np.asarray(x)
    rng = np.random.default_rng(123)
    v = x[rng.integers(len(x), size=(2000, len(x)))].mean(axis=1)
    return [len(x), float(x.mean()), *np.quantile(v, [0.025, 0.975]).tolist()]


out = {}
for name in ("E-DAIC", "SENTIC"):
    print(name, flush=True)
    rows = [r for r in config if r["cohort"] == name]
    parms = [
        dict(
            K=int(row["K"]),
            sm=float(row["sm"]),
            best_lam_s=float(row["penalty_s"]),
            best_lam_dense=float(row["penalty_x"]),
        )
        for row in rows
    ]
    assert len(rows) == 5 and [int(z["fold"]) for z in rows] == list(range(5))
    y, features, sex, _ = c.load_local(name, False)
    X = features[c.ENCODERS[name]]
    n, j = y.shape
    total = y.sum(1)
    eligible = (total > 0) & (total < 3 * j)
    phi = d.make_total_basis(total, 3 * j)
    P = d.proj_matrix(j, device)
    ten = lambda v: torch.as_tensor(v, device=device)
    fold = np.full(n, -1)
    for k, (_, idx) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=42).split(
            np.zeros(n), d.severity_strata(y)
        )
    ):
        fold[idx] = k
    assert np.all(fold >= 0) and np.array_equal(np.unique(sex[eligible]), [0, 1])
    h = np.zeros_like(y, dtype=float)
    lpall = np.zeros((2, n))
    for k, fd in enumerate(parms):
        train = np.flatnonzero(fold != k)
        valid = np.flatnonzero(fold == k)
        tr = train[eligible[train]]
        li, lm = d.fit_single_prior(
            y[train], fd["K"], fd["sm"], device, seed_base=11 + k
        )
        zt, zv = map(ten, d.standardize_and_project(X[tr], X[valid]))
        st, sv = map(ten, (phi[tr], phi[valid]))
        yt, yv = map(ten, (y[tr], y[valid]))
        for m in (0, 1):
            wx, ws, _ = d.fit_convex_linear_lbfgs(
                li,
                lm,
                zt if m else None,
                st,
                yt,
                P if m else None,
                fd["best_lam_dense"] if m else 1.0,
                lam_s=fd["best_lam_s"],
            )
            lp, ev = d.predict_linear_lbfgs_lp(
                li,
                lm,
                zv if m else None,
                sv,
                yv,
                P if m else None,
                wx,
                ws,
                return_ev=True,
            )
            lpall[m, valid] = lp
            h[valid] += (2 * m - 1) * ev[:, :, 1].detach().cpu().numpy().astype(float)
    err = None
    if "--verify" in sys.argv:
        z = np.load(
            root / "outputs/fan_item_replay/default_env" / (name + "_private_oof.npz")
        )
        assert np.array_equal(y, z["items"]) and np.array_equal(fold, z["outer_fold"])
        err = np.abs(lpall - z["joint"]).max()
        print("max replay deviation", err, flush=True)
        assert err < 1e-4
    gain = lpall[1] - lpall[0]
    norm = (h * y).sum(axis=1) - gain
    pairs = match_profiles(y, fold, 20261212 + int(name == "SENTIC"))
    a, b = pairs.T
    margins = np.sum((h[a] - h[b]) * (y[a] - y[b]), 1)
    wins = (margins > 1e-12) + 0.5 * (np.abs(margins) <= 1e-12)
    result = dict(
        error=None if err is None else float(err),
        pair=boot(wins),
        ties=int(sum(wins == 0.5)),
        wins=int(sum(wins == 1)),
        margin=boot(margins),
        ge5=boot(gain[eligible & (total >= 5)]),
    )
    group = total + 100 * fold
    idx = np.array(
        [
            i
            for i in np.flatnonzero(eligible)
            if sum((group == group[i]) & (sex == sex[i])) >= 2
        ]
    )
    # Both donors and recipients belong to the identical restricted pool. Equal weighting over all other recordings.
    exc = []
    for restrict in (0, 1):
        v = []
        for i in idx:
            ok = (group[idx] == group[i]) & (idx != i)
            if restrict:
                ok &= sex[idx] == sex[i]
            other = idx[ok]
            v.append(
                float((h[i] - h[other].mean(0)) @ y[i] - norm[i] + norm[other].mean())
            )
        exc.append(np.asarray(v))
    result.update(
        commonN=len(idx),
        free=float(np.mean(exc[0])),
        matched=float(np.mean(exc[1])),
        difference=float(np.mean(exc[1] - exc[0])),
    )
    out[name] = result
    print(name, result, flush=True)
    Path("assignment.json").write_text(json.dumps(out, indent=2))

    assert len(a) == (66 if name == "E-DAIC" else 879)
    if "--verify" in sys.argv:
        assert int(wins.sum()) == (29 if name == "E-DAIC" else 461)
    with open(name + "_rematch.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["seed", "pairs", "accuracy", "log_advantage"])
        for seed in range(73000, 74000):
            a, b = match_profiles(y, fold, seed).T
            assert len(a) == len(wins)
            u = np.sum((h[a] - h[b]) * (y[a] - y[b]), 1)
            w.writerow(
                [
                    seed,
                    len(u),
                    np.mean((u > 1e-12) + 0.5 * (np.abs(u) <= 1e-12)),
                    u.mean(),
                ]
            )
