"""Run both discovery directions without using the comparison set to select pairs."""

import csv
import os
from multiprocessing import get_context

import numpy as np
import robust
import torch
from neighbourhood import groups
from screen import REPS, SEED, dest, load, s

os.umask(0o077)
out = dest.parent / "results"
out.mkdir(exist_ok=True, parents=True)


def save(name, rows):
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def screening(c, t, discovery, validation, names):
    a = np.median(discovery["r"][:, :, 1:9], axis=0)
    b = np.median(validation["r"][:, :, 1:9], axis=0)
    win = np.argmax(abs(a), axis=1)
    target = np.argmax(abs(b), axis=1)
    lead = np.argsort(-np.max(abs(a), axis=1), kind="stable")
    lead_b = np.argsort(-np.max(abs(b), axis=1), kind="stable")
    rank_b = np.argsort(lead_b) + 1
    sign = np.sign(a[lead, win[lead]])
    assert np.all(sign != 0)
    aligned = b[lead, win[lead]] * sign
    listing = []
    for j, i in enumerate(lead):
        family = next((name for name, ids in groups.items() if i in ids), "Other")
        listing.append(
            dict(
                discovery=c,
                comparison=t,
                rank=j + 1,
                id=i + 1,
                feature=names[i],
                family=family,
                item=win[i] + 1,
                discovery_r=a[i, win[i]],
                comparison_r=b[i, win[i]],
                same_direction=int(aligned[j] > 0),
                comparison_leading_item=target[i] + 1,
                comparison_leading_r=b[i, target[i]],
                comparison_rank=rank_b[i],
                aligned_r=aligned[j],
            )
        )
    robust.val = validation
    robust.sign = sign
    robust.lead = lead
    robust.win = win
    sizes = robust.sizes
    obs = np.array([aligned[:n].mean() for n in sizes])
    sex = torch.load(dest / (t + "_cv.pt"), map_location="cpu", weights_only=False)["g"]
    sensitivity = []
    for typ in ["total", "total_sex"]:
        blocks = validation["groups"]
        if typ == "total_sex":
            blocks = [
                a1[sex[a1] == q]
                for a1 in blocks
                for q in np.unique(sex[a1])
                if np.sum(sex[a1] == q) > 1
            ]
        robust.groups = blocks
        for ids in blocks:
            assert (
                len(set(validation["fold"][ids]))
                == len(set(validation["y"][ids].sum(1)))
                == 1
            )
            if typ == "total_sex":
                assert len(set(sex[ids])) == 1
        with get_context("fork").Pool(5) as pool:
            res = np.array(
                pool.map(robust.perm, range(SEED, SEED + REPS), chunksize=50)
            )
        raw = res[:, : len(sizes)]
        bm = raw.mean(0)
        sd = raw.std(0, ddof=1)
        mx = ((raw - bm) / sd).max(1)
        for i, n in enumerate(sizes):
            rec = dict(
                discovery=c,
                comparison=t,
                k=n,
                n_same_sign=int((aligned[:n] > 0).sum()),
                aligned_r=obs[i],
                strata=typ,
                n_eval=int(validation["mask"].sum()),
                exchangeable=sum(len(z) for z in blocks),
                null_mean=bm[i],
                p_upper=(1 + np.sum(raw[:, i] >= obs[i])) / (REPS + 1),
                p_max6=(1 + np.sum(mx >= (obs[i] - bm[i]) / sd[i])) / (REPS + 1),
                p_count=(1 + np.sum(res[:, -1] >= (aligned[:n] > 0).sum())) / (REPS + 1)
                if n == 30
                else "",
            )
            sensitivity.append(rec)
            if n == 30:
                print(rec, flush=True)
    return listing, sensitivity


def ablate(c):
    hold = torch.load(dest / (c + "_cv.pt"), map_location="cpu", weights_only=False)
    with np.load(dest / (c + "_egemaps.npz")) as z:
        x, y = z["x"], z["y"]
    np.testing.assert_array_equal(y, hold["y"])
    cv = hold["cv"]
    mask = cv["mask_dev"]
    truth = np.zeros_like(y, dtype=float)
    # Refitting permits correlated features to substitute for a deleted group.
    tables = [
        s.fold_item_reference(f, y.shape[1], torch.device("cpu")) for f in cv["folds"]
    ]
    for fd, tab in zip(cv["folds"], tables):
        va = fd["va_idx"]
        truth[va] = y[va] - tab[y[va].sum(1)]

    def refit(ids):
        pred = np.zeros_like(truth)
        observed = np.zeros(len(y), int)
        a = x.copy() if not len(ids) else np.delete(x, ids, axis=1)
        for fd, tab in zip(cv["folds"], tables):
            tr, va = fd["tr_idx"], fd["va_idx"]
            np.testing.assert_allclose(truth[va], y[va] - tab[y[va].sum(1)])
            _, pred[va], _ = s.fold_layer_prediction(a, y, tr, va, mask, tab)
            observed[va] += 1
        assert (observed == 1).all()
        return pred

    baseline = refit([])
    full = ((truth - baseline) ** 2)[mask]
    rows = []
    effects = []
    for name, cols in {
        **groups,
        "Pitch + timing": np.r_[groups["Pitch"], groups["Timing"]],
        "Voiced segments per second": [82],
    }.items():
        without = ((truth - refit(cols)) ** 2)[mask]
        for target, idx in [
            ("Full scale", slice(None)),
            ("PHQ1–8", slice(0, 8)),
            ("PHQ8", slice(7, 8)),
        ]:
            a = full[:, idx].mean(1)
            b = without[:, idx].mean(1)
            effects.append(b - a)
            rows.append(
                dict(
                    cohort=c,
                    n=len(a),
                    family=name,
                    dims=len(cols),
                    outcome=target,
                    mse_full=a.mean(),
                    mse_removed=b.mean(),
                    change=(b - a).mean(),
                )
            )
    G = np.stack(effects, 1)
    n = len(G)
    rng = np.random.default_rng(20261214)
    boot = np.vstack(
        [rng.multinomial(n, np.full(n, 1 / n), size=100) @ G / n for _ in range(100)]
    )
    for i, r in enumerate(rows):
        r["lo95"], r["hi95"] = np.quantile(boot[:, i], [0.025, 0.975])
        if r["outcome"] == "Full scale":
            print(r, flush=True)
    return rows


if __name__ == "__main__":
    with np.load(
        dest.parents[1] / "cache" / "egemaps_edaic.npz", allow_pickle=False
    ) as z:
        names = z["feat_names"].tolist()
    assert names[82] == "VoicedSegmentsPerSec" and names[3].endswith("percentile50.0")
    E, S = "E-DAIC", "SENTIC"
    a, b = load(E), load(S)
    save("ablation", ablate(E) + ablate(S))
    c1, t1 = screening(E, S, a, b, names)
    c2, t2 = screening(S, E, b, a, names)
    save("rankings", c1 + c2)
    save("transfer", t1 + t2)
    linked = []
    for k in robust.sizes:
        for fam in ["Pitch", "Timing", "Other", "All"]:
            p = [r for r in c1 if fam == "All" or r["family"] == fam]
            q = [r for r in c2 if fam == "All" or r["family"] == fam]
            m = [r for r in p if r["rank"] <= k and r["comparison_rank"] <= k]
            same = [r for r in m if r["item"] == r["comparison_leading_item"]]
            linked.append(
                dict(
                    k=k,
                    group=fam,
                    all_features=len(p),
                    edaic=sum(r["rank"] <= k for r in p),
                    sentic=sum(r["rank"] <= k for r in q),
                    shared=len(m),
                    same_item=len(same),
                    same_item_and_direction=sum(r["same_direction"] for r in same),
                )
            )
    save("group_counts", linked)
