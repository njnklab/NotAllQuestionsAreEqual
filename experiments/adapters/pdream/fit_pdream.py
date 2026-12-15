"""Train the p-DREAM linear output on participant-weighted prompted-speech windows."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold


def predict(X, owner, counts, means, y, tr, ev, seed):
    j = y.shape[1]
    select = np.isin(owner, tr)
    whom = owner[select]
    n = len(tr)
    feat = torch.from_numpy(X[select])
    weights = torch.from_numpy((1.0 / (counts[whom] * n)).astype("float32"))
    weighted = feat * weights[:, None]
    # The fixed encoder and linear head permit exact full-window, person-weighted MSE
    # gradients through the first two moments, with one Adam update per complete pass.
    xx = feat.T @ weighted
    xbar = weighted.sum(0)
    target = torch.from_numpy(y[whom].astype("float32"))
    xy = weighted.T @ target
    ybar = (weights[:, None] * target).sum(0)
    torch.manual_seed(seed)
    head = torch.nn.Linear(768, j)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001, weight_decay=0.0001)
    for _ in range(300):
        with torch.no_grad():
            W = head.weight.T
            b = head.bias
            # Sum of mean squared losses, one equally weighted objective per output.
            head.weight.grad = (2 * (xx @ W + xbar[:, None] * b - xy)).T.contiguous()
            head.bias.grad = 2 * (xbar @ W + b - ybar)
        optimizer.step()
    with torch.inference_mode():
        return head(torch.from_numpy(means[ev])).numpy()


def run(a):
    torch.set_num_threads(3)
    import score_routes

    suite = score_routes.load_archive(a.project)
    records = json.loads((a.project / "outputs/cache/development.json").read_text())
    for key, tag in [("edaic", "E-DAIC"), ("sentic", "SENTIC")]:
        rows = [
            r
            for split in ("train", "val")
            for r in records
            if r["corpus"] == tag and r["split"] == split
        ]
        paths = [a.cache / key / f"row_{i:04}.npz" for i in range(len(rows))]
        if not all(f.is_file() for f in paths):
            raise FileNotFoundError("Prepare all local feature files first")
        arr = []
        for r, f in zip(rows, paths):
            with np.load(f) as d:
                assert d["id"].item() == str(r["subject_id"])
                arr.append(d["X"])
        counts = np.asarray([len(x) for x in arr])
        owner = np.repeat(np.arange(len(rows)), counts)
        means = np.stack([x.mean(0) for x in arr])
        X = np.concatenate(arr)
        del arr
        assert X.dtype == np.float32 and np.isfinite(X).all()
        with np.load(a.paired / f"inputs/{key}.npz") as d:
            y, fold = d["y"], d["fold"]
            assert np.array_equal(y, [r["items"] for r in rows])
        S = y.sum(1)
        n, j = y.shape
        direct = np.full((n, j), np.nan)
        outer = np.full(n, np.nan)
        inner = np.full((5, n), np.nan)
        for f in range(5):
            tr, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            direct[ev] = predict(X, owner, counts, means, y, tr, ev, 42 + f)
            outer[ev] = (
                j
                * predict(
                    X, owner, counts, means, S[:, None] / j, tr, ev, 42 + f
                ).ravel()
            )
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + f)
            for itr, iev in cv.split(tr, np.digitize(S[tr], [1, 5, 10])):
                inner[f, tr[iev]] = (
                    j
                    * predict(
                        X,
                        owner,
                        counts,
                        means,
                        S[:, None] / j,
                        tr[itr],
                        tr[iev],
                        42 + f,
                    ).ravel()
                )
            print(key, f + 1, flush=True)
        out = a.paired / f"preds/{key}_pdream.npz"
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, s_oof=outer, direct_oof=direct, s_inner=inner)
        tmp.replace(out)
        a.output.mkdir(parents=True, exist_ok=True)
        info = {
            "cohort": tag,
            "participants": n,
            "items": j,
            "windows": int(len(owner)),
            "min_windows": int(counts.min()),
            "max_windows": int(counts.max()),
            "range_unclipped_direct": [float(direct.min()), float(direct.max())],
        }
        (a.output / f"{key}_fit.json").write_text(json.dumps(info, indent=2) + "\n")
        score_routes.score(a.paired, key, "pdream", suite)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "paired", "cache", "output"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
