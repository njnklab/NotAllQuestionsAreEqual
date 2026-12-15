"""Test alignment of item-specific associations across the two cohorts."""

import json
from itertools import permutations
from pathlib import Path

import numpy as np
from fixed_score import N_PERM, R, norm, strata, within


def prepare():
    raw = json.loads(Path("outputs/cache/development.json").read_text())
    bundles = []
    expected_names = None
    for i, c in enumerate(["E-DAIC", "SENTIC"]):
        names = np.load(
            "outputs/cache/egemaps_" + ["edaic", "sentic"][i] + ".npz",
            allow_pickle=False,
        )["feat_names"]
        if expected_names is not None:
            np.testing.assert_array_equal(names, expected_names)
        expected_names = names
        assert len(names) == len(set(names)) == 88
        recs = [
            r
            for split in ["train", "val"]
            for r in raw
            if r["corpus"] == c and r["split"] == split
        ]
        assert len(set(r["subject_id"] for r in recs)) == len(recs)
        gender = np.array(
            [str((r.get("metadata") or {}).get("gender", "")).lower() for r in recs]
        )
        with np.load(R / "private" / (c + "_egemaps.npz")) as f:
            y = f["y"]
            x = f["x"].astype(float)
        np.testing.assert_array_equal(y, [r["items"] for r in recs])
        assert np.isfinite(x).all() and x.shape == (len(y), 88)
        s = y.sum(1)
        keep = (s > 0) & (s < 3 * y.shape[1]) & np.isin(gender, ["female", "male"])
        assert keep.any()
        sz = s * 2 + (gender == "female").astype(int)
        bundles.append((x[keep], y[keep], s[keep], sz[keep]))
    return bundles


def matrices(data, condition, sample):
    x, y, s, sz = data
    if sample == "common":
        ii = np.bincount(sz)[sz] >= 2
        x, y, s, sz = x[ii], y[ii], s[ii], sz[ii]
    groups = s if condition == "score" else sz
    cells = strata(groups)
    a = norm(within(x, cells))
    b = norm(within(y[:, :8], cells))
    return a, b, groups, cells, a.T @ b


def permute(fixed, change, seed):
    # Each permutation uses the same questionnaire arrangement across all columns.
    a, b, groups, cells, _ = change
    rng = np.random.default_rng(seed)
    n = len(groups)
    B = N_PERM
    path = np.empty(B)
    for start in range(0, B, 50):
        idx = np.tile(np.arange(n), (min(B - start, 50), 1))
        for cell in cells:
            if len(cell) > 1:
                idx[:, cell] = rng.permuted(idx[:, cell], axis=1)
        if start == 0:
            assert np.all(groups[idx] == groups)
            assert np.all(np.sort(idx, axis=1) == np.arange(n))
        allr = a.T @ b[idx]
        path[start : start + len(idx)] = np.einsum("bij,ij->b", allr, fixed) / (
            np.linalg.norm(fixed) * np.linalg.norm(allr, axis=(1, 2))
        )
    return path


def run():
    data = prepare()
    outputs = dict(summary=[], item_alignment=[], null_ranges=[])
    label_order = np.array(list(permutations(range(8))))
    for index, (condition, sample) in enumerate(
        [
            ("score", "all"),
            ("score_sex", "all"),
            ("score", "common"),
            ("score_sex", "common"),
        ]
    ):
        ae, bs = [matrices(q, condition, sample) for q in data]
        m, n = ae[-1], bs[-1]
        assert m.shape == n.shape == (88, 8)
        cross = m.T @ n
        part = cross / (np.linalg.norm(m) * np.linalg.norm(n))
        cosine = float(np.trace(part))
        D = cross / np.outer(np.linalg.norm(m, axis=0), np.linalg.norm(n, axis=0))
        if sample == "all":
            for i, j in np.ndindex(D.shape):
                outputs["item_alignment"].append(
                    dict(
                        condition=condition,
                        edaic_item=i + 1,
                        sentic_item=j + 1,
                        cosine=float(D[i, j]),
                        matched=int(i == j),
                        row_rank=int(1 + (D[i, :] > D[i, j]).sum()),
                        column_rank=int(1 + (D[:, j] > D[i, j]).sum()),
                        global_contribution=float(part[i, j]),
                    )
                )
        by_label = part[np.arange(8), label_order].sum(axis=1)
        assert np.isclose(by_label[0], cosine)
        count_labels = int((by_label >= cosine - 1e-13).sum())
        row = dict(
            sample=sample,
            condition=condition,
            n_edaic=len(ae[0]),
            n_sentic=len(bs[0]),
            cosine=cosine,
            same_sign=int((m * n > 0).sum()),
            total=len(m.ravel()),
            n_perm=N_PERM,
        )
        p = []
        for j, (f, c, change_name) in enumerate([(m, bs, "sentic"), (n, ae, "edaic")]):
            seed = 202612150 + 2 * index + j
            null = permute(f, c, seed)
            exceed = int((null >= cosine - 1e-13).sum())
            plus = (exceed + 1) / (N_PERM + 1)
            row["p_permute_" + change_name] = plus
            p.append(plus)
            q025, median, q975 = np.quantile(null, [0.025, 0.5, 0.975])
            outputs["null_ranges"].append(
                dict(
                    sample=sample,
                    condition=condition,
                    permuted=change_name,
                    seed=seed,
                    draws=N_PERM,
                    exceed=exceed,
                    q025=float(q025),
                    median=float(median),
                    q975=float(q975),
                    upper_p=plus,
                    mc_se=float(np.sqrt(plus * (1 - plus) / (N_PERM + 1))),
                )
            )
        row.update(
            p_both=max(p),
            labels_ge=count_labels,
            labels_total=len(by_label),
            labels_fraction=count_labels / len(by_label),
            edaic_row_top_same=int(np.sum(D.argmax(axis=1) == np.arange(8))),
            sentic_column_top_same=int(np.sum(D.argmax(axis=0) == np.arange(8))),
        )
        outputs["summary"].append(row)
    return outputs


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
