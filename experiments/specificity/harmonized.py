"""Sensitivity analysis conditioning on the first eight items in each cohort."""

import json
from pathlib import Path

import numpy as np
from alignment import matrices, permute, prepare
from fixed_score import N_PERM, strata, within


def run_harmonized():
    cohorts = []
    for i, (x, y, s, sz) in enumerate(prepare()):
        # Any interior eight-item score is necessarily also interior on the
        # original scale (item nine is bounded by 0 and 3).
        assert y.shape[1] == [8, 9][i] and (y >= 0).all() and (y <= 3).all()
        g = sz - 2 * s
        assert np.isin(g, [0, 1]).all()
        t = y[:, :8].sum(1)
        use = (t > 0) & (t < 24)
        if i == 0:
            assert use.all()
            np.testing.assert_array_equal(t, s)
        else:
            # Confirm that there were no other eligible people before filtering.
            raw = json.loads(Path("outputs/cache/development.json").read_text())
            ori = [
                r
                for split in ["train", "val"]
                for r in raw
                if r["corpus"] == "SENTIC" and r["split"] == split
            ]
            independent = [
                r["items"][:8]
                for r in ori
                if 0 < sum(r["items"][:8]) < 24
                and str((r.get("metadata") or {}).get("gender", "")).lower()
                in ["female", "male"]
            ]
            np.testing.assert_array_equal(y[use, :8], independent)
            low = int((t == 0).sum())
            high = int((t == 24).sum())
        cohorts.append((x[use], y[use, :8], t[use], 2 * t[use] + g[use]))
    names = np.load("outputs/cache/egemaps_sentic.npz", allow_pickle=False)[
        "feat_names"
    ]
    assert names[0] == "F0semitoneFrom27.5Hz_sma3nz_amean"
    x, y, t, tg = cohorts[1]
    g = tg - 2 * t
    gr = within(g, strata(t))
    diff = float((gr @ y[:, 1]) / (gr @ gr))
    cov = np.column_stack([g, t[:, None] == np.unique(t)])
    betas = np.linalg.lstsq(cov, y[:, 1], rcond=None)[0]
    np.testing.assert_allclose(diff, betas[0], atol=1e-12)
    rows = []
    for k, condition in enumerate(["score", "score_sex"]):
        ed, se = [matrices(c, condition, "all") for c in cohorts]
        m, n = ed[-1], se[-1]
        cosine = float(np.sum(m * n) / (np.linalg.norm(m) * np.linalg.norm(n)))
        for data, stats in zip(cohorts, [ed, se]):
            arr = np.column_stack(data[:2])
            z = (stats[2][:, None] == np.unique(stats[2])).astype(float)
            res = arr - z @ np.linalg.lstsq(z, arr, rcond=None)[0]
            np.testing.assert_allclose(
                stats[-1], np.corrcoef(res.T)[:88, 88:], atol=1e-11
            )
        row = dict(
            total="PHQ1-8",
            condition=condition,
            n_edaic=len(ed[0]),
            n_sentic=len(t),
            sentic_removed_zero=low,
            sentic_removed_max=high,
            sentic_female=int(g.sum()),
            sentic_male=int((1 - g).sum()),
            cosine=cosine,
            same_sign=int((m * n > 0).sum()),
            total_pairs=int(m.size),
            n_perm=N_PERM,
            sentic_f0mean_phq2_r=float(n[0, 1]),
            sentic_phq2_female_minus_male_given_score=diff,
        )
        ps = []
        for j, (fixed, to_permute, name) in enumerate(
            [(m, se, "sentic"), (n, ed, "edaic")]
        ):
            seed = 202612160 + k * 2 + j
            null = permute(fixed, to_permute, seed)
            exceed = int((null >= cosine - 1e-13).sum())
            plus = (exceed + 1) / (N_PERM + 1)
            row["seed_" + name] = seed
            row["exceed_" + name] = exceed
            row["p_permute_" + name] = plus
            ps.append(plus)
        row["p_both"] = max(ps)
        rows.append(row)
    return rows


if __name__ == "__main__":
    print(json.dumps(run_harmonized(), allow_nan=False))
