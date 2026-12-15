"""Exploratory follow-up to Exp. 4.
Read the development cache only. Emit aggregate statistics as JSON on stdout.
"""

import csv
import json
from pathlib import Path

import numpy as np

N_PERM = 10000
R = Path("outputs/descriptor")
PAIRS = R / "results"


def records(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def strata(z):
    return [np.flatnonzero(z == v) for v in np.unique(z)]


def within(x, cells):
    x = np.array(x, dtype=float)
    for ii in cells:
        x[ii] -= x[ii].mean(axis=0)
    return x


def norm(x):
    d = np.linalg.norm(x, axis=0)
    assert np.all(d > 1e-10)
    return x / d


def test(x, y, cells, seed):
    """Test max absolute r over 88 descriptors and the eight shared items.
    Preserve all item dependencies by permuting entire questionnaires as units.
    """
    a, b = norm(within(x, cells)), norm(within(y, cells))
    obs = a.T @ b
    assert obs.shape == (88, 8)
    rng = np.random.default_rng(seed)
    maxima = np.empty(N_PERM)
    size = 50
    indices = np.arange(len(y))
    for start in range(0, N_PERM, size):
        p = np.tile(indices, (size, 1))
        for ii in cells:
            if len(ii) > 1:
                p[:, ii] = rng.permuted(p[:, ii], axis=1)
        if start == 0:
            np.testing.assert_array_equal(
                np.sort(p, axis=1), np.tile(indices, (size, 1))
            )
            groups = np.empty(len(indices), int)
            for i, ii in enumerate(cells):
                groups[ii] = i
            assert (groups[p] == groups).all()
        arr = a.T @ b[p]
        maxima[start : start + size] = np.max(np.abs(arr), axis=(1, 2))
    adjusted = (
        1 + N_PERM - np.searchsorted(np.sort(maxima), abs(obs) - 1e-13, side="left")
    ) / (N_PERM + 1)
    return obs, adjusted


def analyse():
    data = json.load(open("outputs/cache/development.json"))
    orig = json.load(open("outputs/results/npj_dm_suite.json"))[
        "exp5_demographic_audit"
    ]
    listing = records(PAIRS / "rankings.csv")
    target = {
        int(r["id"])
        for r in listing
        if r["family"] == "Pitch"
        and int(r["rank"]) <= 30
        and int(r["comparison_rank"]) <= 30
    }
    out = dict(design=[], features=[], items=[])
    for order, c in enumerate(["E-DAIC", "SENTIC"]):
        ref = orig[c]
        recs = [
            r
            for s in ["train", "val"]
            for r in data
            if r["corpus"] == c and r["split"] == s
        ]
        assert len(set(r["subject_id"] for r in recs)) == len(recs)
        z = np.array(
            [str((r.get("metadata") or {}).get("gender", "")).lower() for r in recs]
        )
        with np.load(R / "private" / (c + "_egemaps.npz")) as f:
            y = f["y"]
            x = f["x"].astype(float)
        np.testing.assert_array_equal(y, [r["items"] for r in recs])
        assert np.isfinite(x).all()
        s = y.sum(1)
        selected = (s > 0) & (s < 3 * y.shape[1]) & np.isin(z, ["female", "male"])
        s = s[selected]
        g = (z[selected] == "female").astype(int)
        y = y[selected]
        x = x[selected]
        cells = strata(s)
        finer = strata(s * 2 + g)
        gs = within(g, cells)
        # Verify recorded-sex coding against the frozen npj estimates.
        shifts = gs @ y / (gs @ gs)
        np.testing.assert_allclose(
            shifts,
            [
                t["female_minus_male_at_fixed_S"]
                for t in ref["sex_item_shifts_at_fixed_S"]
            ],
            atol=1e-11,
        )
        for j, t in enumerate(ref["sex_item_shifts_at_fixed_S"]):
            out["items"].append(dict(cohort=c, phq=j + 1, **t))
        # SENTIC uses its full PHQ-9 total even though comparison is restricted to PHQ1–8.
        r_s, p_s = test(x, y[:, :8], cells, 20261215 + 2 * order)
        r_sz, p_sz = test(x, y[:, :8], finer, 20261216 + 2 * order)
        r_g = norm(within(x, cells)).T @ norm(gs)
        # Remove singleton S-by-sex cells in BOTH comparisons. Their residuals
        # were exactly zero in the second condition and may be nonzero in the first.
        common = np.bincount(2 * s + g)[2 * s + g] >= 2
        matched = strata(s[common])
        matched_sz = strata((2 * s + g)[common])
        assert min(map(len, matched_sz)) >= 2

        def assoc(groups):
            return norm(within(x[common], groups)).T @ norm(
                within(y[common, :8], groups)
            )

        r_common = assoc(matched)
        r_common_sz = assoc(matched_sz)
        np.testing.assert_allclose(r_common_sz, r_sz, atol=1e-11)
        # Independent check by projecting out all cell indicators.
        for groups, obs in [(s, r_s), (2 * s + g, r_sz)]:
            Z = (groups[:, None] == np.unique(groups)).astype(float)
            A = np.c_[x, y[:, :8]]
            A -= Z @ np.linalg.lstsq(Z, A, rcond=None)[0]
            np.testing.assert_allclose(np.corrcoef(A.T)[:88, 88:], obs, atol=1e-11)
        out["design"].append(
            dict(
                cohort=c,
                n=len(s),
                female=int(g.sum()),
                male=int(len(s) - g.sum()),
                score_levels=len(cells),
                score_sex_cells=len(finer),
                common_n=int(common.sum()),
                singleton_score=sum(len(t) == 1 for t in cells),
                singleton_score_sex=sum(len(t) == 1 for t in finer),
                n_permutations=N_PERM,
                max_abs_r_score=float(abs(r_s).max()),
                global_p_score=float(p_s.min()),
                max_abs_r_score_sex=float(abs(r_sz).max()),
                global_p_score_sex=float(p_sz.min()),
            )
        )
        by_id = {int(row["id"]): row for row in listing if row["discovery"] == c}
        for k in range(88):
            meta = by_id[k + 1]
            for j in range(8):
                focus = k + 1 in target and j + 1 == int(meta["item"])
                out["features"].append(
                    dict(
                        cohort=c,
                        feature_id=k + 1,
                        feature=meta["feature"],
                        phq=j + 1,
                        fig4_pitch_pair=int(focus),
                        r_sex_given_score=float(r_g[k]),
                        r_score=float(r_s[k, j]),
                        r_score_sex=float(r_sz[k, j]),
                        p_max_score=float(p_s[k, j]),
                        p_max_score_sex=float(p_sz[k, j]),
                        common_n=int(common.sum()),
                        common_r_score=float(r_common[k, j]),
                        common_r_score_sex=float(r_common_sz[k, j]),
                    )
                )
    return out


if __name__ == "__main__":
    print(json.dumps(analyse(), allow_nan=False))
