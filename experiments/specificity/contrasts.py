"""Bootstrap paired changes in partial correlations with sex adjustment."""

import json
from pathlib import Path

from fixed_score import R, norm, strata, within


def on_host():
    import numpy as np

    B = 10000
    CHUNK = 200
    names = {1: "F0 mean", 3: "F0 P20", 4: "F0 P50", 5: "F0 P80", 10: "F0 fall SD"}
    raw = json.loads(Path("outputs/cache/development.json").read_text())

    def load(c):
        rows = [
            r
            for s in ["train", "val"]
            for r in raw
            if r["corpus"] == c and r["split"] == s
        ]
        assert len(set(r["subject_id"] for r in rows)) == len(rows)
        with np.load(R / "private" / (c + "_egemaps.npz")) as file:
            x = file["x"].astype(float)
            y = file["y"]
        np.testing.assert_array_equal(y, [r["items"] for r in rows])
        status = np.array(
            [str((r.get("metadata") or {}).get("gender", "")).lower() for r in rows]
        )
        s = y.sum(1)
        good = (s > 0) & (s < 3 * y.shape[1]) & np.isin(status, ["female", "male"])
        tag = 2 * s + (status == "female")
        order = np.argsort(tag[good], kind="stable")
        a = np.column_stack((x[:, np.array(list(names)) - 1], y[:, [1, 7]]))[good][
            order
        ]
        assert a.shape[1] == 7
        return a, s[good][order], tag[good][order]

    def one(c, method, seed):
        a, s, sg = load(c)
        if method == "common_support":
            common = np.bincount(sg)[sg] >= 2
            a, s, sg = a[common], s[common], sg[common]
        n = len(a)
        # Standardize once to reduce numerical cancellation in the raw moment identity.
        # Pearson correlations within each bootstrap draw are invariant to this rescaling.
        a = (a - a.mean(0)) / a.std(0)
        assert np.isfinite(a).all()

        def cuts(labels):
            return np.r_[0, np.where(np.diff(labels))[0] + 1]

        cs, cz = cuts(s), cuts(sg)
        sizes = np.diff(np.r_[cz, n])
        make0 = np.column_stack((np.ones(n), a))

        # Five squared predictor values, two squared response values, ten cross-products.
        def moments(v):
            return np.concatenate(
                (
                    v * v,
                    (v[..., :5, None] * v[..., None, 5:]).reshape(v.shape[:-1] + (10,)),
                ),
                axis=-1,
            )

        rawmom = moments(a)

        def both(weights):
            assert (weights.sum(axis=1) == n).all()
            raw_sums = weights @ rawmom
            vals = weights[:, :, None] * make0[None, :, :]

            def cor(cuts_):
                parts = np.add.reduceat(vals, cuts_, axis=1)
                counts = parts[:, :, :1]
                centered = raw_sums - (
                    moments(parts[:, :, 1:]) / np.maximum(1, counts)
                ).sum(1)
                assert np.all(centered[:, :7] > 1e-10)
                roots = np.sqrt(centered[:, :7])
                return centered[:, 7:].reshape(-1, 5, 2) / (
                    roots[:, :5, None] * roots[:, None, 5:]
                )

            return np.stack([cor(cs), cor(cz)], axis=1)

        def slow(w):
            # Literal repeated participant rows and group-centred residuals as in fixed_score.py.
            ids = np.repeat(np.arange(n), w)

            def corr(z):
                v = norm(within(a[ids], strata(z[ids])))
                return v[:, :5].T @ v[:, 5:]

            return np.stack([corr(s), corr(sg)])

        obs = both(np.ones((1, n)))[0]
        np.testing.assert_allclose(obs, slow(np.ones(n, int)), atol=1.0e-12, rtol=0)
        rng = np.random.default_rng(seed)
        dist = np.empty((B, 5, 2))
        for l in range(0, B, CHUNK):
            if method == "unstratified":
                w = rng.multinomial(n, np.full(n, 1.0 / n), size=CHUNK)
            else:
                w = np.empty((CHUNK, n), dtype=np.int64)
                for k, h in zip(cz, sizes):
                    w[:, k : k + h] = rng.multinomial(
                        h, np.full(h, 1.0 / h), size=CHUNK
                    )
                assert (np.add.reduceat(w, cz, axis=1) == sizes).all()
            vals = both(w)
            if l == 0:
                for t in [0, 9, 171]:
                    np.testing.assert_allclose(
                        vals[t], slow(w[t]), atol=2.0e-12, rtol=0
                    )
            dist[l : l + CHUNK] = vals[:, 1] - vals[:, 0]
        assert np.isfinite(dist).all()
        return obs, dist, n, int(np.sum(sizes == 1)), len(sizes)

    summaries = {}
    for m, method in enumerate(("paired_changes", "common_support", "unstratified")):
        entries = []
        resamples = []
        for idx, c in enumerate(("E-DAIC", "SENTIC")):
            seed = 202612150 + 2 * m + idx
            obs, dist, n, singletons, ncells = one(c, method, seed)
            for j, phq in enumerate([2, 8]):
                for k, (fid, label) in enumerate(names.items()):
                    val0, val1 = obs[:, k, j]
                    delta = float(val1 - val0)
                    vec = dist[:, k, j]
                    q = np.quantile(vec, [0.025, 0.975])
                    entries.append(
                        dict(
                            cohort=c,
                            feature_id=fid,
                            feature_label=label,
                            phq=phq,
                            fig4_pitch_pair=int(
                                (c, phq) in [("E-DAIC", 8), ("SENTIC", 2)]
                            ),
                            n=n,
                            r_score=float(val0),
                            r_score_sex=float(val1),
                            delta_r=delta,
                            lo95=float(q[0]),
                            hi95=float(q[1]),
                            boot_se=float(np.std(vec, ddof=1)),
                            boot_mean_minus_observed=float(vec.mean() - delta),
                            n_boot=B,
                            seed=seed,
                            n_cells=ncells,
                            n_singleton_cells=singletons,
                        )
                    )
                    resamples.append(vec)
        # Across these 20 exploratory contrasts only. This does not account for feature selection.
        mat = np.column_stack(resamples)
        observed = np.array([v["delta_r"] for v in entries])
        scales = mat.std(0, ddof=1)
        assert np.all(scales > 0)
        qsim = float(np.quantile(np.max(abs((mat - observed) / scales), axis=1), 0.95))
        for r in entries:
            r["sim_lo95"] = r["delta_r"] - qsim * r["boot_se"]
            r["sim_hi95"] = r["delta_r"] + qsim * r["boot_se"]
            r["sim_critical"] = qsim
        summaries[method] = entries
    print(json.dumps(summaries, allow_nan=False))


if __name__ == "__main__":
    on_host()
