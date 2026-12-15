"""Check the released analysis interfaces using ephemeral synthetic arrays only."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np


def main():
    here = Path(__file__).resolve().parent
    repo = here.parent
    sys.path[:0] = [str(repo), str(repo / "scripts")] + [
        str(here / k) for k in ("routes", "descriptor", "specificity", "simulation")
    ]
    previous = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["SENSE_ROOT"] = tmp
        os.chdir(tmp)
        try:
            checks()
        finally:
            os.chdir(previous)
    print("Synthetic checks passed")


def checks():
    import alignment
    import assemble
    import fit_linear
    import paired
    import prepare_inputs
    import recover
    import score_routes
    from neighbourhood import nearest

    rng = np.random.default_rng(7)
    work = Path("outputs/paired")
    for sub in ("inputs", "results", "preds"):
        (work / sub).mkdir(parents=True)
    for tag, j in (("edaic", 8), ("sentic", 9)):
        n = 120
        x = rng.normal(size=(n, 6))
        y = np.zeros((n, j), dtype=int)
        for i in range(n):
            total = (0, 3, 7, 11)[i % 4]
            y[i] = np.bincount(
                rng.choice(3 * j, total, replace=False) // 3, minlength=j
            )
        fold = prepare_inputs.outer_folds(y)
        np.savez(work / "inputs" / f"{tag}.npz", X=x, y=y, fold=fold)
        # Uniform item means give the required sum at every possible total.
        means = np.broadcast_to(
            np.arange(3 * j + 1)[None, :, None] / j, (5, 3 * j + 1, j)
        )
        np.savez(work / "inputs" / f"prior_{tag}.npz", means=means)
        fit_linear.run(work, tag, "ridge")
        score_routes.score(work, tag, "ridge", score_routes.load_archive())
        with np.load(work / "results" / f"{tag}_ridge_errors.npz") as d:
            for e in d.values():
                assert e.shape == (n,) and np.all((e >= 0) & (e <= 9))
        s = y.sum(1)
        g = np.arange(n) // 4 % 2
        z = rng.normal(size=(n, 88))
        for condition in ("score", "score_sex"):
            a, b, _, _, r = alignment.matrices((z, y, s, 2 * s + g), condition, "all")
            assert r.shape == (88, 8)
            np.testing.assert_allclose(
                r, np.corrcoef(np.column_stack([a, b]).T)[:88, 88:], atol=1e-10
            )
    assemble.main(work, work / "summary", ["ridge"])
    assert (work / "summary" / "model_summary.csv").is_file()
    d = rng.random((64, 64))
    np.fill_diagonal(d, np.inf)
    np.testing.assert_array_equal(nearest(d), np.argsort(d, axis=1)[:, :40])
    assert len(paired.groups) == 2
    result = recover.worker((100, 0.34, 0))
    assert 0 <= result["hits"] <= 2 and result["first"] != result["second"]


if __name__ == "__main__":
    main()
