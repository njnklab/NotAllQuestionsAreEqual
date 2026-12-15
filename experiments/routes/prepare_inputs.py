"""Build matched development folds and reconstruct fold-specific priors."""

import argparse
import importlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from sense.constants import CACHE_DIR, RESULTS_DIR
from sklearn.model_selection import StratifiedKFold

suite = importlib.import_module("profile_calibration")
DEFAULT_OUTPUT = RESULTS_DIR.parent / "paired" / "inputs"
COHORTS = {"edaic": "E-DAIC", "sentic": "SENTIC"}


def save_arrays(output, name, **arrays):
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = output / (name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, output / (name + ".npz"))


def development_rows(cohort):
    # Match the train-then-validation order used in load_cohort_bundle().
    rows = json.loads((CACHE_DIR / "development.json").read_text())
    return [
        row
        for split in ("train", "val")
        for row in rows
        if row["corpus"] == COHORTS[cohort] and row["split"] == split
    ]


def outer_folds(y):
    fold = np.full(len(y), -1, dtype=np.int32)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    for number, (_, test) in enumerate(
        cv.split(np.zeros(len(y)), suite.profile_fit.severity_strata(y))
    ):
        assert (fold[test] == -1).all()
        fold[test] = number
    assert (fold >= 0).all()
    return fold


def pool_edaic(rows):
    matrix = []
    directory = CACHE_DIR / "features" / "emotion2vec" / "full"
    for row in rows:
        name = row["subject_id"].replace(":", "_") + ".npz"
        rec_id = row.get("source_record_id") or row["subject_id"].split(":")[-1]
        # Only timing intervals are used to select participant speech.
        intervals, _, _ = suite.profile_fit.load_edaic_intervals_and_text(rec_id)
        with np.load(directory / name, allow_pickle=False) as features:
            selected, _ = suite.profile_fit._filter_tokens_by_intervals(
                features["features"], features["timestamps"], intervals
            )
        matrix.append(selected.astype(np.float32).mean(axis=(0, 1)))
    return np.stack(matrix)


def pool_sentic(rows):
    matrix = []
    paths = list((CACHE_DIR / "features" / "emotion2vec_sentic").rglob("*.npz"))
    index = {path.name: path for path in paths}
    assert len(paths) == len(index)
    for row in rows:
        name = row["subject_id"].replace(":", "_") + ".npz"
        with np.load(index[name], allow_pickle=False) as features:
            # Use the two reductions in the original load_cross_encoder_pooled().
            matrix.append(
                features["features"].astype(np.float32).mean(axis=1).mean(axis=0)
            )
    return np.stack(matrix)


def export_prior(cohort, y, fold, output):
    # final_unified_core used the same build_cohort_cv_cache() as the conditional analysis.
    archive = json.loads((RESULTS_DIR / "final_unified_core.json").read_text())
    config = archive[cohort + "_unified"]["fold_details"]
    tables = []
    for number, row in enumerate(config):
        assert row["fold"] == number
        log_items, log_mix = suite.profile_fit.fit_single_prior(
            y[fold != number],
            row["K"],
            row["sm"],
            torch.device("cpu"),
            seed_base=11 + number,
        )
        _, means, _ = suite._prior_item_tables(log_items, log_mix)
        tables.append(means)
    tables = np.stack(tables)
    assert tables.shape == (5, 3 * y.shape[1] + 1, y.shape[1])
    expected_totals = np.arange(tables.shape[1])
    assert np.isfinite(tables).all() and np.allclose(
        tables.sum(axis=2), expected_totals, atol=5e-5
    )

    oracle_rmse = np.sqrt(np.square(tables[fold, y.sum(axis=1)] - y).mean())
    save_arrays(output, "prior_" + cohort, means=tables)
    print(cohort, "prior", tables.shape, "oracle RMSE", oracle_rmse)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("pooled", "prior"))
    parser.add_argument("cohort", choices=COHORTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    for sub in ("preds", "results"):
        (args.output.parent / sub).mkdir(parents=True, exist_ok=True, mode=0o700)
    rows = development_rows(args.cohort)
    y = np.asarray([row["items"] for row in rows], dtype=np.int64)
    assert len(rows) == len({row["subject_id"] for row in rows})
    assert ((y >= 0) & (y <= 3)).all()
    fold = outer_folds(y)
    if args.operation == "prior":
        export_prior(args.cohort, y, fold, args.output)
    else:
        X = pool_edaic(rows) if args.cohort == "edaic" else pool_sentic(rows)
        assert np.isfinite(X).all()
        save_arrays(args.output, args.cohort, X=X, y=y, fold=fold)
        print(args.cohort, "X", X.shape, "y", y.shape, "fold sizes", np.bincount(fold))


if __name__ == "__main__":
    main()
